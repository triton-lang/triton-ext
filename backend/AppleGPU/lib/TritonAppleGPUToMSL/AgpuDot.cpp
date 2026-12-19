// AgpuDot - the tt.dot handler.
#include "AgpuDotChain.h"
#include "AgpuEmitter.h"
#include "AgpuLog.h"

#include <sstream>

namespace mlir::triton::applegpu::bridge {

namespace am = agpu::msl;

void AgpuEmitter::logDotPlan(const DotOperands &ops, const agpu::Plan &plan) {
  if (!agpu_.gates.on(agpu::Gate::DotPlanDebug))
    return;
  llvm::errs() << "[dot] " << agpu::dotPlanReport(plan.facts, plan.fit);
  if (!ops.shape.cStore && !ops.shape.cStoreWhy.empty())
    llvm::errs() << " cStore: " << ops.shape.cStoreWhy;
  if (ops.shape.cStore && !ops.shape.cSteps.empty())
    llvm::errs() << " cFold: " << ops.shape.cSteps.size() << " step(s)"
                 << (ops.shape.cRowBound.present || ops.shape.cColBound.present
                         ? ", bounded"
                         : "");
  llvm::errs() << "\n";
}

const agpu::Plan &AgpuEmitter::cachedDotPlan(Operation *dot,
                                             const DotShape &shape) {
  if (dot) {
    if (auto it = body_.dotPlanCache.find(dot); it != body_.dotPlanCache.end())
      return it->second;
    const agpu::Plan plan = agpu_.planFor(dotFactsOf(shape));
    return body_.dotPlanCache.try_emplace(dot, plan).first->second;
  }
  static agpu::Plan scratch;
  scratch = agpu_.planFor(dotFactsOf(shape));
  return scratch;
}

agpu::Decision AgpuEmitter::emitDotOp(const agpu::OpView &o) {
  DotOperands ops = dotOperandsOf(o);
  if (!ops.ok())
    return ops.why;

  const agpu::Plan plan = cachedDotPlan(ops.op, ops.shape);
  const agpu::DotFacts &f = plan.facts;
  logDotPlan(ops, plan);

  if (plan.readsBackByRename()) {
    ops.cOutTy = renameLandingTypeOf(ops.shape, plan.accumulatorsOutlivePass());
    if (ops.cOutTy == ops.shape.cTy)
      ops.cOut = plan.accumulatorsOutlivePass() ? idOf(ops.shape.cCarried)
                                                : o.results[0];
  }

  if (plan.kind == agpu::Plan::Kind::Unsupported)
    return declined("tt.dot", "no strategy for this shape");
  if (f.cInitContinues && !body_.continuedFrom.count(idOf(ops.shape.cCarried)))
    return declined("tt.dot", "planned to continue fragments the loop before "
                              "did not hand over");

  agpu::DotInputs in;
  in.rollK = rollK_;
  if (const agpu::Decision d = stageDotOperands(ops, plan, in); !d.ok())
    return d;

  const agpu::Decision d = agpu_.dot(*cur_, plan, in);
  if (!d.ok()) {
    if (d.isBug())
      return declined("tt.dot", "emitDot refused plan kind " +
                                    std::to_string((int)plan.kind) + " for " +
                                    std::to_string(f.M) + "x" +
                                    std::to_string(f.N) + "x" +
                                    std::to_string(f.K));
    return d;
  }

  // A fused dot's accumulators are the enclosing loop's to declare and
  // drain; left here for `emitForOp` to find. `result` holds the loop result
  // while `cOut` may differ, once the readback has absorbed the post-loop
  // convert and the loop must stop carrying the loop result.
  if (plan.accumulatorsOutlivePass()) {
    body_.fusedDots.push_back(FusedDot{plan, in.direct, in.coords.c,
                                       in.readbackFor, in.cStore, in.cSteps,
                                       idOf(ops.shape.cCarried)});
    if (!keepsOperandsApart(ops.op))
      body_.anchorAccs = agpu::fusedAccNames(plan, in.direct);
    // The store and its feeding chain must not also emit on their own.
    if (plan.storesCDirect()) {
      body_.absorbedOps.insert(ops.shape.cStore);
      for (Operation *o : ops.shape.cChainOps)
        body_.absorbedOps.insert(o);
    }
  }

  agpu::ValueNames names;
  for (int64_t r = 0; r < registerCount(ops.cOutTy); ++r)
    names.push_back(accName(ops.cOut, r));
  body_.sym.bindRegs(ops.cOut, std::move(names));
  // Notify the absorbed convert's handler, when there is one.
  if (ops.cOut != o.results[0] &&
      (!ops.shape.cCarried || ops.cOut != idOf(ops.shape.cCarried)))
    body_.absorbedInto.insert(ops.cOut);
  return agpu::Decision::emitted();
}

} // namespace mlir::triton::applegpu::bridge
