// Masks loads whose value only reaches one arm of a select with that arm's
// condition, so lanes that discard the arm skip the memory access.

#include "TritonAppleGPUTransforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SetVector.h"

namespace tt = mlir::triton;
using namespace mlir;

namespace mlir::triton::applegpu {

#define GEN_PASS_DEF_MASKSELECTARMLOADS
#include "TritonAppleGPUTransforms/Passes.h.inc"

namespace {

// Element i of the op's result reads only element i of its operands, so a
// mask on element i of a load in the cone lines up with the select's.
static bool isElementwise(Operation *op, Type selTy) {
  if (op->getNumResults() != 1)
    return false;
  auto ty = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  auto sty = dyn_cast<RankedTensorType>(selTy);
  if (bool(ty) != bool(sty) || (ty && ty.getShape() != sty.getShape()))
    return false;
  if (auto load = dyn_cast<tt::LoadOp>(op))
    return !load.getIsVolatile();
  const StringRef n = op->getName().getStringRef();
  if (n.starts_with("arith.") || n.starts_with("math."))
    return true;
  if (n == "tt.extern_elementwise")
    return isMemoryEffectFree(op);
  return llvm::is_contained({"tt.precise_divf", "tt.precise_sqrt", "tt.mulhiui",
                             "tt.fp_to_fp", "tt.bitcast", "tt.clampf",
                             "tt.addptr"},
                            n);
}

// Elementwise ops in `sel`'s block whose every use ends in operand `arm` of
// `sel`.
static SetVector<Operation *> exclusiveCone(arith::SelectOp sel, unsigned arm) {
  SetVector<Operation *> cone;
  SmallVector<Value> work{sel->getOperand(arm)};
  while (!work.empty()) {
    Operation *def = work.pop_back_val().getDefiningOp();
    if (!def || def->getBlock() != sel->getBlock() || def->getNumRegions() ||
        cone.contains(def) || !isElementwise(def, sel.getType()))
      continue;
    cone.insert(def);
    for (Value v : def->getOperands())
      work.push_back(v);
  }
  bool changed = true;
  while (changed) {
    changed = false;
    for (Operation *op : llvm::make_early_inc_range(cone)) {
      bool exclusive = llvm::all_of(op->getUses(), [&](OpOperand &use) {
        if (use.getOwner() == sel.getOperation())
          return use.getOperandNumber() == arm;
        return cone.contains(use.getOwner());
      });
      if (!exclusive) {
        cone.remove(op);
        changed = true;
      }
    }
  }
  return cone;
}

// Read-only dry run: whether the pure ops defining `v` can all be hoisted
// above `pt` without leaving partial mutations on failure.
static bool canHoistAbove(Value v, Operation *pt, DominanceInfo &dom,
                          DenseSet<Operation *> &seen) {
  if (dom.properlyDominates(v, pt))
    return true;
  Operation *def = v.getDefiningOp();
  if (!def || def->getBlock() != pt->getBlock() || def->getNumRegions() ||
      !isMemoryEffectFree(def))
    return false;
  if (!seen.insert(def).second)
    return true;
  for (Value operand : def->getOperands())
    if (!canHoistAbove(operand, pt, dom, seen))
      return false;
  return true;
}

// Moves the pure ops defining `v` above `pt` until `v` dominates it.
static void doHoistAbove(Value v, Operation *pt, DominanceInfo &dom) {
  if (dom.properlyDominates(v, pt))
    return;
  Operation *def = v.getDefiningOp();
  for (Value operand : def->getOperands())
    doHoistAbove(operand, pt, dom);
  def->moveBefore(pt);
}

static bool hoistAbove(Value v, Operation *pt, DominanceInfo &dom) {
  DenseSet<Operation *> seen;
  if (!canHoistAbove(v, pt, dom, seen))
    return false;
  doHoistAbove(v, pt, dom);
  return true;
}

class MaskSelectArmLoadsPass
    : public impl::MaskSelectArmLoadsBase<MaskSelectArmLoadsPass> {
public:
  void runOnOperation() override {
    SmallVector<arith::SelectOp> selects;
    getOperation().walk([&](arith::SelectOp sel) { selects.push_back(sel); });
    for (arith::SelectOp sel : selects)
      for (unsigned arm : {1u, 2u})
        maskArm(sel, arm);
  }

private:
  void maskArm(arith::SelectOp sel, unsigned arm) {
    SetVector<Operation *> cone = exclusiveCone(sel, arm);
    SmallVector<tt::LoadOp> loads;
    for (Operation *op : cone)
      if (auto load = dyn_cast<tt::LoadOp>(op))
        loads.push_back(load);
    if (loads.empty())
      return;
    DominanceInfo dom(getOperation());
    Value cond = sel.getCondition();

    // Check which loads can safely be masked before mutating IR. If a feeder
    // load supplies the address/index of a consumer load in the same cone that
    // cannot be masked, do not mask the feeder load either (otherwise the
    // unmasked consumer would dereference a zeroed address).
    DenseSet<Operation *> maskable;
    for (tt::LoadOp load : loads) {
      if (!load.getOther() &&
          !Builder(load.getContext()).getZeroAttr(load.getType()))
        continue;
      Type maskTy = tt::getI1SameShape(load.getType());
      bool splat = cond.getType() != maskTy;
      if (splat &&
          !(cond.getType().isInteger(1) && isa<RankedTensorType>(maskTy)))
        continue;
      DenseSet<Operation *> seen;
      if (!canHoistAbove(cond, load, dom, seen))
        continue;
      maskable.insert(load.getOperation());
    }
    bool changed = true;
    while (changed) {
      changed = false;
      for (tt::LoadOp load : loads) {
        if (!maskable.contains(load.getOperation()))
          continue;
        // Walk forward inside `cone` from `load`: if it reaches an unmasked
        // load, we must not zero `load`'s result on inactive lanes.
        SmallVector<Operation *> work(load->getUsers().begin(),
                                      load->getUsers().end());
        DenseSet<Operation *> visited;
        bool feedsUnmasked = false;
        while (!work.empty() && !feedsUnmasked) {
          Operation *u = work.pop_back_val();
          if (!cone.contains(u) || !visited.insert(u).second)
            continue;
          if (isa<tt::LoadOp>(u) && !maskable.contains(u)) {
            feedsUnmasked = true;
            break;
          }
          for (Operation *uu : u->getUsers())
            work.push_back(uu);
        }
        if (feedsUnmasked) {
          maskable.erase(load.getOperation());
          changed = true;
        }
      }
    }

    for (tt::LoadOp load : loads) {
      if (!maskable.contains(load.getOperation()))
        continue;
      TypedAttr zero;
      if (!load.getOther())
        zero = Builder(load.getContext()).getZeroAttr(load.getType());
      Type maskTy = tt::getI1SameShape(load.getType());
      bool splat = cond.getType() != maskTy;
      if (!hoistAbove(cond, load, dom))
        continue;
      OpBuilder b(load);
      Location loc = load.getLoc();
      Value c = cond;
      if (splat)
        c = tt::SplatOp::create(b, loc, maskTy, c);
      if (arm == 2) {
        Value one =
            arith::ConstantOp::create(b, loc, maskTy, b.getOneAttr(maskTy));
        c = arith::XOrIOp::create(b, loc, c, one);
      }
      if (Value mask = load.getMask())
        c = arith::AndIOp::create(b, loc, mask, c);
      load.getMaskMutable().assign(c);
      if (zero)
        load.getOtherMutable().assign(
            arith::ConstantOp::create(b, loc, load.getType(), zero));
    }
  }
};

} // namespace

std::unique_ptr<Pass> createMaskSelectArmLoadsPass() {
  return std::make_unique<MaskSelectArmLoadsPass>();
}

} // namespace mlir::triton::applegpu
