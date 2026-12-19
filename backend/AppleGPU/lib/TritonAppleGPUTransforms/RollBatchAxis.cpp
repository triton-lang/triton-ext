// Rolls an independent leading batch axis in a large TTIR kernel into an
// scf.for loop over slices of `numWarps` rows.

#include "TritonAppleGPUTransforms/Passes.h"
#include "agpu/core/Units.h"
#include "agpu/cost/CodeSize.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include <algorithm>
#include <optional>

namespace tt = mlir::triton;
using namespace mlir;

namespace mlir::triton::applegpu {

#define GEN_PASS_DECL_ROLLBATCHAXIS
#define GEN_PASS_DEF_ROLLBATCHAXIS
#include "TritonAppleGPUTransforms/Passes.h.inc"

namespace {

enum class Kind { Invariant, Replicated, Batched };

RankedTensorType sliceType(Type ty, int64_t factor) {
  auto rty = cast<RankedTensorType>(ty);
  SmallVector<int64_t> shape(rty.getShape());
  shape[0] /= factor;
  return RankedTensorType::get(shape, rty.getElementType());
}

bool isElementwisePure(Operation *op) {
  if (op->getNumRegions() != 0 || op->getNumResults() != 1 ||
      !isMemoryEffectFree(op))
    return false;
  const StringRef n = op->getName().getStringRef();
  if (n.starts_with("arith.") || n.starts_with("math."))
    return !isa<arith::ConstantOp>(op);
  return llvm::is_contained({"tt.addptr", "tt.bitcast", "tt.fp_to_fp",
                             "tt.precise_divf", "tt.precise_sqrt", "tt.mulhiui",
                             "tt.clampf", "tt.extern_elementwise"},
                            n);
}

std::optional<DenseSet<Value>> ptrArgsOf(Value value) {
  DenseSet<Value> args, seen;
  SmallVector<Value> work{value};
  while (!work.empty()) {
    Value v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      if (isa<tt::FuncOp>(arg.getOwner()->getParentOp())) {
        args.insert(arg);
        continue;
      }
      return std::nullopt;
    }
    Operation *def = v.getDefiningOp();
    if (!def || def->getNumRegions() != 0 || !isMemoryEffectFree(def))
      return std::nullopt;
    const size_t before = work.size();
    for (Value operand : def->getOperands())
      if (isa<tt::PointerType>(getElementTypeOrSelf(operand)))
        work.push_back(operand);
    if (work.size() == before)
      return std::nullopt;
  }
  return args;
}

bool argsIntersect(const DenseSet<Value> &a, const DenseSet<Value> &b) {
  return llvm::any_of(a, [&](Value v) { return b.contains(v); });
}

Operation *cloneSliced(OpBuilder &b, Operation *op, ValueRange operands,
                       TypeRange resultTypes) {
  OperationState state(op->getLoc(), op->getName());
  state.addOperands(operands);
  state.addTypes(resultTypes);
  state.addAttributes(op->getAttrs());
  for (Region &srcRegion : op->getRegions()) {
    Region *dstRegion = state.addRegion();
    IRMapping regionMap;
    b.cloneRegionBefore(srcRegion, *dstRegion, dstRegion->end(), regionMap);
  }
  return b.create(state);
}

int64_t computedElems(Operation *op) {
  if (isa<tt::ExpandDimsOp, tt::BroadcastOp, tt::ReshapeOp>(op))
    return 0;
  int64_t elems = 0;
  const auto widen = [&](Type t) {
    if (auto ty = dyn_cast<RankedTensorType>(t))
      elems = std::max(elems, ty.getNumElements());
  };
  llvm::for_each(op->getOperandTypes(), widen);
  llvm::for_each(op->getResultTypes(), widen);
  return elems;
}

bool slicesFillThreads(ArrayRef<Operation *> batchedOps, int64_t factor,
                       int64_t threads) {
  int64_t unrolled = 0, rolled = 0;
  for (Operation *op : batchedOps) {
    const int64_t elems = computedElems(op);
    unrolled += agpu::cost::threadSteps(elems, threads);
    rolled += factor * agpu::cost::threadSteps(elems / factor, threads);
  }
  return agpu::cost::rolledBatchKeepsThreadsBusy(unrolled, rolled);
}

bool tryRollFunc(tt::FuncOp func, int64_t sliceRows, int64_t batchSize) {
  Block &block = func.getBody().front();
  const int64_t factor = batchSize / sliceRows;

  DenseMap<Value, Kind> kind;
  for (BlockArgument arg : block.getArguments())
    kind[arg] = Kind::Invariant;

  SmallVector<Operation *> batchedOps;
  SmallVector<Operation *> replicatedOps;
  SmallVector<tt::LoadOp> batchedLoads;
  SmallVector<tt::StoreOp> stores;
  bool seenStore = false;
  bool sawBatchRange = false;

  auto setAll = [&](Operation *op, Kind k) {
    for (Value r : op->getResults())
      kind[r] = k;
    if (k == Kind::Batched)
      batchedOps.push_back(op);
    else if (k == Kind::Replicated)
      replicatedOps.push_back(op);
  };

  for (Operation &op : block.without_terminator()) {
    if (auto range = dyn_cast<tt::MakeRangeOp>(op)) {
      const bool onlyInnerExpand =
          !range->use_empty() &&
          llvm::all_of(range->getUsers(), [](Operation *u) {
            auto e = dyn_cast<tt::ExpandDimsOp>(u);
            return e && e.getAxis() == 0;
          });
      if (range.getStart() == 0 && range.getEnd() == batchSize &&
          !onlyInnerExpand) {
        sawBatchRange = true;
        setAll(&op, Kind::Batched);
      } else {
        setAll(&op, Kind::Invariant);
      }
      continue;
    }

    if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
      auto rty = dyn_cast<RankedTensorType>(cst.getType());
      auto dense = dyn_cast<DenseElementsAttr>(cst.getValue());
      if (rty && dense && dense.isSplat() && rty.getRank() >= 1 &&
          rty.getShape()[0] % factor == 0) {
        setAll(&op, Kind::Replicated);
      } else {
        setAll(&op, Kind::Invariant);
      }
      continue;
    }

    if (auto splat = dyn_cast<tt::SplatOp>(op)) {
      if (kind.lookup(splat.getSrc()) != Kind::Invariant)
        return false;
      auto rty = dyn_cast<RankedTensorType>(splat.getType());
      if (rty && rty.getRank() >= 1 && rty.getShape()[0] % factor == 0)
        setAll(&op, Kind::Replicated);
      else
        setAll(&op, Kind::Invariant);
      continue;
    }

    if (auto exp = dyn_cast<tt::ExpandDimsOp>(op)) {
      const Kind k = kind.lookup(exp.getSrc());
      if (k == Kind::Invariant) {
        setAll(&op, Kind::Invariant);
      } else {
        if (exp.getAxis() == 0)
          return false;
        setAll(&op, k);
      }
      continue;
    }

    if (auto bcast = dyn_cast<tt::BroadcastOp>(op)) {
      const Kind k = kind.lookup(bcast.getSrc());
      auto srcTy = cast<RankedTensorType>(bcast.getSrc().getType());
      auto dstTy = cast<RankedTensorType>(bcast.getType());
      if (k == Kind::Invariant) {
        if (srcTy.getRank() >= 1 && srcTy.getShape()[0] == 1 &&
            dstTy.getShape()[0] % factor == 0)
          setAll(&op, Kind::Replicated);
        else
          setAll(&op, Kind::Invariant);
      } else {
        if (srcTy.getShape()[0] != dstTy.getShape()[0])
          return false;
        setAll(&op, k);
      }
      continue;
    }

    if (auto reshape = dyn_cast<tt::ReshapeOp>(op)) {
      const Kind k = kind.lookup(reshape.getSrc());
      if (k == Kind::Invariant) {
        setAll(&op, Kind::Invariant);
      } else {
#ifdef AGPU_TRITON_RESHAPE_REORDERS
        if (reshape.getAllowReorder())
          return false;
#endif
        auto dstTy = cast<RankedTensorType>(reshape.getType());
        if (dstTy.getRank() < 1 || dstTy.getShape()[0] % factor != 0)
          return false;
        setAll(&op, k);
      }
      continue;
    }

    if (auto red = dyn_cast<tt::ReduceOp>(op)) {
      bool hasInv = false, hasRep = false, hasBat = false;
      for (Value v : red.getSrcs()) {
        const Kind k = kind.lookup(v);
        hasInv |= (k == Kind::Invariant);
        hasRep |= (k == Kind::Replicated);
        hasBat |= (k == Kind::Batched);
      }
      if (hasBat && hasInv)
        return false;
      if (!hasBat && (!hasRep || hasInv)) {
        setAll(&op, Kind::Invariant);
        continue;
      }
      if (red.getAxis() == 0)
        return false;
      llvm::SetVector<Value> usedAbove;
      getUsedValuesDefinedAbove(red->getRegions(), usedAbove);
      for (Value v : usedAbove)
        if (kind.lookup(v) != Kind::Invariant)
          return false;
      for (Type t : red->getResultTypes()) {
        auto rty = dyn_cast<RankedTensorType>(t);
        if (!rty || rty.getRank() < 1 || rty.getShape()[0] % factor != 0)
          return false;
      }
      setAll(&op, hasBat ? Kind::Batched : Kind::Replicated);
      continue;
    }

    if (auto load = dyn_cast<tt::LoadOp>(op)) {
      if (load.getIsVolatile())
        return false;
      const Kind pk = kind.lookup(load.getPtr());
      if (pk == Kind::Invariant) {
        if (seenStore)
          return false;
        if (Value m = load.getMask(); m && kind.lookup(m) == Kind::Batched)
          return false;
        if (Value o = load.getOther(); o && kind.lookup(o) == Kind::Batched)
          return false;
        setAll(&op, Kind::Invariant);
      } else if (pk == Kind::Batched) {
        if (Value m = load.getMask(); m && kind.lookup(m) == Kind::Invariant)
          return false;
        if (Value o = load.getOther(); o && kind.lookup(o) == Kind::Invariant)
          return false;
        setAll(&op, Kind::Batched);
        batchedLoads.push_back(load);
      } else {
        return false;
      }
      continue;
    }

    if (auto store = dyn_cast<tt::StoreOp>(op)) {
      seenStore = true;
      if (kind.lookup(store.getPtr()) != Kind::Batched)
        return false;
      if (kind.lookup(store.getValue()) == Kind::Invariant)
        return false;
      if (Value m = store.getMask(); m && kind.lookup(m) == Kind::Invariant)
        return false;
      batchedOps.push_back(&op);
      stores.push_back(store);
      continue;
    }

    if (isElementwisePure(&op)) {
      auto resTy = dyn_cast<RankedTensorType>(op.getResult(0).getType());
      if (!resTy) {
        for (Value v : op.getOperands())
          if (kind.lookup(v) != Kind::Invariant)
            return false;
        setAll(&op, Kind::Invariant);
        continue;
      }
      bool hasInv = false, hasRep = false, hasBat = false;
      for (Value v : op.getOperands()) {
        const Kind k = kind.lookup(v);
        if (auto opTy = dyn_cast<RankedTensorType>(v.getType())) {
          if (opTy.getShape() != resTy.getShape())
            return false;
          hasInv |= (k == Kind::Invariant);
          hasRep |= (k == Kind::Replicated);
          hasBat |= (k == Kind::Batched);
        } else if (k != Kind::Invariant) {
          return false;
        }
      }
      if (hasBat) {
        if (hasInv)
          return false;
        setAll(&op, Kind::Batched);
      } else if (hasRep && !hasInv) {
        setAll(&op, Kind::Replicated);
      } else {
        setAll(&op, Kind::Invariant);
      }
      continue;
    }

    if (op.getNumRegions() != 0 || !isMemoryEffectFree(&op))
      return false;
    for (Value v : op.getOperands())
      if (kind.lookup(v) == Kind::Batched)
        return false;
    setAll(&op, Kind::Invariant);
  }

  if (!sawBatchRange || stores.empty() || batchedOps.empty())
    return false;
  if (!slicesFillThreads(batchedOps, factor, agpu::threadsFor(sliceRows)))
    return false;

  // Kernel pointer arguments are non-aliasing; verify every store is disjoint
  // from all batched loads and other stores.
  SmallVector<DenseSet<Value>> storeArgs, loadArgs;
  for (tt::StoreOp s : stores) {
    auto a = ptrArgsOf(s.getPtr());
    if (!a || a->empty())
      return false;
    storeArgs.push_back(std::move(*a));
  }
  for (tt::LoadOp l : batchedLoads) {
    auto a = ptrArgsOf(l.getPtr());
    if (!a || a->empty())
      return false;
    loadArgs.push_back(std::move(*a));
  }
  for (size_t i = 0; i < storeArgs.size(); ++i) {
    for (const DenseSet<Value> &la : loadArgs)
      if (argsIntersect(storeArgs[i], la))
        return false;
    for (size_t j = i + 1; j < storeArgs.size(); ++j)
      if (argsIntersect(storeArgs[i], storeArgs[j]))
        return false;
  }

  OpBuilder b(block.getTerminator());
  const Location loc = func.getLoc();
  Value c0 = arith::ConstantIntOp::create(b, loc, 0, 32);
  Value cF = arith::ConstantIntOp::create(b, loc, factor, 32);
  Value c1 = arith::ConstantIntOp::create(b, loc, 1, 32);
  auto loop = scf::ForOp::create(b, loc, c0, cF, c1);

  OpBuilder hb(loop);
  DenseMap<Value, Value> repMap;
  std::function<Value(Value)> materializeReplicated = [&](Value v) -> Value {
    if (auto it = repMap.find(v); it != repMap.end())
      return it->second;
    Operation *def = v.getDefiningOp();
    if (auto cst = dyn_cast<arith::ConstantOp>(def)) {
      auto dense = cast<DenseElementsAttr>(cst.getValue());
      auto sty = sliceType(cst.getType(), factor);
      auto attr = SplatElementsAttr::get(sty, dense.getSplatValue<Attribute>());
      Value res = arith::ConstantOp::create(hb, cst.getLoc(), sty, attr);
      return repMap[v] = res;
    }
    if (auto splat = dyn_cast<tt::SplatOp>(def)) {
      Value res = tt::SplatOp::create(hb, splat.getLoc(),
                                      sliceType(splat.getType(), factor),
                                      splat.getSrc());
      return repMap[v] = res;
    }
    if (auto bcast = dyn_cast<tt::BroadcastOp>(def)) {
      Value src = kind.lookup(bcast.getSrc()) == Kind::Replicated
                      ? materializeReplicated(bcast.getSrc())
                      : bcast.getSrc();
      Type dstTy = sliceType(bcast.getType(), factor);
      Value res = src.getType() == dstTy
                      ? src
                      : tt::BroadcastOp::create(hb, bcast.getLoc(), dstTy, src)
                            .getResult();
      return repMap[v] = res;
    }
    if (auto reshape = dyn_cast<tt::ReshapeOp>(def)) {
      Value src = materializeReplicated(reshape.getSrc());
      Type dstTy = sliceType(reshape.getType(), factor);
      Value res = src.getType() == dstTy
                      ? src
                      : cloneSliced(hb, def, {src}, {dstTy})->getResult(0);
      return repMap[v] = res;
    }
    SmallVector<Value> ops;
    ops.reserve(def->getNumOperands());
    for (Value opnd : def->getOperands())
      ops.push_back(kind.lookup(opnd) == Kind::Replicated
                        ? materializeReplicated(opnd)
                        : opnd);
    SmallVector<Type> resTys;
    resTys.reserve(def->getNumResults());
    for (Type t : def->getResultTypes())
      resTys.push_back(sliceType(t, factor));
    Operation *cloned = cloneSliced(hb, def, ops, resTys);
    for (auto [orig, neu] : llvm::zip(def->getResults(), cloned->getResults()))
      repMap[orig] = neu;
    return repMap[v];
  };

  OpBuilder lb(loop.getBody(), loop.getBody()->getTerminator()->getIterator());
  DenseMap<Value, Value> batMap;
  auto mapOperand = [&](Value v) -> Value {
    const Kind k = kind.lookup(v);
    if (k == Kind::Batched)
      return batMap.at(v);
    if (k == Kind::Replicated)
      return materializeReplicated(v);
    return v;
  };

  for (Operation *op : batchedOps) {
    if (auto range = dyn_cast<tt::MakeRangeOp>(op)) {
      const Location rloc = range.getLoc();
      Type sty = sliceType(range.getType(), factor);
      Value res;
      if (sliceRows == 1) {
        res = tt::SplatOp::create(lb, rloc, sty, loop.getInductionVar());
      } else {
        Value cS = arith::ConstantIntOp::create(lb, rloc, sliceRows, 32);
        Value base =
            arith::MulIOp::create(lb, rloc, loop.getInductionVar(), cS);
        Value baseSplat = tt::SplatOp::create(lb, rloc, sty, base);
        Value local = tt::MakeRangeOp::create(lb, rloc, sty, 0,
                                              static_cast<int32_t>(sliceRows));
        res = arith::AddIOp::create(lb, rloc, baseSplat, local);
      }
      batMap[range.getResult()] = res;
      continue;
    }
    if (auto bcast = dyn_cast<tt::BroadcastOp>(op)) {
      Value src = mapOperand(bcast.getSrc());
      Type dstTy = sliceType(bcast.getType(), factor);
      batMap[bcast.getResult()] =
          src.getType() == dstTy
              ? src
              : tt::BroadcastOp::create(lb, bcast.getLoc(), dstTy, src)
                    .getResult();
      continue;
    }
    if (auto reshape = dyn_cast<tt::ReshapeOp>(op)) {
      Value src = mapOperand(reshape.getSrc());
      Type dstTy = sliceType(reshape.getType(), factor);
      batMap[reshape.getResult()] =
          src.getType() == dstTy
              ? src
              : cloneSliced(lb, op, {src}, {dstTy})->getResult(0);
      continue;
    }
    SmallVector<Value> ops;
    ops.reserve(op->getNumOperands());
    for (Value opnd : op->getOperands())
      ops.push_back(mapOperand(opnd));
    SmallVector<Type> resTys;
    resTys.reserve(op->getNumResults());
    for (Type t : op->getResultTypes())
      resTys.push_back(sliceType(t, factor));
    Operation *cloned = cloneSliced(lb, op, ops, resTys);
    for (auto [orig, neu] : llvm::zip(op->getResults(), cloned->getResults()))
      batMap[orig] = neu;
  }

  for (Operation *op : llvm::reverse(batchedOps))
    op->erase();
  for (Operation *op : llvm::reverse(replicatedOps))
    if (op->use_empty())
      op->erase();
  return true;
}

struct RollBatchAxisPass : public impl::RollBatchAxisBase<RollBatchAxisPass> {
  using Base::Base;

  void runOnOperation() override {
    const int64_t sliceRows = std::max<int64_t>(1, numWarps);
    getOperation()->walk([&](tt::FuncOp func) {
      if (!func.getBody().hasOneBlock() ||
          func.getFunctionType().getNumResults() != 0)
        return;
      Block &block = func.getBody().front();
      int64_t opCount = 0;
      for (Operation &op : block.without_terminator()) {
        (void)op;
        ++opCount;
      }
      if (opCount < agpu::cost::kRollBatchOpFloor)
        return;

      SmallVector<int64_t> candidates;
      for (auto range : block.getOps<tt::MakeRangeOp>()) {
        if (range.getStart() != 0)
          continue;
        const int64_t end = range.getEnd();
        if (end <= sliceRows || end % sliceRows != 0)
          continue;
        const bool onlyInnerExpand =
            !range->use_empty() &&
            llvm::all_of(range->getUsers(), [](Operation *u) {
              auto e = dyn_cast<tt::ExpandDimsOp>(u);
              return e && e.getAxis() == 0;
            });
        if (!onlyInnerExpand && !llvm::is_contained(candidates, end))
          candidates.push_back(end);
      }

      for (int64_t batchSize : candidates)
        if (tryRollFunc(func, sliceRows, batchSize))
          break;
    });
  }
};

} // namespace

std::unique_ptr<Pass> createRollBatchAxisPass(int numWarps) {
  RollBatchAxisOptions options;
  options.numWarps = numWarps;
  return std::make_unique<RollBatchAxisPass>(options);
}

} // namespace mlir::triton::applegpu
