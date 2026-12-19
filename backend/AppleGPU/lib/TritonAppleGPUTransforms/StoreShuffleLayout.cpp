// Re-lays an MMA epilogue store into a blocked layout whose #mma -> #blocked
// convert is a within-warp shuffle.

#include "../TritonAppleGPUToMSL/AgpuLayout.h"
#include "Dialect/TritonAppleGPU/IR/Dialect.h"
#include "TritonAppleGPUTransforms/Passes.h"
#include "agpu/core/Units.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "llvm/ADT/DenseMap.h"

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
using namespace mlir;
using namespace mlir::triton::applegpu;

namespace mlir::triton::applegpu {

#define GEN_PASS_DEF_STORESHUFFLELAYOUT
#include "TritonAppleGPUTransforms/Passes.h.inc"

namespace {

static bool cvtNeedsSharedMemoryForTypes(RankedTensorType srcTy,
                                         RankedTensorType dstTy) {
  if (cvtReordersRegisters(srcTy, dstTy))
    return false;
  const bridge::LayoutCache layouts(srcTy.getContext());
  bool replicated = false;
  return !bridge::composedShuffle(layouts, srcTy, dstTy, {}, replicated)
              .usable();
}

static bool isRelayableLayoutParametricOp(Operation *op) {
  return isa<tt::MakeRangeOp, tt::SplatOp, tt::ExpandDimsOp, tt::BroadcastOp,
             tt::AddPtrOp, arith::AddIOp, arith::SubIOp, arith::MulIOp,
             arith::DivSIOp, arith::DivUIOp, arith::RemSIOp, arith::RemUIOp,
             arith::CmpIOp, arith::AndIOp, arith::OrIOp, arith::SelectOp,
             arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp, arith::ConstantOp,
             ttg::ConvertLayoutOp>(op);
}

// Address math read only after a matmul's loop moves below it, so that it does
// not hold registers across the loop.
static void sinkBelowDotLoop(scf::ForOp loop) {
  const bool hasDot =
      loop.walk([](tt::DotOp) { return WalkResult::interrupt(); })
          .wasInterrupted();
  if (!hasDot)
    return;
  Block *block = loop->getBlock();
  for (Operation *op = loop->getPrevNode(), *prev; op; op = prev) {
    prev = op->getPrevNode();
    if (!isRelayableLayoutParametricOp(op) || isa<ttg::ConvertLayoutOp>(op) ||
        !isa<RankedTensorType>(op->getResult(0).getType()))
      continue;
    Operation *first = nullptr;
    const bool onlyAfter = llvm::all_of(op->getUsers(), [&](Operation *user) {
      Operation *at = block->findAncestorOpInBlock(*user);
      if (!first || at->isBeforeInBlock(first))
        first = at;
      return loop->isBeforeInBlock(at);
    });
    if (first && onlyAfter)
      op->moveBefore(first);
  }
}

class StoreShuffleLayoutPass
    : public impl::StoreShuffleLayoutBase<StoreShuffleLayoutPass> {

  using RelayMemo = DenseMap<std::pair<Value, Attribute>, Value>;
  using CanRelayMemo = DenseMap<std::pair<Value, Attribute>, bool>;

  bool canRelay(Value v, Attribute wantEnc, CanRelayMemo &memo) {
    auto tt2 = dyn_cast<RankedTensorType>(v.getType());
    if (!tt2 || tt2.getEncoding() == wantEnc)
      return true;
    auto key = std::make_pair(v, wantEnc);
    if (auto it = memo.find(key); it != memo.end())
      return it->second;
    Operation *def = v.getDefiningOp();
    if (!def || !isRelayableLayoutParametricOp(def))
      return memo[key] = false;
    if (auto cv = dyn_cast<ttg::ConvertLayoutOp>(def))
      return memo[key] = canRelay(cv.getSrc(), wantEnc, memo);
    if (auto cst = dyn_cast<arith::ConstantOp>(def)) {
      auto dense = dyn_cast<DenseElementsAttr>(cst.getValue());
      return memo[key] = (dense && dense.isSplat());
    }
    bool hasTensorOperand = llvm::any_of(def->getOperands(), [](Value o) {
      return isa<RankedTensorType>(o.getType());
    });
    Attribute srcEnc;
    if (hasTensorOperand) {
      srcEnc = inferSrcEncoding(def, wantEnc);
      if (!srcEnc)
        return memo[key] = false;
    }
    for (Value operand : def->getOperands())
      if (isa<RankedTensorType>(operand.getType()) &&
          !canRelay(operand, srcEnc, memo))
        return memo[key] = false;
    return memo[key] = true;
  }

  Value relayConvert(ttg::ConvertLayoutOp cv, Attribute wantEnc, OpBuilder &b,
                     RelayMemo &memo) {
    return relay(cv.getSrc(), wantEnc, b, memo);
  }

  Value relayConstant(arith::ConstantOp cst, RankedTensorType tt2,
                      Attribute wantEnc, OpBuilder &b) {
    auto dense = dyn_cast<DenseElementsAttr>(cst.getValue());
    if (!dense || !dense.isSplat())
      return nullptr;
    OpBuilder::InsertionGuard g(b);
    b.setInsertionPoint(cst);
    auto newResTy =
        RankedTensorType::get(tt2.getShape(), tt2.getElementType(), wantEnc);
    auto newAttr =
        DenseElementsAttr::get(newResTy, dense.getSplatValue<Attribute>());
    return arith::ConstantOp::create(b, cst.getLoc(), newResTy, newAttr);
  }

  Value cloneRelayableOpWithEncoding(Operation *def, RankedTensorType tt2,
                                     Attribute wantEnc, OpBuilder &b,
                                     RelayMemo &memo) {
    assert(def->getNumResults() == 1 && def->getNumRegions() == 0 &&
           "relayable op must be single-result and region-free");

    bool hasTensorOperand = llvm::any_of(def->getOperands(), [](Value o) {
      return isa<RankedTensorType>(o.getType());
    });
    Attribute srcEnc;
    if (hasTensorOperand) {
      srcEnc = inferSrcEncoding(def, wantEnc);
      if (!srcEnc)
        return nullptr;
    }

    SmallVector<Value> newOperands;
    for (Value operand : def->getOperands()) {
      if (!isa<RankedTensorType>(operand.getType())) {
        newOperands.push_back(operand);
        continue;
      }
      Value re = relay(operand, srcEnc, b, memo);
      if (!re)
        return nullptr;
      newOperands.push_back(re);
    }

    // At the original's site, so math hoisted out of the store's loop stays
    // out.
    OpBuilder::InsertionGuard g(b);
    b.setInsertionPoint(def);
    auto newResTy =
        RankedTensorType::get(tt2.getShape(), tt2.getElementType(), wantEnc);
    OperationState state(def->getLoc(), def->getName().getStringRef());
    state.addOperands(newOperands);
    state.addTypes({newResTy});
    state.addAttributes(def->getAttrs());
    Operation *cloned = b.create(state);
    return cloned->getResult(0);
  }

  Value relay(Value v, Attribute wantEnc, OpBuilder &b, RelayMemo &memo) {
    auto tt2 = dyn_cast<RankedTensorType>(v.getType());
    if (!tt2)
      return v;
    if (tt2.getEncoding() == wantEnc)
      return v;
    auto key = std::make_pair(v, wantEnc);
    if (auto it = memo.find(key); it != memo.end())
      return it->second;

    Operation *def = v.getDefiningOp();
    if (!def || !isRelayableLayoutParametricOp(def))
      return nullptr;

    Value res;
    if (auto cv = dyn_cast<ttg::ConvertLayoutOp>(def))
      res = relayConvert(cv, wantEnc, b, memo);
    else if (auto cst = dyn_cast<arith::ConstantOp>(def))
      res = relayConstant(cst, tt2, wantEnc, b);
    else
      res = cloneRelayableOpWithEncoding(def, tt2, wantEnc, b, memo);

    if (res)
      memo[key] = res;
    return res;
  }

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    MLIRContext *ctx = mod.getContext();

    SmallVector<tt::StoreOp> targets;
    mod.walk([&](tt::StoreOp store) { targets.push_back(store); });

    for (tt::StoreOp store : targets) {
      auto cvt = store.getValue().getDefiningOp<ttg::ConvertLayoutOp>();
      if (!cvt)
        continue;
      auto srcTy = cast<RankedTensorType>(cvt.getSrc().getType());
      auto mmaEnc = dyn_cast<AppleMmaEncodingAttr>(srcTy.getEncoding());
      auto dstTy = cast<RankedTensorType>(cvt.getResult().getType());
      auto blkEnc = dyn_cast<ttg::BlockedEncodingAttr>(dstTy.getEncoding());
      if (!mmaEnc || !blkEnc)
        continue;
      if (srcTy.getRank() != 2 && srcTy.getRank() != 3)
        continue;
      const int rank = srcTy.getRank();
      const int mAxis = rank - 2;
      const int nAxis = rank - 1;
      auto shape = srcTy.getShape();
      if (shape[mAxis] % agpu::kSgFragDim != 0 ||
          shape[nAxis] % agpu::kSgFragDim != 0)
        continue;

      // Same 8x8 cells as the mma layout, different lanes.
      auto wpc = mmaEnc.getWarpsPerCTA();
      SmallVector<unsigned> ord;
      for (int d = rank; d-- > 0;)
        ord.push_back((unsigned)d);
      SmallVector<unsigned> warps(wpc.begin(), wpc.end());

      int numWarps = ttg::lookupNumWarps(mod);
      int curWarps = 1;
      for (unsigned w : warps)
        curWarps *= w;
      if (numWarps % curWarps == 0) {
        unsigned factor = numWarps / curWarps;
        if (factor > 1)
          warps[ord[0]] *= factor;
      }

      SmallVector<unsigned> spt(rank, 1);
      SmallVector<unsigned> tpw(rank, 1);
      spt[nAxis] = 2;
      tpw[mAxis] = 8;
      tpw[nAxis] = 4;
      auto wEnc = ttg::BlockedEncodingAttr::get(ctx, spt, tpw, warps, ord,
                                                blkEnc.getCGALayout());
      auto wType = RankedTensorType::get(shape, dstTy.getElementType(), wEnc);
      if (cvtNeedsSharedMemoryForTypes(srcTy, wType))
        continue;
      CanRelayMemo checkMemo;
      if (!canRelay(store.getPtr(), wEnc, checkMemo) ||
          (store.getMask() && !canRelay(store.getMask(), wEnc, checkMemo)))
        continue;

      OpBuilder b(store);
      RelayMemo memo;

      Value newPtr = relay(store.getPtr(), wEnc, b, memo);
      if (!newPtr)
        continue;
      Value newMask;
      if (store.getMask()) {
        newMask = relay(store.getMask(), wEnc, b, memo);
        if (!newMask)
          continue;
      }

      auto newCvt =
          ttg::ConvertLayoutOp::create(b, cvt.getLoc(), wType, cvt.getSrc());
      store.getValueMutable().assign(newCvt.getResult());
      store.getPtrMutable().assign(newPtr);
      if (newMask)
        store.getMaskMutable().assign(newMask);
    }

    mod.walk(sinkBelowDotLoop);
  }
};

} // namespace

std::unique_ptr<Pass> createStoreShuffleLayoutPass() {
  return std::make_unique<StoreShuffleLayoutPass>();
}

} // namespace mlir::triton::applegpu
