// A reduction to scalars reads its operands in the layout they arrive in. The
// result has no layout, so a convert_layout in front of it only moves data, and
// across warps that costs a threadgroup round trip.

#include "TritonAppleGPUTransforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
using namespace mlir;

namespace mlir::triton::applegpu {

#define GEN_PASS_DEF_REDUCETHROUGHLAYOUTCHANGE
#include "TritonAppleGPUTransforms/Passes.h.inc"

namespace {

// Cheap layout-agnostic index/constant producers (e.g. `argmax` index operand)
// that can be re-materialized directly in the converted operand's layout.
bool canRematerializeInLayout(Value v) {
  auto ty = dyn_cast<RankedTensorType>(v.getType());
  if (!ty)
    return false;
  Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  if (isa<tt::MakeRangeOp, arith::ConstantOp, tt::SplatOp>(def))
    return true;
  if (auto b = dyn_cast<tt::BroadcastOp>(def))
    return canRematerializeInLayout(b.getSrc());
  if (auto e = dyn_cast<tt::ExpandDimsOp>(def))
    return canRematerializeInLayout(e.getSrc());
  return false;
}

Value rematerializeInLayout(Value v, Attribute enc, PatternRewriter &rewriter) {
  auto ty = cast<RankedTensorType>(v.getType());
  if (ty.getEncoding() == enc)
    return v;
  Operation *def = v.getDefiningOp();
  auto newTy = ty.cloneWithEncoding(enc);
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(def);
  if (auto mr = dyn_cast<tt::MakeRangeOp>(def))
    return tt::MakeRangeOp::create(rewriter, mr.getLoc(), newTy, mr.getStart(),
                                   mr.getEnd());
  if (auto cst = dyn_cast<arith::ConstantOp>(def)) {
    auto dense = dyn_cast<DenseElementsAttr>(cst.getValue());
    if (!dense || !dense.isSplat())
      return nullptr;
    return arith::ConstantOp::create(
        rewriter, cst.getLoc(), newTy,
        SplatElementsAttr::get(newTy, dense.getSplatValue<Attribute>()));
  }
  if (auto sp = dyn_cast<tt::SplatOp>(def))
    return tt::SplatOp::create(rewriter, sp.getLoc(), newTy, sp.getSrc());
  if (auto b = dyn_cast<tt::BroadcastOp>(def)) {
    Value src = rematerializeInLayout(b.getSrc(), enc, rewriter);
    if (!src)
      return nullptr;
    return tt::BroadcastOp::create(rewriter, b.getLoc(), newTy, src);
  }
  if (auto e = dyn_cast<tt::ExpandDimsOp>(def)) {
    auto parentDist = dyn_cast<ttg::DistributedEncodingTrait>(enc);
    if (!parentDist)
      return nullptr;
    Attribute sliceEnc = ttg::SliceEncodingAttr::get(rewriter.getContext(),
                                                     e.getAxis(), parentDist);
    Value src = rematerializeInLayout(e.getSrc(), sliceEnc, rewriter);
    if (!src)
      return nullptr;
    return tt::ExpandDimsOp::create(rewriter, e.getLoc(), newTy, src,
                                    e.getAxis());
  }
  return nullptr;
}

struct ReduceThroughConvert : public OpRewritePattern<tt::ReduceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tt::ReduceOp red,
                                PatternRewriter &rewriter) const override {
    // Support both 1D->scalar reductions and 2D row/col reductions (converting
    // the smaller 1D result instead of the 2D input).
    const bool hasTensorResult = llvm::any_of(red.getResults(), [](Value r) {
      return isa<RankedTensorType>(r.getType());
    });
    if (hasTensorResult) {
      auto src0Ty = dyn_cast<RankedTensorType>(red.getSrcs()[0].getType());
      if (!src0Ty || src0Ty.getRank() != 2 || red.getAxis() != 1)
        return failure();
    }

    Attribute targetEnc;
    bool anyConverted = false;
    for (Value operand : red.getSrcs()) {
      if (auto cvt = operand.getDefiningOp<ttg::ConvertLayoutOp>()) {
        Attribute enc = cvt.getSrc().getType().getEncoding();
        if (targetEnc && enc != targetEnc)
          return failure();
        targetEnc = enc;
        anyConverted = true;
      } else if (!canRematerializeInLayout(operand)) {
        return failure();
      }
    }
    if (!anyConverted || !targetEnc)
      return failure();

    auto curTy = cast<RankedTensorType>(red.getSrcs()[0].getType());
    if (curTy.getEncoding() == targetEnc)
      return failure();

    // Check every rematerializable operand can actually be built in targetEnc
    // before mutating anything.
    SmallVector<Value> srcs;
    srcs.reserve(red.getSrcs().size());
    for (Value operand : red.getSrcs()) {
      if (auto cvt = operand.getDefiningOp<ttg::ConvertLayoutOp>()) {
        srcs.push_back(cvt.getSrc());
      } else {
        Value remat = rematerializeInLayout(operand, targetEnc, rewriter);
        if (!remat)
          return failure();
        srcs.push_back(remat);
      }
    }

    if (!hasTensorResult) {
      rewriter.modifyOpInPlace(red, [&] { red->setOperands(srcs); });
      return success();
    }

    auto targetDist = dyn_cast<ttg::DistributedEncodingTrait>(targetEnc);
    if (!targetDist)
      return failure();
    Attribute newResEnc = ttg::SliceEncodingAttr::get(
        rewriter.getContext(), red.getAxis(), targetDist);
    SmallVector<Type> oldTypes;
    for (Value r : red.getResults())
      oldTypes.push_back(r.getType());

    rewriter.modifyOpInPlace(red, [&] {
      red->setOperands(srcs);
      for (Value r : red.getResults()) {
        auto rt = cast<RankedTensorType>(r.getType());
        r.setType(rt.cloneWithEncoding(newResEnc));
      }
    });

    rewriter.setInsertionPointAfter(red);
    for (auto [idx, r] : llvm::enumerate(red.getResults())) {
      auto oldTy = cast<RankedTensorType>(oldTypes[idx]);
      if (r.getType() == oldTy)
        continue;
      auto back =
          ttg::ConvertLayoutOp::create(rewriter, red.getLoc(), oldTy, r);
      r.replaceAllUsesExcept(back, back);
    }
    return success();
  }
};

struct ReduceThroughLayoutChangePass
    : public impl::ReduceThroughLayoutChangeBase<
          ReduceThroughLayoutChangePass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<ReduceThroughConvert>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createReduceThroughLayoutChangePass() {
  return std::make_unique<ReduceThroughLayoutChangePass>();
}

} // namespace mlir::triton::applegpu
