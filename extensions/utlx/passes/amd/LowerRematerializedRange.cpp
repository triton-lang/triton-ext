/// Lower a `tlx.rematerialized_range` after layout selection and before AMD's
/// LLVM conversion. The late lowering keeps the identity and placement visible
/// to CSE and LICM, and still lets stock Triton lower lane and warp IDs.

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "tlx/dialect/include/IR/Dialect.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Tools/LayoutUtils.h"

using namespace mlir;
namespace tlx = mlir::triton::tlx;
namespace ttg = mlir::triton::gpu;

namespace {

LogicalResult lowerRange(tlx::RematerializedRangeOp op) {
  auto type = cast<RankedTensorType>(op.getResult().getType());
  if (!type.getEncoding() || type.getRank() != 1 ||
      !type.getElementType().isInteger(32))
    return op.emitOpError("expected an encoded rank-one i32 range");
  int64_t startIndex = op.getStartAttr().getInt();
  if (op.getEndAttr().getInt() - startIndex != type.getDimSize(0))
    return op.emitOpError("range extent must equal end - start");

  IRRewriter rewriter(op);
  Location loc = op.getLoc();
  auto *ctx = op.getContext();
  TritonLLVMOpBuilder b(loc, rewriter);
  auto layout = ttg::toLinearLayout(type);
  auto regDim = StringAttr::get(ctx, "register");
  auto laneDim = StringAttr::get(ctx, "lane");
  auto warpDim = StringAttr::get(ctx, "warp");
  auto blockDim = StringAttr::get(ctx, "block");
  auto outDims = llvm::to_vector(layout.getOutDimNames());
  auto uses = [&](StringAttr dim) {
    return !layout.sublayoutIsZero({dim}, outDims);
  };

  auto [lane, warp] = getLaneAndWarpId(rewriter, loc);
  auto restartLiveRange = [&](Value v) {
    // The tied output defines a new SSA value without emitting an instruction.
    // Mark it side-effecting so LLVM cannot merge coordinates across sites.
    // Use named attributes so this works with LLVM builds both with and
    // without the optional convergent property on InlineAsmOp.
    OperationState state(loc, LLVM::InlineAsmOp::getOperationName());
    state.addTypes(v.getType());
    state.addOperands(v);
    state.addAttribute("asm_string", rewriter.getStringAttr(""));
    state.addAttribute("constraints", rewriter.getStringAttr("=v,0"));
    state.addAttribute("has_side_effects", rewriter.getUnitAttr());
    state.addAttribute("tail_call_kind", LLVM::TailCallKindAttr::get(
                                             ctx, LLVM::TailCallKind::None));
    return rewriter.create(state)->getResult(0);
  };
  Value zero = b.i32_val(0);
  Value laneId = uses(laneDim) ? restartLiveRange(lane) : zero;
  Value warpId = uses(warpDim) ? restartLiveRange(warp) : zero;
  Value blockId = zero;
  if (uses(blockDim) && ttg::lookupNumCTAs(op) > 1) {
    auto name =
        RegisteredOperationName::lookup("rocdl.cluster.workgroup.id.x", ctx);
    if (!name)
      return op.emitOpError("AMDGPU cluster workgroup ID is not registered");
    OperationState state(loc, *name);
    state.addTypes(rewriter.getI32Type());
    blockId = rewriter.create(state)->getResult(0);
  }

  // Match the stock tensor-to-LLVM ABI: a struct of the unique register
  // elements, in layout order. Stock conversion reconciles the type cast.
  layout = triton::actionRemoveBroadcastedRegs(layout).apply(layout);
  unsigned count = layout.getInDimSize(regDim);
  SmallVector<Type> fields(count, rewriter.getI32Type());
  auto structTy = LLVM::LLVMStructType::getLiteral(ctx, fields);
  Value packed = b.undef(structTy);
  Value start = b.i32_val(startIndex);
  for (unsigned reg = 0; reg < count; ++reg) {
    auto coords = applyLinearLayout(loc, rewriter, layout,
                                    {{regDim, b.i32_val(reg)},
                                     {laneDim, laneId},
                                     {warpDim, warpId},
                                     {blockDim, blockId}});
    Value element = b.add(coords.front().second, start);
    packed = b.insert_val(packed, element, ArrayRef<int64_t>{reg});
  }
  auto cast = UnrealizedConversionCastOp::create(rewriter, loc, TypeRange{type},
                                                 ValueRange{packed});
  rewriter.replaceOp(op, cast.getResults());
  return success();
}

class LowerRematerializedRangePass
    : public PassWrapper<LowerRematerializedRangePass,
                         OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerRematerializedRangePass)

  llvm::StringRef getArgument() const override {
    return "utlx-lower-rematerialized-range";
  }
  llvm::StringRef getDescription() const override {
    return "Lower AMD ranges with independent coordinate live ranges";
  }
  void runOnOperation() override {
    SmallVector<tlx::RematerializedRangeOp> ranges;
    getOperation().walk(
        [&](tlx::RematerializedRangeOp op) { ranges.push_back(op); });
    for (auto op : ranges)
      if (failed(lowerRange(op)))
        return signalPassFailure();
  }
};

} // namespace

namespace utlx {

std::unique_ptr<Pass> createLowerRematerializedRangePass() {
  return std::make_unique<LowerRematerializedRangePass>();
}

void registerLowerRematerializedRangePass() {
  PassRegistration<LowerRematerializedRangePass>();
}

} // namespace utlx
