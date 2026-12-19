#include "AgpuLayout.h"

#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVectorExtras.h"

namespace mlir::triton::applegpu::bridge {

namespace {

// `ll` over `axes` alone, flattened into one dimension.
LinearLayout flattenAxes(const LinearLayout &ll, ArrayRef<int> axes) {
  const auto outDims = llvm::to_vector(ll.getOutDimNames());
  const auto kept =
      llvm::map_to_vector(axes, [&](int a) { return outDims[a]; });
  const LinearLayout sub =
      ll.sublayout(llvm::to_vector(ll.getInDimNames()), kept);
  return sub.reshapeOuts({{outDims.front(), sub.getTotalOutDimSize()}});
}

// True if all threads can use the same register mapping without moving data.
// A thread bit may map to zero where `src` is replicated.
bool isRegisterRename(const LinearLayout &cvt, const LinearLayout &src,
                      MLIRContext *ctx) {
  const auto kReg = StringAttr::get(ctx, lldim::Register);
  for (StringAttr in : cvt.getInDimNames()) {
    for (StringAttr out : cvt.getOutDimNames())
      if (in != out && !cvt.sublayoutIsZero({in}, {out}))
        return false;
    if (in == kReg || !cvt.hasOutDim(in))
      continue;

    const unsigned freeBits = freeBitsOf(src, ctx, in);
    for (int b = 0, n = cvt.getInDimSizeLog2(in); b < n; ++b) {
      const int32_t from = cvt.getBasis(in, b, in);
      const bool replicated =
          b >= src.getInDimSizeLog2(in) || (freeBits >> b & 1);
      if (from != (1 << b) && !(from == 0 && replicated))
        return false;
    }
  }
  return true;
}

} // namespace

std::optional<SmallVector<int>> registersThroughRebind(RankedTensorType srcTy,
                                                       RankedTensorType resTy,
                                                       int newAxis) {
  // Skip size-1 source axes: they are broadcast.
  SmallVector<int> srcAxes, resAxes;
  for (int s = 0, r = 0; r < resTy.getRank(); ++r) {
    if (r == newAxis)
      continue;
    if (srcTy.getDimSize(s) != 1) {
      srcAxes.push_back(s);
      resAxes.push_back(r);
    }
    ++s;
  }

  const LinearLayout resLL = gpu::toLinearLayout(resTy);
  MLIRContext *ctx = resTy.getContext();
  const int64_t regs = registerCount(resLL, ctx);
  if (srcAxes.empty())
    return SmallVector<int>(regs, 0);

  const LinearLayout src = flattenAxes(gpu::toLinearLayout(srcTy), srcAxes);
  const LinearLayout cvt = flattenAxes(resLL, resAxes).invertAndCompose(src);
  if (!isRegisterRename(cvt, src, ctx))
    return std::nullopt;

  const agpu::LayoutBasis fromReg{basisRow(
      cvt, ctx, lldim::Register, StringAttr::get(ctx, lldim::Register))};
  return llvm::map_to_vector(llvm::seq<int>(0, regs), [&](int r) {
    return (int)fromReg.registerConstant(r);
  });
}

} // namespace mlir::triton::applegpu::bridge
