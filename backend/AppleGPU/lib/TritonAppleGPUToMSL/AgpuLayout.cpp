// The layout queries that cost real work: each applies the layout once per
// register, lane or warp, so they compile once here and not in every
// translation unit that asks.
#include "AgpuLayout.h"
#include "AgpuEmitter.h"

namespace mlir::triton::applegpu::bridge {

// The memo lives beside what it memoises: elemsPerLane costs registers x 32
// layout applications and the shuffle proof asks for the same type twice.
const std::vector<std::vector<int64_t>> &
AgpuEmitter::elemsPerLaneOf(RankedTensorType rt) {
  const auto it = elemsPerLane_.find(rt.getAsOpaquePointer());
  if (it != elemsPerLane_.end())
    return it->second;
  return elemsPerLane_.emplace(rt.getAsOpaquePointer(), elemsPerLane(rt))
      .first->second;
}

// Which elements one warp of a layout holds, as a set of flat indices.
std::set<int64_t> elemsOfWarp(RankedTensorType rt, int32_t warp) {
  const LinearLayout ll = gpu::toLinearLayout(rt);
  const DimAttrs dims(rt.getContext());
  if (!ll.hasInDim(dims.lane))
    return {};

  const ArrayRef<int64_t> shape = rt.getShape();
  const int32_t lanes = ll.getInDimSize(dims.lane);
  const int64_t regs = ll.hasInDim(dims.reg) ? ll.getInDimSize(dims.reg) : 1;
  std::set<int64_t> out;
  for (int64_t r = 0; r < regs; ++r)
    for (int32_t l = 0; l < lanes; ++l) {
      const std::optional<SmallVector<int32_t>> coord =
          applyAt(ll, dims, shape, (int32_t)r, l, warp, 0);
      if (!coord)
        return {};
      out.insert(flatIndex(shape, *coord));
    }
  return out;
}

// Whether two layouts put the same elements in the same warp, which is what
// a `simd_shuffle` needs since it only moves values within a warp. `order`
// renumbers the source into the result's element numbering.
bool warpsAgree(RankedTensorType srcTy, RankedTensorType resTy,
                llvm::ArrayRef<int32_t> order) {
  const LinearLayout srcLL = gpu::toLinearLayout(srcTy);
  const LinearLayout resLL = gpu::toLinearLayout(resTy);
  const DimAttrs dims(srcTy.getContext());
  const int32_t srcWarps =
      srcLL.hasInDim(dims.warp) ? srcLL.getInDimSize(dims.warp) : 1;
  const int32_t resWarps =
      resLL.hasInDim(dims.warp) ? resLL.getInDimSize(dims.warp) : 1;
  if (srcWarps != resWarps)
    return false;

  const std::optional<std::vector<int64_t>> renumber =
      order.empty() ? std::optional<std::vector<int64_t>>()
                    : transposedElemMap(srcTy, resTy, order);
  if (!order.empty() && !renumber)
    return false;

  for (int32_t w = 0; w < srcWarps; ++w) {
    const std::set<int64_t> from = elemsOfWarp(srcTy, w);
    const std::set<int64_t> to = elemsOfWarp(resTy, w);
    if (from.empty() || to.empty() || from.size() != to.size())
      return false;

    std::set<int64_t> moved;
    for (int64_t e : from) {
      if (!renumber) {
        moved.insert(e);
        continue;
      }
      if (e < 0 || e >= (int64_t)renumber->size())
        return false;
      moved.insert((*renumber)[(std::size_t)e]);
    }
    if (moved != to)
      return false;
  }
  return true;
}

// Which element every (register, lane) of warp `warp` holds, indexed
// [register][lane]. Empty when the layout has no full warp dimension.
std::vector<std::vector<int64_t>> elemsPerLaneAtWarp(RankedTensorType rt,
                                                     int32_t warp) {
  const LinearLayout ll = gpu::toLinearLayout(rt);
  const DimAttrs dims(rt.getContext());
  if (!ll.hasInDim(dims.lane) ||
      ll.getInDimSize(dims.lane) != (int32_t)agpu::kWarpSize)
    return {};
  const int32_t warps = ll.hasInDim(dims.warp) ? ll.getInDimSize(dims.warp) : 1;
  if (warp < 0 || warp >= warps)
    return {};

  const ArrayRef<int64_t> shape = rt.getShape();
  const int64_t regs = ll.hasInDim(dims.reg) ? ll.getInDimSize(dims.reg) : 1;
  std::vector<std::vector<int64_t>> out;
  out.reserve((std::size_t)regs);
  for (int64_t r = 0; r < regs; ++r) {
    std::vector<int64_t> perLane;
    perLane.reserve((std::size_t)agpu::kWarpSize);
    for (int32_t l = 0; l < (int32_t)agpu::kWarpSize; ++l) {
      const std::optional<SmallVector<int32_t>> coord =
          applyAt(ll, dims, shape, (int32_t)r, l, warp, 0);
      if (!coord)
        return {};
      perLane.push_back(flatIndex(shape, *coord));
    }
    out.push_back(std::move(perLane));
  }
  return out;
}

std::vector<std::vector<int64_t>> elemsPerLane(RankedTensorType rt) {
  return elemsPerLaneAtWarp(rt, 0);
}

bool rebindAgreesAcrossThreads(RankedTensorType srcTy, RankedTensorType resTy,
                               llvm::ArrayRef<int> fromReg, bool isReshape,
                               int expandAxis) {
  const LinearLayout srcLL = gpu::toLinearLayout(srcTy);
  const LinearLayout resLL = gpu::toLinearLayout(resTy);
  const DimAttrs dims(srcTy.getContext());

  const int32_t srcLanes =
      srcLL.hasInDim(dims.lane) ? srcLL.getInDimSize(dims.lane) : 1;
  const int32_t resLanes =
      resLL.hasInDim(dims.lane) ? resLL.getInDimSize(dims.lane) : 1;
  const int32_t srcWarps =
      srcLL.hasInDim(dims.warp) ? srcLL.getInDimSize(dims.warp) : 1;
  const int32_t resWarps =
      resLL.hasInDim(dims.warp) ? resLL.getInDimSize(dims.warp) : 1;
  if (srcLanes != resLanes && srcLanes != 1 && resLanes != 1)
    return false;
  if (srcWarps != resWarps && srcWarps != 1 && resWarps != 1)
    return false;

  const int32_t lanes = std::max(srcLanes, resLanes);
  const int32_t warps = std::max(srcWarps, resWarps);
  const ArrayRef<int64_t> srcShape = srcTy.getShape();
  const ArrayRef<int64_t> resShape = resTy.getShape();
  const int64_t srcRegs =
      srcLL.hasInDim(dims.reg) ? srcLL.getInDimSize(dims.reg) : 1;

  for (int32_t w = 0; w < warps; ++w) {
    const int32_t sw = srcWarps == 1 ? 0 : w;
    const int32_t rw = resWarps == 1 ? 0 : w;
    for (int32_t l = 0; l < lanes; ++l) {
      const int32_t sl = srcLanes == 1 ? 0 : l;
      const int32_t rl = resLanes == 1 ? 0 : l;
      for (std::size_t r = 0; r < fromReg.size(); ++r) {
        const int sr = fromReg[r];
        if (sr < 0 || sr >= srcRegs)
          return false;
        const std::optional<SmallVector<int32_t>> sc =
            applyAt(srcLL, dims, srcShape, sr, sl, sw, 0);
        const std::optional<SmallVector<int32_t>> rc =
            applyAt(resLL, dims, resShape, (int32_t)r, rl, rw, 0);
        if (!sc || !rc)
          return false;
        if (isReshape) {
          if (flatIndex(srcShape, *sc) != flatIndex(resShape, *rc))
            return false;
          continue;
        }
        if (resShape.size() == srcShape.size()) {
          for (std::size_t d = 0; d < srcShape.size(); ++d) {
            const int32_t want = srcShape[d] == 1 ? 0 : (*rc)[d];
            if ((*sc)[d] != want)
              return false;
          }
        } else if (resShape.size() == srcShape.size() + 1) {
          std::size_t s = 0;
          for (std::size_t d = 0; d < resShape.size(); ++d) {
            if (expandAxis >= 0 && (int)d == expandAxis)
              continue;
            if (expandAxis < 0 &&
                !(s < srcShape.size() && resShape[d] == srcShape[s])) {
              if (resShape[d] != 1)
                return false;
              continue;
            }
            if (s >= srcShape.size() || (*sc)[s] != (*rc)[d])
              return false;
            ++s;
          }
          if (s != srcShape.size())
            return false;
        } else {
          return false;
        }
      }
    }
  }
  return true;
}

namespace {

int32_t xorApply(llvm::ArrayRef<int32_t> basis, int32_t x) {
  int32_t v = 0;
  for (std::size_t b = 0; b < basis.size(); ++b)
    if (x & (1 << b))
      v ^= basis[b];
  return v;
}

bool dimIsZeroOn(const LinearLayout &ll, StringAttr inDim, StringAttr outDim) {
  if (!ll.hasInDim(inDim) || !ll.hasOutDim(outDim))
    return true;
  for (int b = 0, n = ll.getInDimSizeLog2(inDim); b < n; ++b)
    if (ll.getBasis(inDim, b, outDim) != 0)
      return false;
  return true;
}

// Whether `inDim -> outDim` in `cvt` is identity up to bits that are free in
// `srcLL` (replicated in source, where invertAndCompose picks 0).
bool dimPreserved(const LinearLayout &cvt, const LinearLayout &srcLL,
                  StringAttr dim, unsigned srcFree) {
  if (!cvt.hasInDim(dim))
    return true;
  const int n = cvt.getInDimSizeLog2(dim);
  const int srcN = srcLL.hasInDim(dim) ? srcLL.getInDimSizeLog2(dim) : 0;
  for (int b = 0; b < n; ++b) {
    const int32_t got = cvt.hasOutDim(dim) ? cvt.getBasis(dim, b, dim) : 0;
    const bool freeBit = (b >= srcN) || ((srcFree & (1u << b)) != 0);
    if (got == (1 << b))
      continue;
    if (got == 0 && freeBit)
      continue;
    return false;
  }
  return true;
}

// Rename `ll`'s output dims in order to `targetNames` (keeping only dims listed
// in `keepIndices`).
LinearLayout projectAndRenameOutDims(const LinearLayout &ll,
                                     llvm::ArrayRef<int> keepIndices,
                                     llvm::ArrayRef<StringAttr> targetNames) {
  SmallVector<StringAttr, 4> inDims(ll.getInDimNames().begin(),
                                    ll.getInDimNames().end());
  SmallVector<StringAttr, 4> allOut(ll.getOutDimNames().begin(),
                                    ll.getOutDimNames().end());
  LinearLayout::BasesT bases;
  for (StringAttr inD : inDims) {
    const int nBits = ll.getInDimSizeLog2(inD);
    std::vector<std::vector<int32_t>> dimBases;
    dimBases.reserve((std::size_t)nBits);
    for (int b = 0; b < nBits; ++b) {
      std::vector<int32_t> vec;
      vec.reserve(keepIndices.size());
      for (int idx : keepIndices)
        vec.push_back(ll.getBasis(inD, b, allOut[(std::size_t)idx]));
      dimBases.push_back(std::move(vec));
    }
    bases[inD] = std::move(dimBases);
  }
  SmallVector<std::pair<StringAttr, int32_t>, 4> outDims;
  for (std::size_t i = 0; i < keepIndices.size(); ++i)
    outDims.push_back({targetNames[i],
                       ll.getOutDimSize(allOut[(std::size_t)keepIndices[i]])});
  return LinearLayout(std::move(bases), outDims, /*requireSurjective=*/false);
}

} // namespace

bool composedRebind(const LayoutCache &cache, RankedTensorType srcTy,
                    RankedTensorType resTy, int expandAxis,
                    std::vector<int> &fromReg) {
  fromReg.clear();
  const ArrayRef<int64_t> srcShape = srcTy.getShape();
  const ArrayRef<int64_t> resShape = resTy.getShape();
  const LinearLayout &srcLL = cache.get(srcTy);
  const LinearLayout &resLL = cache.get(resTy);
  const DimAttrs &dims = cache.dims();

  SmallVector<int, 4> srcKeep, resKeep;
  if (resShape.size() == srcShape.size()) {
    for (std::size_t d = 0; d < srcShape.size(); ++d) {
      if (srcShape[d] == 1)
        continue;
      if (srcShape[d] != resShape[d])
        return false;
      srcKeep.push_back((int)d);
      resKeep.push_back((int)d);
    }
  } else if (resShape.size() == srcShape.size() + 1) {
    std::size_t s = 0;
    for (std::size_t d = 0; d < resShape.size(); ++d) {
      if (expandAxis >= 0 && (int)d == expandAxis)
        continue;
      if (expandAxis < 0 &&
          !(s < srcShape.size() && resShape[d] == srcShape[s])) {
        if (resShape[d] != 1)
          return false;
        continue;
      }
      if (s >= srcShape.size() || srcShape[s] != resShape[d])
        return false;
      if (srcShape[s] > 1) {
        srcKeep.push_back((int)s);
        resKeep.push_back((int)d);
      }
      ++s;
    }
    if (s != srcShape.size())
      return false;
  } else {
    return false;
  }

  const int64_t resRegs = cache.registerCount(resTy);
  const int64_t srcRegs = cache.registerCount(srcTy);
  if (srcKeep.empty()) {
    if (srcRegs <= 0)
      return false;
    fromReg.assign((std::size_t)resRegs, 0);
    return true;
  }

  SmallVector<StringAttr, 4> targetNames;
  {
    SmallVector<StringAttr, 4> srcOuts(srcLL.getOutDimNames().begin(),
                                       srcLL.getOutDimNames().end());
    for (int idx : srcKeep)
      targetNames.push_back(srcOuts[(std::size_t)idx]);
  }
  const LinearLayout srcProj =
      projectAndRenameOutDims(srcLL, srcKeep, targetNames);
  const LinearLayout resProj =
      projectAndRenameOutDims(resLL, resKeep, targetNames);
  if (!srcProj.isSurjective())
    return false;
  for (StringAttr outD : targetNames)
    if (resProj.getOutDimSize(outD) > srcProj.getOutDimSize(outD))
      return false;

  const LinearLayout cvt = resProj.invertAndCompose(srcProj);
  MLIRContext *ctx = srcTy.getContext();
  const unsigned srcFreeLane = freeBitsOf(srcProj, ctx, lldim::Lane);
  const unsigned srcFreeWarp = freeBitsOf(srcProj, ctx, lldim::Warp);

  // Pure in-register rebind: reg -> reg only; lane/warp/block stay local.
  if (!dimIsZeroOn(cvt, dims.reg, dims.lane) ||
      !dimIsZeroOn(cvt, dims.reg, dims.warp) ||
      !dimIsZeroOn(cvt, dims.reg, dims.block) ||
      !dimIsZeroOn(cvt, dims.lane, dims.reg) ||
      !dimIsZeroOn(cvt, dims.lane, dims.warp) ||
      !dimIsZeroOn(cvt, dims.lane, dims.block) ||
      !dimIsZeroOn(cvt, dims.warp, dims.reg) ||
      !dimIsZeroOn(cvt, dims.warp, dims.lane) ||
      !dimIsZeroOn(cvt, dims.warp, dims.block) ||
      !dimIsZeroOn(cvt, dims.block, dims.reg) ||
      !dimIsZeroOn(cvt, dims.block, dims.lane) ||
      !dimIsZeroOn(cvt, dims.block, dims.warp))
    return false;

  if (!dimPreserved(cvt, srcProj, dims.lane, srcFreeLane) ||
      !dimPreserved(cvt, srcProj, dims.warp, srcFreeWarp))
    return false;

  const agpu::BasisRow r2r = basisRow(cvt, dims.reg, dims.reg);
  fromReg.reserve((std::size_t)resRegs);
  for (int64_t r = 0; r < resRegs; ++r) {
    const int sr = (int)xorApply(r2r, (int32_t)r);
    if (sr < 0 || sr >= srcRegs)
      return false;
    fromReg.push_back(sr);
  }
  return true;
}

agpu::ShufflePlan composedShuffle(const LayoutCache &cache,
                                  RankedTensorType srcTy,
                                  RankedTensorType resTy,
                                  llvm::ArrayRef<int32_t> order,
                                  bool &needsReplicatedFallback) {
  needsReplicatedFallback = false;
  const LinearLayout &srcLL = cache.get(srcTy);
  const LinearLayout &resLL = cache.get(resTy);
  const DimAttrs &dims = cache.dims();

  if (!srcLL.hasInDim(dims.lane) || !resLL.hasInDim(dims.lane) ||
      srcLL.getInDimSize(dims.lane) != (int32_t)agpu::kWarpSize ||
      resLL.getInDimSize(dims.lane) != (int32_t)agpu::kWarpSize)
    return {};

  const int32_t srcWarps =
      srcLL.hasInDim(dims.warp) ? srcLL.getInDimSize(dims.warp) : 1;
  const int32_t resWarps =
      resLL.hasInDim(dims.warp) ? resLL.getInDimSize(dims.warp) : 1;
  if (srcWarps != resWarps)
    return {};

  // Align src output dims to res output dims (applying transpose `order` if
  // present: result axis `d` comes from source axis `order[d]`).
  SmallVector<int, 4> srcIndices;
  SmallVector<StringAttr, 4> resOuts(resLL.getOutDimNames().begin(),
                                     resLL.getOutDimNames().end());
  if (order.empty()) {
    if (srcTy.getRank() != resTy.getRank()) {
      needsReplicatedFallback = true;
      return {};
    }
    for (int d = 0; d < resTy.getRank(); ++d)
      srcIndices.push_back(d);
  } else {
    if ((int)order.size() != resTy.getRank() ||
        srcTy.getRank() != resTy.getRank())
      return {};
    for (int32_t s : order) {
      if (s < 0 || s >= srcTy.getRank())
        return {};
      srcIndices.push_back((int)s);
    }
  }

  const LinearLayout srcAligned =
      projectAndRenameOutDims(srcLL, srcIndices, resOuts);
  if (!srcAligned.isSurjective()) {
    needsReplicatedFallback = true;
    return {};
  }
  for (StringAttr outD : resOuts)
    if (resLL.getOutDimSize(outD) > srcAligned.getOutDimSize(outD)) {
      needsReplicatedFallback = true;
      return {};
    }

  const bool srcInvertible = srcAligned.isInvertible();
  const LinearLayout cvt = resLL.invertAndCompose(srcAligned);
  MLIRContext *ctx = srcTy.getContext();
  const unsigned srcFreeWarp = freeBitsOf(srcAligned, ctx, lldim::Warp);

  // In-warp shuffle valid identically for every warp iff:
  // 1) reg and lane never cross warp/block boundaries,
  // 2) warp maps identically to warp (modulo free src warp bits) and does not
  //    perturb reg or lane,
  // 3) lane does not affect srcReg (every lane reads the same srcReg per
  //    resReg so one `simd_shuffle` suffices).
  const bool inWarpLinear =
      dimIsZeroOn(cvt, dims.reg, dims.warp) &&
      dimIsZeroOn(cvt, dims.reg, dims.block) &&
      dimIsZeroOn(cvt, dims.lane, dims.warp) &&
      dimIsZeroOn(cvt, dims.lane, dims.block) &&
      dimIsZeroOn(cvt, dims.lane, dims.reg) &&
      dimIsZeroOn(cvt, dims.warp, dims.reg) &&
      dimIsZeroOn(cvt, dims.warp, dims.lane) &&
      dimIsZeroOn(cvt, dims.warp, dims.block) &&
      dimPreserved(cvt, srcAligned, dims.warp, srcFreeWarp);

  if (!inWarpLinear) {
    // A replicated source can have multiple valid holders across lanes/warps;
    // let the caller try the element-table fallback for replicated sources.
    needsReplicatedFallback = !srcInvertible;
    return {};
  }

  const int64_t resRegs = cache.registerCount(resTy);
  const agpu::BasisRow r2r = basisRow(cvt, dims.reg, dims.reg);
  const agpu::BasisRow r2l = basisRow(cvt, dims.reg, dims.lane);
  const agpu::BasisRow l2l = basisRow(cvt, dims.lane, dims.lane);

  std::vector<int> srcRegs;
  std::vector<std::vector<int32_t>> laneMaps;
  srcRegs.reserve((std::size_t)resRegs);
  laneMaps.reserve((std::size_t)resRegs);
  for (int64_t r = 0; r < resRegs; ++r) {
    srcRegs.push_back((int)xorApply(r2r, (int32_t)r));
    const int32_t baseLane = xorApply(r2l, (int32_t)r);
    std::vector<int32_t> lanes((std::size_t)agpu::kWarpSize);
    for (int32_t l = 0; l < (int32_t)agpu::kWarpSize; ++l)
      lanes[(std::size_t)l] = baseLane ^ xorApply(l2l, l);
    laneMaps.push_back(std::move(lanes));
  }
  return agpu::planShuffle(srcRegs, laneMaps);
}

} // namespace mlir::triton::applegpu::bridge
