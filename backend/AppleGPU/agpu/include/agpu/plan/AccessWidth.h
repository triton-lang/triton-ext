// AccessWidth.h - how wide a load or store can go.
//
// A run of `w` consecutive registers is one w-wide access iff:
//
//   (a) the registers are adjacent along a single tensor dimension;
//   (b) the pointer is contiguous and w-aligned along that dimension;
//   (c) the run does not straddle a lane, warp or block boundary.
#ifndef AGPU_ACCESS_WIDTH_H
#define AGPU_ACCESS_WIDTH_H

#include "agpu/core/Decline.h"

#include <cstdint>
#include <vector>

namespace agpu {

// `bases[b][d]` is how far register bit `b` moves along dimension `d`.
using RegBases = std::vector<std::vector<int32_t>>;

// Condition (c)'s input: the xor of every runtime basis (lane, warp, block)
// along each dimension. The bases are disjoint powers of two here, so the xor
// is an or.
using RuntimeSpan = std::vector<int32_t>;

// What the pointer analysis knows about one dimension.
struct PtrInfo {
  int64_t contiguity = 1; // consecutive elements the pointer walks
  int64_t alignment = 1;  // elements the base address is aligned to
};

// One entry per tensor dimension, indexed by the dimension the run walks.
using PtrDims = std::vector<PtrInfo>;

// Metal's portable vector widths stop at 4.
inline constexpr int64_t kMaxAccessWidth = 4;

// Metal's device memory pipe issues up to 128-bit (16-byte) transactions.
// Native vector types stop at 4 elements, so 8x 16-bit and 8/16x 8-bit moves
// widen further through naturally aligned uint2/uint4 transfers.
inline constexpr int64_t kMaxMoveBytes = 16;

inline int64_t maxMoveWidthOf(unsigned elemBits) {
  switch (elemBits) {
  case 8:
    return 16; // 16x8-bit = 16B (uint4) or 8x8-bit = 8B (uint2)
  case 16:
    return 8; // 8x16-bit = 16B (uint4)
  case 32:
    return 4; // 4x32-bit = 16B (float4/int4/uint4)
  case 64:
    return 2; // 2x64-bit = 16B (long2/ulong2)
  default:
    return 1;
  }
}

// Every element here has a `packed_` vector form, so only contiguity forces a
// demotion. 64-bit is excluded.
enum class VecElem {
  Packable,    // a packed_* form exists, so alignment can be relaxed
  Unsupported, // no vector access worth taking
};

inline VecElem vecElemOf(unsigned bits) {
  if (bits != 8 && bits != 16 && bits != 32)
    return VecElem::Unsupported;
  return VecElem::Packable;
}

// Conditions (a) and (c). Register bit `b` must move by `2^b` along one fixed
// dimension and by nothing along any other. A runtime basis with a low bit set
// along that dimension interleaves other threads' elements, so the run shrinks
// until every outside basis clears its bits. Length 1 with dim -1 means the
// registers are not adjacent.
struct RegRun {
  int64_t length = 1;
  int dim = -1;
};

inline RegRun longestRegRun(const RegBases &bases,
                            const RuntimeSpan &runtime = {}) {
  RegRun run;
  int dim = -1;
  int runLog2 = 0;
  for (std::size_t b = 0; b < bases.size(); ++b) {
    int hit = -1;
    bool bad = false;
    for (std::size_t d = 0; d < bases[b].size(); ++d) {
      const int32_t basis = bases[b][d];
      if (basis == 0)
        continue;
      if (hit >= 0 || basis != (std::int32_t(1) << b)) {
        bad = true;
        break;
      }
      hit = (int)d;
    }
    if (bad || hit < 0)
      break;
    if (dim >= 0 && hit != dim)
      break; // the run turned a corner
    dim = hit;
    ++runLog2;
  }

  if (runLog2 > 0) {
    int32_t outside = dim < (int)runtime.size() ? runtime[dim] : 0;
    for (std::size_t b = (std::size_t)runLog2; b < bases.size(); ++b)
      if (dim < (int)bases[b].size())
        outside |= bases[b][dim];
    while (runLog2 > 0 && (outside & ((1 << runLog2) - 1)))
      --runLog2;
  }

  run.length = (int64_t)1 << runLog2;
  run.dim = runLog2 > 0 ? dim : -1;
  return run;
}

// Condition (b): contiguity is a hard limit; alignment is relaxed through
// MSL's packed vectors, which align only to the element.
struct WidthLimit {
  int64_t width = 1;
  bool packed = false; // needs a packed_* vector type to be legal
};

inline WidthLimit limitFor(int64_t run, const PtrInfo &ptr, VecElem elem) {
  WidthLimit lim;
  if (elem == VecElem::Unsupported)
    return lim;

  int64_t width = run < kMaxAccessWidth ? run : kMaxAccessWidth;
  while (width > 1 && ptr.contiguity < width)
    width >>= 1;

  // Under-aligned for the vector type: use the packed spelling.
  if (width > 1 && ptr.alignment < width)
    lim.packed = true;
  lim.width = width;
  return lim;
}

// Condition (b) for device moves up to 128 bits (`kMaxMoveBytes`).
// Widths beyond `kMaxAccessWidth` (8x16-bit, 8/16x8-bit) travel via `uint2` /
// `uint4` and require natural alignment (8B / 16B); under-aligned accesses
// fall back to at most 4 elements so `packed_*` remains element-aligned.
inline WidthLimit limitForMove(int64_t run, const PtrInfo &ptr,
                               unsigned elemBits) {
  WidthLimit lim;
  const int64_t maxW = maxMoveWidthOf(elemBits);
  if (maxW <= 1)
    return lim;

  int64_t width = run < maxW ? run : maxW;
  while (width > 1 && ptr.contiguity < width)
    width >>= 1;
  while (width > kMaxAccessWidth && ptr.alignment < width)
    width >>= 1;

  if (width > 1 && ptr.alignment < width)
    lim.packed = true;
  lim.width = width;
  return lim;
}

// The whole answer for one access.
struct AccessPlan {
  int64_t width = 1;
  int dim = -1;
  bool packed = false;

  bool vectorised() const { return width > 1; }
};

// `ptr` is indexed by dimension; this picks the one the run walks.
inline AccessPlan planAccess(const RegBases &bases, const RuntimeSpan &runtime,
                             const PtrDims &ptr, VecElem elem) {
  AccessPlan p;
  if (elem == VecElem::Unsupported)
    return p;

  const RegRun run = longestRegRun(bases, runtime);
  if (run.dim < 0)
    return p;

  const PtrInfo pi = run.dim < (int)ptr.size() ? ptr[run.dim] : PtrInfo{};
  const WidthLimit lim = limitFor(run.length, pi, elem);
  p.width = lim.width;
  p.packed = lim.packed;
  p.dim = lim.width > 1 ? run.dim : -1;
  return p;
}

// Device-move width planner supporting 128-bit transactions: 8x 16-bit via
// uint4, 8/16x 8-bit via uint2/uint4, 4x 32-bit, and 2x 64-bit via
// long2/ulong2.
inline AccessPlan planMoveAccess(const RegBases &bases,
                                 const RuntimeSpan &runtime, const PtrDims &ptr,
                                 unsigned elemBits) {
  AccessPlan p;
  if (maxMoveWidthOf(elemBits) <= 1)
    return p;

  const RegRun run = longestRegRun(bases, runtime);
  if (run.dim < 0)
    return p;

  const PtrInfo pi = run.dim < (int)ptr.size() ? ptr[run.dim] : PtrInfo{};
  const WidthLimit lim = limitForMove(run.length, pi, elemBits);
  p.width = lim.width;
  p.packed = lim.packed;
  p.dim = lim.width > 1 ? run.dim : -1;
  return p;
}

// Why an access could not be vectorised, for the decline channel.
inline Decision widthDecision(const AccessPlan &p, VecElem elem) {
  if (p.vectorised())
    return Decision::emitted();
  if (elem == VecElem::Unsupported)
    return Decision::declined("accessWidth",
                              "element width has no vector type");
  return Decision::declined("accessWidth", "registers are not contiguous");
}

} // namespace agpu

#endif // AGPU_ACCESS_WIDTH_H
