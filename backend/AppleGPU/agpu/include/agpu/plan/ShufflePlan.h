// ShufflePlan.h - a layout change that never leaves the warp.
//
// When every destination element already lives in the destination lane's own
// simdgroup, the conversion is a lane permutation: `simd_shuffle` moves it
// with no threadgroup traffic and no barrier.
#ifndef AGPU_SHUFFLE_PLAN_H
#define AGPU_SHUFFLE_PLAN_H

#include "agpu/core/Decline.h"
#include "agpu/core/Units.h"

#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace agpu {

// One destination register: its value is `srcReg` of lane `srcLane[dstLane]`,
// all within the destination thread's own warp.
struct ShuffleStep {
  int srcReg = 0;
  std::vector<int32_t> srcLane; // indexed by destination lane
  int permIndex = -1; // index into ShufflePlan::perms, or -1 if identity

  // A plain register rebind: every lane reads its own.
  bool identity() const {
    for (std::size_t l = 0; l < srcLane.size(); ++l)
      if (srcLane[l] != (int32_t)l)
        return false;
    return true;
  }
};

// One distinct non-identity lane permutation shared by the steps that use it.
struct ShufflePerm {
  std::vector<int32_t> lanes;
  bool linear = false;
  std::vector<int32_t> basis;
  int32_t offset = 0;
};

// Whether one permutation is linear over GF(2): `srcLane[l]` is the xor of
// basis vectors over the set bits of `l`. Checked exhaustively, since a
// permutation can agree on the basis vectors and disagree elsewhere.
inline bool permIsLinear(const std::vector<int32_t> &perm,
                         std::vector<int32_t> &basis, int32_t &offset) {
  basis.clear();
  offset = 0;
  if (perm.empty())
    return false;

  // Affine: `lane ^ k` maps 0 to k.
  offset = perm[0];

  // basis[b] is where the lane with only bit b set lands, minus the offset.
  for (std::size_t b = 0; (1u << b) < perm.size(); ++b)
    basis.push_back(perm[1u << b] ^ offset);

  for (std::size_t l = 0; l < perm.size(); ++l) {
    int32_t acc = offset;
    for (std::size_t b = 0; b < basis.size(); ++b)
      if (l & (1u << b))
        acc ^= basis[b];
    if (acc != perm[l]) {
      basis.clear();
      offset = 0;
      return false;
    }
  }
  return true;
}

struct ShufflePlan {
  std::vector<ShuffleStep> steps;
  std::vector<ShufflePerm> perms;
  bool linearLanePerm = false;
  std::vector<int32_t> laneBasis;
  int32_t laneOffset = 0; // where lane 0 lands

  // Any non-empty in-warp plan is usable: each distinct non-identity lane
  // permutation gets its own lane index variable.
  bool usable() const { return !steps.empty(); }

  // The first non-identity permutation, or null when every step is identity.
  const std::vector<int32_t> *shufflePerm() const {
    return perms.empty() ? nullptr : &perms.front().lanes;
  }

  // Every step reads its own lane: the conversion is a rename.
  bool isRebind() const {
    for (const ShuffleStep &s : steps)
      if (!s.identity())
        return false;
    return !steps.empty();
  }

  // Shuffles the emitter actually issues.
  int64_t shuffleCount() const {
    int64_t n = 0;
    for (const ShuffleStep &s : steps)
      if (!s.identity())
        ++n;
    return n;
  }
};

// `laneMaps[r][l]` is the lane destination register `r` of lane `l` reads
// from; `srcRegs[r]` is which source register. A caller with an element from
// another warp passes nothing and gets an unusable plan.
inline ShufflePlan
planShuffle(const std::vector<int> &srcRegs,
            const std::vector<std::vector<int32_t>> &laneMaps) {
  ShufflePlan p;
  if (srcRegs.size() != laneMaps.size())
    return p;

  for (std::size_t r = 0; r < srcRegs.size(); ++r) {
    // A lane index outside the warp is not a shuffle at all.
    for (int32_t l : laneMaps[r])
      if (l < 0 || l >= (int32_t)kWarpSize)
        return ShufflePlan();
    ShuffleStep st{srcRegs[r], laneMaps[r], -1};
    if (!st.identity()) {
      int pi = -1;
      for (std::size_t i = 0; i < p.perms.size(); ++i)
        if (p.perms[i].lanes == st.srcLane) {
          pi = (int)i;
          break;
        }
      if (pi < 0) {
        ShufflePerm sp;
        sp.lanes = st.srcLane;
        sp.linear = permIsLinear(sp.lanes, sp.basis, sp.offset);
        pi = (int)p.perms.size();
        p.perms.push_back(std::move(sp));
      }
      st.permIndex = pi;
    }
    p.steps.push_back(std::move(st));
  }

  if (!p.perms.empty()) {
    p.linearLanePerm = p.perms.front().linear;
    p.laneBasis = p.perms.front().basis;
    p.laneOffset = p.perms.front().offset;
  }
  return p;
}

// `elems[r][l]` is the element register `r` of lane `l` holds, as a flat
// index into the tensor. For each destination register and lane, find the
// source (register, lane) holding that element.
//
// One destination register must read the same source register in every lane:
// `simd_shuffle` shuffles one variable across the warp.
inline ShufflePlan
planShuffleFromElems(const std::vector<std::vector<int64_t>> &srcElems,
                     const std::vector<std::vector<int64_t>> &dstElems) {
  if (srcElems.empty() || dstElems.empty())
    return ShufflePlan();

  // Which (register, lane) of the source holds each element.
  std::map<int64_t, std::pair<int, int32_t>> holder;
  for (std::size_t r = 0; r < srcElems.size(); ++r) {
    if (srcElems[r].size() != kWarpSize)
      return ShufflePlan();
    for (std::size_t l = 0; l < srcElems[r].size(); ++l)
      holder.emplace(srcElems[r][l], std::make_pair((int)r, (int32_t)l));
  }

  std::vector<int> srcRegs;
  std::vector<std::vector<int32_t>> laneMaps;
  for (const std::vector<int64_t> &wanted : dstElems) {
    if (wanted.size() != kWarpSize)
      return ShufflePlan();

    int reg = -1;
    std::vector<int32_t> lanes;
    for (int64_t want : wanted) {
      const auto it = holder.find(want);
      if (it == holder.end())
        return ShufflePlan(); // the element is in another warp
      if (reg < 0)
        reg = it->second.first;
      else if (reg != it->second.first)
        return ShufflePlan(); // one shuffle reads one variable
      lanes.push_back(it->second.second);
    }
    srcRegs.push_back(reg);
    laneMaps.push_back(std::move(lanes));
  }
  return planShuffle(srcRegs, laneMaps);
}

// The pool round trip is always correct, just slower.
inline Decision shuffleDecision(const ShufflePlan &p) {
  if (p.usable())
    return Decision::emitted();
  return Decision::declined("convertLayout", "elements cross a warp boundary");
}

} // namespace agpu

#endif // AGPU_SHUFFLE_PLAN_H
