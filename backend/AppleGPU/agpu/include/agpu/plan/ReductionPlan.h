// ReductionPlan - the topology of a reduction, decided before any AST exists.
//
// The result key comes from `dropAxis` on the source key.
#ifndef AGPU_REDUCTION_PLAN_H
#define AGPU_REDUCTION_PLAN_H

#include "agpu/core/Units.h"
#include "agpu/cost/CodeSize.h"
#include "agpu/plan/Combiner.h"
#include "agpu/plan/Elementwise.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include <vector>

namespace agpu {

// A register's coordinate vector, used as group identity.
class CoordKey {
public:
  using Storage = std::vector<int32_t>;

  CoordKey() = default;
  explicit CoordKey(Storage c) : coords_(std::move(c)) {}
  CoordKey(std::initializer_list<int32_t> c) : coords_(c) {}

  CoordKey dropAxis(int axis) const {
    assert(axis >= 0 && axis < (int)coords_.size());
    Storage out;
    out.reserve(coords_.size() - 1);
    for (int d = 0; d < (int)coords_.size(); ++d)
      if (d != axis)
        out.push_back(coords_[d]);
    return CoordKey(std::move(out));
  }

  int rank() const { return (int)coords_.size(); }
  int32_t at(int d) const { return coords_[d]; }
  const Storage &coords() const { return coords_; }

  bool operator==(const CoordKey &o) const { return coords_ == o.coords_; }
  bool operator!=(const CoordKey &o) const { return !(*this == o); }
  bool operator<(const CoordKey &o) const { return coords_ < o.coords_; }

private:
  Storage coords_;
};

// The registers whose coordinates agree on every dimension but the reduced
// one, folded into a single value.
struct ReductionGroup {
  CoordKey key;                // survivor coordinate, axis dropped
  std::vector<int> sourceRegs; // registers folded together, in order
};

// A cross-lane or cross-warp reduction step. `xorOffset` is the shuffle
// distance; the emitter turns it into simd_shuffle_xor.
struct ReduceStep {
  int64_t xorOffset = 0;
};

// Threadgroup scratch for the cross-warp phase, when there is one.
struct ScratchLayout {
  // numWarps * (uniformLanes ? 1 : warpSize): every warp publishes, including
  // ones outside this reduction's subset. When all 32 lanes already folded to
  // the same value, lane 0 may publish alone (`uniformLanes`, 32x less
  // scratch).
  int64_t slotsPerOperand = 0;
  int64_t warpSize = kWarpSize;

  // Slots between consecutive survivor groups' publishes; zero when groups
  // share one range.
  int64_t groupStride = 0;

  bool uniformLanes = false;

  int64_t slotFor(int64_t warp, int64_t lane) const {
    return uniformLanes ? warp : warp * warpSize + lane;
  }

  int64_t groupBase(int64_t group) const { return group * groupStride; }

  // The same address with the warp as a runtime value: the caller adds its
  // lane when `!uniformLanes`.
  int64_t warpStride() const { return uniformLanes ? 1 : warpSize; }

  int64_t anchorSlots(int64_t warpIndex) const {
    return warpIndex * warpStride();
  }
};

struct ReductionPlan {
  int reducedAxis = 0;

  std::vector<ReductionGroup> groups;

  // Lane bits whose basis moves the reduced axis: each contributes one XOR
  // shuffle step, emitted high bit first.
  std::vector<ReduceStep> laneSteps;

  // Warp ids in the cross-warp combine, as xor offsets from the executing
  // warp's anchor. Empty when lane-local. Every subset
  // shares these offsets; the anchor makes them absolute.
  std::vector<int> warpSubset;

  // Bits of the warp id the reduction spans. The anchor of the executing
  // warp's subset is `warpId & ~warpMask`.
  unsigned warpMask = 0;

  ScratchLayout scratch;

  // What each operand accumulates. Empty means one f32 operand.
  std::vector<ElemType> elems;

  // Registers each operand occupies. Groups address registers by index from
  // the reduced tensor's layout, so operands that disagree read the wrong
  // element. Empty means one operand.
  std::vector<int64_t> regsPerOperand;

  Combiner combiner = Combiner::Generic;
  MathPolicy mathPolicy = MathPolicy::Strict;

  // Whether the lane phase folded all `warpSize` lanes together, so every lane
  // in a warp holds the same value entering the cross-warp phase.
  bool lanesUniform(int64_t warpSize) const {
    unsigned covered = 0;
    for (const ReduceStep &s : laneSteps)
      covered |= (unsigned)s.xorOffset;
    return covered == (unsigned)(warpSize - 1);
  }

  // The whole-simdgroup fold that replaces the lane ladder, or null when the
  // ladder stands. The steps must cover every lane bit: a partial fold would
  // cross groups that the reduction keeps apart.
  const char *laneIntrinsic(int64_t warpSize) const {
    if (elems.size() > 1 || !lanesUniform(warpSize))
      return nullptr;
    // bfloat MinF/MaxF fold via f32 keys (Strict) or direct f32 simd_min/max
    // (Fast).
    if ((combiner == Combiner::MinF || combiner == Combiner::MaxF) &&
        elemAt(0) == bf16())
      return combiner == Combiner::MaxF ? msl::builtin::simd::Max
                                        : msl::builtin::simd::Min;
    return simdReduceFn(combiner, elemAt(0));
  }

  // simd_min/max flush f32/bf16 subnormals; their integer forms fold keys
  // exactly (and give bfloat a 1-instruction warp fold).
  bool laneFoldsKeys(int64_t warpSize) const {
    if (!laneIntrinsic(warpSize) ||
        (combiner != Combiner::MinF && combiner != Combiner::MaxF))
      return false;
    const CompareBy by = compareByFor(elemAt(0), mathPolicy);
    return by == CompareBy::F32Key || by == CompareBy::Bf16Key;
  }

  // Whole-warp SIMD intrinsic for the cross-warp phase when `warpSubset` is
  // contiguous from 0..k-1, lanes are already uniform and there are enough
  // warps to pay for it.
  const char *warpIntrinsic() const {
    if (!scratch.uniformLanes || elems.size() > 1 ||
        warpSubset.size() > (std::size_t)scratch.warpSize ||
        cost::foldsWarpsBySlot((int64_t)warpSubset.size(),
                               laneFoldsKeys(scratch.warpSize)))
      return nullptr;
    for (std::size_t wi = 0; wi < warpSubset.size(); ++wi)
      if (warpSubset[wi] != (int64_t)wi)
        return nullptr;
    return laneIntrinsic(scratch.warpSize);
  }

  ElemType elemAt(int k) const {
    return k < (int)elems.size() ? elems[(std::size_t)k] : f32();
  }

  // Whether every operand is addressed by the same register indices.
  bool operandsShareLayout() const {
    for (std::size_t k = 1; k < regsPerOperand.size(); ++k)
      if (regsPerOperand[k] != regsPerOperand[0])
        return false;
    return true;
  }

  bool crossWarp() const { return warpSubset.size() > 1; }

  // The mask that clears the reduced bits, as the emitted expression needs it.
  unsigned anchorMask(int64_t numWarps) const {
    return ~warpMask & (unsigned)(numWarps - 1);
  }
  int groupCount() const { return (int)groups.size(); }

  // The group a result register belongs to, by its own coordinates.
  int groupFor(const CoordKey &resultKey) const {
    for (int i = 0; i < (int)groups.size(); ++i)
      if (groups[i].key == resultKey)
        return i;
    return -1;
  }
};

// Bits whose basis is non-zero along the reduced axis.
inline unsigned
reduceMaskFromBases(const std::vector<int32_t> &basesAlongAxis) {
  unsigned mask = 0;
  for (int b = 0; b < (int)basesAlongAxis.size(); ++b)
    if (basesAlongAxis[b] != 0)
      mask |= (1u << b);
  return mask;
}

// Every value of the masked bits, below `numWarps`.
inline std::vector<int> subsetsOf(unsigned mask, int numWarps) {
  std::vector<int> bits;
  for (int b = 0; (1 << b) < numWarps; ++b)
    if (mask & (1u << b))
      bits.push_back(b);
  std::vector<int> vals;
  for (int s = 0; s < (1 << bits.size()); ++s) {
    int v = 0;
    for (int i = 0; i < (int)bits.size(); ++i)
      if (s & (1 << i))
        v |= (1 << bits[i]);
    if (v < numWarps)
      vals.push_back(v);
  }
  return vals;
}

// Lane XOR steps from a lane mask, high bit first.
inline std::vector<ReduceStep> laneStepsFromMask(unsigned laneMask) {
  std::vector<ReduceStep> steps;
  for (int bit = 31; bit >= 0; --bit) {
    unsigned m = 1u << bit;
    if (laneMask & m)
      steps.push_back(ReduceStep{(int64_t)m});
  }
  return steps;
}

// Group registers by survivor coordinate, deduplicating registers whose full
// coordinates repeat: a replicated value folds once.
//
// `regCoords[r]` is register r's full coordinate vector.
inline std::vector<ReductionGroup>
groupSurvivors(const std::vector<CoordKey> &regCoords, int axis) {
  std::vector<CoordKey> seenFull;
  std::vector<ReductionGroup> groups;
  for (int r = 0; r < (int)regCoords.size(); ++r) {
    const CoordKey &full = regCoords[r];
    if (std::find(seenFull.begin(), seenFull.end(), full) != seenFull.end())
      continue;
    seenFull.push_back(full);
    CoordKey key = full.dropAxis(axis);
    auto it =
        std::find_if(groups.begin(), groups.end(),
                     [&](const ReductionGroup &g) { return g.key == key; });
    if (it == groups.end())
      groups.push_back(ReductionGroup{key, {r}});
    else
      it->sourceRegs.push_back(r);
  }
  // Deterministic order, sorted by key.
  std::sort(groups.begin(), groups.end(),
            [](const ReductionGroup &a, const ReductionGroup &b) {
              return a.key < b.key;
            });
  return groups;
}

// What the layout says about one reduction.
struct ReductionFacts {
  int axis = 0;
  std::vector<CoordKey> regCoords; // register r's full coordinate vector
  std::vector<int32_t> laneBases;  // the reduced axis's lane bases, per bit
  std::vector<int32_t> warpBases;
  int64_t numWarps = 1;
  std::vector<ElemType> elems;
  std::vector<int64_t> regsPerOperand;
  Combiner combiner = Combiner::Generic;
  MathPolicy mathPolicy = MathPolicy::Strict;
};

inline Decision reductionDecline(const ReductionFacts &f) {
  if (groupSurvivors(f.regCoords, f.axis).empty())
    return Decision::declined("tt.reduce", "no survivor group for this layout");
  for (std::size_t k = 1; k < f.regsPerOperand.size(); ++k)
    if (f.regsPerOperand[k] != f.regsPerOperand[0])
      return Decision::declined(
          "tt.reduce", "the operands are not addressed by the same registers");
  return Decision::emitted();
}

inline ReductionPlan planReduction(const ReductionFacts &f) {
  ReductionPlan p;
  p.reducedAxis = f.axis;
  p.groups = groupSurvivors(f.regCoords, f.axis);
  p.laneSteps = laneStepsFromMask(reduceMaskFromBases(f.laneBases));
  p.warpMask = reduceMaskFromBases(f.warpBases);
  p.warpSubset = subsetsOf(p.warpMask, (int)f.numWarps);
  p.elems = f.elems;
  p.regsPerOperand = f.regsPerOperand;
  p.combiner = f.combiner;
  p.mathPolicy = f.mathPolicy;
  // numWarps slots per group: every warp publishes, including ones this
  // reduction does not span.
  if (p.crossWarp()) {
    const bool uni =
        p.lanesUniform(kWarpSize) &&
        !cost::publishesEveryLane(f.numWarps, (int64_t)p.groups.size());
    const int64_t perWarp = uni ? 1 : kWarpSize;
    const int64_t groupSlots = f.numWarps * perWarp;
    p.scratch = ScratchLayout{(int64_t)p.groups.size() * groupSlots, kWarpSize,
                              groupSlots, uni};
  }
  return p;
}

} // namespace agpu

#endif // AGPU_REDUCTION_PLAN_H
