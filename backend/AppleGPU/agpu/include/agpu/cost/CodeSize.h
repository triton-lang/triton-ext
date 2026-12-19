// CodeSize.h - what the emitter spends code on: how large a function may grow
// before Metal's compiler fails, when K steps roll into a loop, how far a
// rolled loop unrolls again, and when a masked load earns a peeled fast path.
// Every code-size knob lives here.
#ifndef AGPU_COST_CODE_SIZE_H
#define AGPU_COST_CODE_SIZE_H

#include "agpu/msl/Analysis.h"

#include <cstdint>

namespace agpu::cost {

// Metal's compiler dies with std::bad_alloc under PromoteMemToReg/SROA on an
// oversized function. Not derived from anything; a guess biased toward rolling
// too early.
inline constexpr int64_t kDeclBudget = 10000;

// Below this many fragment declarations, rolling K frees too little of the
// budget to be worth a re-walk. Unmeasured.
inline constexpr int64_t kRollFragFloor = 1024;

// Past this many MMAs a function rolls its K steps whatever its size, keeping
// register pressure low enough to preserve threadgroup residency.
inline constexpr int64_t kRollMmaFloor = 128;

// A rolled panel K loop unrolls until a trip holds about this many MMAs.
// Unmeasured.
inline constexpr int64_t kUnrollCount = 8;

// The fewest registers a masked load must fill to earn a peeled unconditional
// fast path beside its guarded one.
inline constexpr int64_t kMaskFastPathMinRegs = 4;

// Depth and step caps for dot epilogue drain-chain discovery in AgpuDotChain.
inline constexpr int kDrainChainMaxDepth = 12;
inline constexpr int kDrainChainMaxSteps = 6;

// The most warps a cross-warp fold combines slot by slot before one simd
// intrinsic over the slots is cheaper. A keyed min/max pays for its key at
// every slot.
inline constexpr int64_t kSlotFoldMaxWarps = 8;
inline constexpr int64_t kKeyedSlotFoldMaxWarps = 4;

inline constexpr bool foldsWarpsBySlot(int64_t warps, bool keyed) {
  return warps <= (keyed ? kKeyedSlotFoldMaxWarps : kSlotFoldMaxWarps);
}

// A lone result gives every lane its own slot: the scratch stays small and the
// lanes do not all read the same address.
inline constexpr bool publishesEveryLane(int64_t warps, int64_t results) {
  return results == 1 && warps <= kSlotFoldMaxWarps;
}

inline constexpr int64_t kRollBatchOpFloor = 400;

// Rolling may add at most 1/this more thread steps.
inline constexpr int64_t kRollBatchSlackDiv = 8;

inline constexpr int64_t threadSteps(int64_t elems, int64_t threads) {
  return (elems + threads - 1) / threads;
}

inline constexpr bool rolledBatchKeepsThreadsBusy(int64_t unrolledSteps,
                                                  int64_t rolledSteps) {
  return rolledSteps <= unrolledSteps + unrolledSteps / kRollBatchSlackDiv;
}

inline bool withinDeclBudget(const msl::FuncSize &s) {
  return s.optimiserLoad() <= kDeclBudget;
}

// Over the budget, with enough fragments that rolling brings it back.
inline bool rollingFitsBudget(const msl::FuncSize &s) {
  return !withinDeclBudget(s) && s.fragDecls >= kRollFragFloor;
}

inline bool rollsK(const msl::FuncSize &s) {
  return rollingFitsBudget(s) || s.mma > kRollMmaFloor;
}

} // namespace agpu::cost

#endif // AGPU_COST_CODE_SIZE_H
