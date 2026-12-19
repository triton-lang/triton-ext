// Occupancy.h - how many threadgroups a core keeps resident, and what moving
// the pool does to that. Every threadgroup-memory judgment in the planner is
// made here.
//
// A core keeps as many threadgroups as both its threadgroup memory and its
// register file hold. The pool is known when it is planned; the register count
// only once Metal compiles the kernel, so each judgment holds across a band of
// register counts.
#ifndef AGPU_COST_OCCUPANCY_H
#define AGPU_COST_OCCUPANCY_H

#include <algorithm>
#include <cstdint>

namespace agpu::cost {

// What a core hands out across concurrently resident threadgroups on Apple7/8
// (M1/M2). Measured on M1 Pro: a 20480-byte pool keeps three resident, 20736
// bytes two.
inline constexpr int64_t kTGCoreBudgetBytes = 61440;

// The register file, in 32-bit registers per core, and the most one thread may
// hold. A pipeline's maxTotalThreadsPerThreadgroup is the threads the file
// holds at the kernel's register count, allocated four at a time, in steps of
// 64 threads. `test_occupancy` holds the M1 Pro kernels this was fitted to.
inline constexpr int64_t kRegisterFileWords = 53248;
inline constexpr int64_t kMaxRegsPerThread = 128;
inline constexpr int64_t kRegisterGranule = 4;
inline constexpr int64_t kThreadStep = 64;

// Hardware occupancy parameters per Apple GPU family. Apple7/8 (M1/M2) use a
// fixed per-core threadgroup memory partition (60 KiB) and static register
// file (53248 words). Apple9+ (M3/M4/M5) use Dynamic Caching, unifying
// threadgroup memory, register file, and L1/cache allocation dynamically so
// there is no hard 60 KiB threadgroup residency cliff.
struct DeviceProfile {
  int appleFamily = 7;
  int64_t tgCoreBudgetBytes = kTGCoreBudgetBytes;
  int64_t registerFileWords = kRegisterFileWords;
  int64_t maxRegsPerThread = kMaxRegsPerThread;
  int64_t registerGranule = kRegisterGranule;
  int64_t threadStep = kThreadStep;
  bool dynamicCaching = false;
  bool hasMetal32 = true;
  bool hasMetal40 = false;

  static constexpr DeviceProfile apple7() { return DeviceProfile{}; }

  static constexpr DeviceProfile apple8() {
    DeviceProfile p;
    p.appleFamily = 8;
    return p;
  }

  static constexpr DeviceProfile apple9(int64_t tgBudget = kTGCoreBudgetBytes) {
    DeviceProfile p;
    p.appleFamily = 9;
    // Dynamic Caching pools TG memory with L1/registers per core. Keep the
    // measured 60 KiB default until M3/M4/M5 occupancy curves are benchmarked;
    // callers can pass an explicit budget for A/B experiments.
    p.tgCoreBudgetBytes = tgBudget;
    p.dynamicCaching = true;
    p.hasMetal32 = true;
    p.hasMetal40 = true;
    return p;
  }

  static constexpr DeviceProfile forFamily(int family) {
    if (family >= 9) {
      DeviceProfile p = apple9();
      p.appleFamily = family;
      return p;
    }
    if (family == 8)
      return apple8();
    return apple7();
  }
};

// Threadgroups that stay resident when a pool of `bytes` is declared. A step
// function: on Apple7/8 15 KB gives four, 22 KB gives two.
inline constexpr int64_t
tgResidency(int64_t bytes, DeviceProfile prof = DeviceProfile::apple7()) {
  return bytes > 0 ? prof.tgCoreBudgetBytes / bytes : prof.tgCoreBudgetBytes;
}

inline constexpr int64_t
threadsForRegs(int64_t regs, DeviceProfile prof = DeviceProfile::apple7()) {
  const int64_t alloc = (regs + prof.registerGranule - 1) /
                        prof.registerGranule * prof.registerGranule;
  return prof.registerFileWords / alloc / prof.threadStep * prof.threadStep;
}

// Widest launch Metal admits regardless of register appetite: a kernel holding
// every register it may compiles to this, and a wider launch is then rejected
// at dispatch as OutOfResources.
inline constexpr int64_t kAlwaysAdmittedThreads =
    threadsForRegs(kMaxRegsPerThread);

// Threadgroups the register file keeps at `regs` per thread. A launch wider
// than that is pinned, so the compiler fits one.
inline constexpr int64_t
regResidency(int64_t regs, int64_t threadsPerTG,
             DeviceProfile prof = DeviceProfile::apple7()) {
  return std::max<int64_t>(1, threadsForRegs(regs, prof) / threadsPerTG);
}

inline constexpr int64_t
residency(int64_t bytes, int64_t threadsPerTG, int64_t regs,
          DeviceProfile prof = DeviceProfile::apple7()) {
  return std::min(tgResidency(bytes, prof),
                  regResidency(regs, threadsPerTG, prof));
}

// The register counts a kernel may compile to. Source liveness misses the
// compiled count because Metal hoists fragment loads by its own heuristics;
// `typical` (corpus median for pool-using kernels) decides what the band
// leaves open.
struct RegisterBand {
  int64_t lo = 1;
  int64_t hi = kMaxRegsPerThread;
  int64_t typical = 67;

  // Lower-bound register usage from live 8x8 fp32 accumulator fragments: each
  // fragment holds 2 scalars per lane, spread across `numWarps` warps.
  static constexpr RegisterBand forFragments(int64_t nFrag, int64_t numWarps) {
    RegisterBand b;
    const int64_t warps = std::max<int64_t>(1, numWarps);
    const int64_t minAccRegs = (2 * nFrag + warps - 1) / warps;
    b.lo = std::clamp<int64_t>(minAccRegs, 1, b.hi);
    if (b.typical < b.lo)
      b.typical = b.lo;
    return b;
  }
};

// Threadgroups every register count in the band keeps.
inline constexpr int64_t
certainResidency(int64_t bytes, int64_t threadsPerTG, RegisterBand band = {},
                 DeviceProfile prof = DeviceProfile::apple7()) {
  return residency(bytes, threadsPerTG, band.hi, prof);
}

// Moving the pool from `from` to `to` bytes. Residency moves one way with the
// pool and moves most at the fewest registers, so a gain is certain once it
// holds at the band's top and ruled out once it fails at its bottom; between
// them the typical count decides.
inline constexpr bool
gainsResidency(int64_t from, int64_t to, int64_t threadsPerTG,
               RegisterBand band = {},
               DeviceProfile prof = DeviceProfile::apple7()) {
  if (residency(to, threadsPerTG, band.hi, prof) >
      residency(from, threadsPerTG, band.hi, prof))
    return true;
  if (residency(to, threadsPerTG, band.lo, prof) <=
      residency(from, threadsPerTG, band.lo, prof))
    return false;
  return residency(to, threadsPerTG, band.typical, prof) >
         residency(from, threadsPerTG, band.typical, prof);
}

inline constexpr bool
losesResidency(int64_t from, int64_t to, int64_t threadsPerTG,
               RegisterBand band = {},
               DeviceProfile prof = DeviceProfile::apple7()) {
  return gainsResidency(to, from, threadsPerTG, band, prof);
}

// For a choice whose downside is certain: a spill, or a bank pad given up.
inline constexpr bool
certainlyGainsResidency(int64_t from, int64_t to, int64_t threadsPerTG,
                        RegisterBand band = {},
                        DeviceProfile prof = DeviceProfile::apple7()) {
  return certainResidency(to, threadsPerTG, band, prof) >
         certainResidency(from, threadsPerTG, band, prof);
}

} // namespace agpu::cost

#endif // AGPU_COST_OCCUPANCY_H
