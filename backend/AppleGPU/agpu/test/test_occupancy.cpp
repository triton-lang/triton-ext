#include "agpu/cost/Occupancy.h"
#include "harness.h"

using namespace agpu::cost;

int main() {
  CASE("the register file reproduces every measured pipeline width");
  {
    // Kernels compiled on M1 Pro whose width Metal chose (none pinned): the
    // highest register their disassembly touches, plus one, and
    // maxTotalThreadsPerThreadgroup.
    const struct {
      int64_t regs, maxThreads;
    } measured[] = {
        {66, 768},  {81, 576},  {82, 576},  {83, 576},  {109, 448}, {113, 448},
        {114, 448}, {120, 384}, {121, 384}, {125, 384}, {128, 384},
    };
    for (const auto &m : measured)
      CHECK_EQ(threadsForRegs(m.regs), m.maxThreads);
  }

  CASE("a full-register kernel is the widest launch always admitted");
  {
    CHECK_EQ(kAlwaysAdmittedThreads, 384);
    CHECK_EQ(threadsForRegs(kMaxRegsPerThread), kAlwaysAdmittedThreads);
  }

  CASE("threadgroup memory is a step function of the declared pool");
  {
    CHECK_EQ(tgResidency(15360), 4);
    CHECK_EQ(tgResidency(20480), 3);
    CHECK_EQ(tgResidency(20736), 2);
    CHECK_EQ(tgResidency(7680), 8);
  }

  CASE("registers cap residency below what threadgroup memory allows");
  {
    CHECK_EQ(certainResidency(4096, 64), 6);
    CHECK_EQ(certainResidency(4096, 128), 3);
    CHECK_EQ(certainResidency(4096, 256), 1);
    CHECK_EQ(certainResidency(4096, 512), 1);
    CHECK_EQ(certainResidency(32768, 128), 1);
    CHECK_EQ(certainResidency(20480, 128), 3);
  }

  CASE("the typical kernel stops threadgroup memory binding at six");
  {
    CHECK_EQ(regResidency(RegisterBand{}.typical, 128), 6);
  }

  CASE("a smaller pool gains where some register count in the band gains");
  {
    CHECK(gainsResidency(32768, 20480, 128));
    CHECK(gainsResidency(12288, 9216, 128));
    CHECK(!gainsResidency(8192, 6144, 128));
    CHECK(!gainsResidency(20480, 20480, 128));
  }

  CASE("a larger pool loses only where the band says it does");
  {
    CHECK(!losesResidency(4000, 4336, 128));
    CHECK(losesResidency(20480, 20736, 128));
    CHECK(losesResidency(8192, 9216, 32));
  }

  CASE("a certain gain holds at every register count");
  {
    CHECK(certainlyGainsResidency(32768, 17408, 128));
    CHECK(!certainlyGainsResidency(12288, 9216, 128));
    CHECK(!certainlyGainsResidency(32768, 16384, 256));
  }

  CASE("DeviceProfile parameterizes Apple7/8 vs Apple9+ Dynamic Caching");
  {
    const DeviceProfile m1 = DeviceProfile::forFamily(7);
    const DeviceProfile m3Default = DeviceProfile::forFamily(9);
    const DeviceProfile m3Wide = DeviceProfile::apple9(131072);
    CHECK(!m1.dynamicCaching);
    CHECK(m3Default.dynamicCaching);
    CHECK(m3Default.hasMetal40);
    // Default Apple9 keeps the measured 60 KiB budget so M4 Pro is never
    // changed without measurement; an explicit wider budget relaxes the cliff.
    CHECK_EQ(m3Default.tgCoreBudgetBytes, kTGCoreBudgetBytes);
    CHECK(losesResidency(20480, 20736, 128, RegisterBand{}, m1));
    CHECK(!losesResidency(20480, 20736, 128, RegisterBand{}, m3Wide));
  }

  CASE("RegisterBand::forFragments bounds lo by accumulator pressure");
  {
    // 128x128 tile = 256 fragments across 4 warps -> >= 128 regs per thread.
    const RegisterBand big = RegisterBand::forFragments(256, 4);
    CHECK_EQ(big.lo, 128);
    CHECK_EQ(big.typical, 128);
    // At 128 regs, 128 threads/TG gives regResidency == 3, so shrinking below
    // 20480B cannot gain residency even optimistically.
    CHECK(!gainsResidency(20480, 15360, 128, big));
    const RegisterBand small = RegisterBand::forFragments(16, 4);
    CHECK_EQ(small.lo, 8);
    CHECK_EQ(small.typical, 67);
  }

  return ::agpu_test::report("Occupancy");
}
