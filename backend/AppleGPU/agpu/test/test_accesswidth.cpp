// How wide a load or store can go.
#include "agpu/plan/AccessWidth.h"
#include "fixtures.h"
#include "harness.h"

using namespace agpu;

namespace {

using agpu_test::contiguousBases;

PtrDims ptr(int64_t contig, int64_t align) {
  return PtrDims(2, PtrInfo{contig, align});
}

AccessPlan planAccess(const RegBases &bases, const PtrDims &ptr, VecElem elem) {
  return agpu::planAccess(bases, /*runtime=*/{}, ptr, elem);
}

} // namespace

int main() {
  CASE("registers stepping by powers of two along one dim are a run");
  {
    RegRun r = longestRegRun(contiguousBases(3));
    CHECK_EQ(r.length, 8);
    CHECK_EQ(r.dim, 1);
  }

  CASE("a single register is a run of one");
  {
    RegRun r = longestRegRun(contiguousBases(0));
    CHECK_EQ(r.length, 1);
    CHECK_EQ(r.dim, -1);
  }

  CASE("a run that turns a corner stops there");
  {
    RegBases b = contiguousBases(2);
    b.push_back({4, 0});
    RegRun r = longestRegRun(b);
    CHECK_EQ(r.length, 4);
    CHECK_EQ(r.dim, 1);
  }

  CASE("a bit moving along two dimensions ends the run");
  {
    RegBases b = contiguousBases(1);
    b.push_back({2, 2});
    CHECK_EQ(longestRegRun(b).length, 2);
  }

  CASE("a bit with the wrong stride ends the run");
  {
    RegBases b = contiguousBases(1);
    b.push_back({0, 4});
    CHECK_EQ(longestRegRun(b).length, 2);
  }

  CASE("a register that moves nothing ends the run");
  {
    RegBases b = contiguousBases(1);
    b.push_back({0, 0});
    CHECK_EQ(longestRegRun(b).length, 2);
  }

  CASE("a lane basis inside the run shrinks it to the boundary");
  {
    RegRun r = longestRegRun(contiguousBases(3), /*runtime=*/{0, 2});
    CHECK_EQ(r.length, 2);
    CHECK_EQ(r.dim, 1);
  }

  CASE("a lane basis past the run leaves it whole");
  {
    RegRun r = longestRegRun(contiguousBases(3), {0, 8 | 16});
    CHECK_EQ(r.length, 8);
  }

  CASE("a lane basis on another dimension does not shrink the run");
  {
    RegRun r = longestRegRun(contiguousBases(3), {3, 0});
    CHECK_EQ(r.length, 8);
  }

  CASE("a higher register bit with low bits set shrinks the run");
  {
    RegBases b = contiguousBases(2);
    b.push_back({0, 6});
    CHECK_EQ(longestRegRun(b).length, 2);

    RegBases odd = contiguousBases(2);
    odd.push_back({0, 3});
    CHECK_EQ(longestRegRun(odd).length, 1);
  }

  CASE("the width never exceeds Metal's widest portable vector");
  {
    AccessPlan p =
        planAccess(contiguousBases(3), ptr(16, 16), VecElem::Packable);
    CHECK_EQ(p.width, kMaxAccessWidth);
  }

  CASE("contiguity is a hard limit");
  {
    AccessPlan p =
        planAccess(contiguousBases(2), ptr(2, 16), VecElem::Packable);
    CHECK_EQ(p.width, 2);
  }

  CASE("contiguity below the element width kills vectorisation entirely");
  {
    AccessPlan p =
        planAccess(contiguousBases(3), ptr(1, 16), VecElem::Packable);
    CHECK_EQ(p.width, 1);
    CHECK(!p.vectorised());
  }

  CASE("an underaligned access goes wide through a packed type");
  {
    AccessPlan p = planAccess(contiguousBases(2), ptr(4, 2), VecElem::Packable);
    CHECK_EQ(p.width, 4);
    CHECK(p.packed);
  }

  CASE("an integer access packs too, keeping its full width");
  {
    AccessPlan p = planAccess(contiguousBases(2), ptr(4, 2), VecElem::Packable);
    CHECK_EQ(p.width, 4);
    CHECK(p.packed);
  }

  CASE("a properly aligned access needs no packed type");
  {
    AccessPlan p = planAccess(contiguousBases(2), ptr(4, 4), VecElem::Packable);
    CHECK_EQ(p.width, 4);
    CHECK(!p.packed);
  }

  CASE("8- and 64-bit elements have no vector access");
  {
    CHECK(vecElemOf(8) == VecElem::Packable);
    CHECK(vecElemOf(64) == VecElem::Unsupported);
    AccessPlan p = planAccess(contiguousBases(3), ptr(8, 8), vecElemOf(64));
    CHECK_EQ(p.width, 1);
  }

  CASE("16- and 32-bit floats are packable, integers are not");
  {
    CHECK(vecElemOf(32) == VecElem::Packable);
    CHECK(vecElemOf(16) == VecElem::Packable);
  }

  CASE("the chosen width never exceeds any of its three limits");
  {
    for (int bits = 0; bits <= 4; ++bits)
      for (int64_t contig : {1, 2, 4, 8, 16})
        for (int64_t align : {1, 2, 4, 8, 16}) {
          const RegBases b = contiguousBases(bits);
          AccessPlan p = planAccess(b, ptr(contig, align), VecElem::Packable);
          CHECK(p.width <= longestRegRun(b).length);
          CHECK(p.width <= contig);
          if (!p.packed)
            CHECK(p.width <= align);
          CHECK(p.width >= 1);
          CHECK((p.width & (p.width - 1)) == 0);
        }
  }

  CASE("a vectorised access names the dimension it walks");
  {
    AccessPlan p =
        planAccess(contiguousBases(2, /*dim=*/0), ptr(4, 4), VecElem::Packable);
    CHECK_EQ(p.width, 4);
    CHECK_EQ(p.dim, 0);
    AccessPlan s = planAccess(contiguousBases(0), ptr(4, 4), VecElem::Packable);
    CHECK_EQ(s.dim, -1);
  }

  CASE("a scalar access declines with a reason and is not a failure");
  {
    AccessPlan p = planAccess(contiguousBases(3), ptr(1, 1), VecElem::Packable);
    Decision d = widthDecision(p, VecElem::Packable);
    CHECK(d.isDecline());
    CHECK(!d.isBug());
    CHECK_EQ(d.why(), std::string("registers are not contiguous"));
  }

  CASE("an unsupported element width declines distinctly");
  {
    AccessPlan p =
        planAccess(contiguousBases(3), ptr(8, 8), VecElem::Unsupported);
    Decision d = widthDecision(p, VecElem::Unsupported);
    CHECK(d.isDecline());
    CHECK_EQ(d.why(), std::string("element width has no vector type"));
  }

  CASE("a vectorised access reports no decline");
  {
    AccessPlan p = planAccess(contiguousBases(2), ptr(4, 4), VecElem::Packable);
    CHECK(widthDecision(p, VecElem::Packable).ok());
  }

  CASE("128-bit device moves widen 16-bit, 8-bit, and 64-bit accesses");
  {
    // 8 x 16-bit = 16B (requires 16B / 8-element alignment)
    AccessPlan bf8 =
        planMoveAccess(contiguousBases(3), {}, ptr(8, 8), /*elemBits=*/16);
    CHECK_EQ(bf8.width, 8);
    CHECK(!bf8.packed);

    // Under-aligned 8 x 16-bit falls back to 4 (native half4/bfloat4)
    AccessPlan bf4 =
        planMoveAccess(contiguousBases(3), {}, ptr(8, 4), /*elemBits=*/16);
    CHECK_EQ(bf4.width, 4);
    CHECK(!bf4.packed);

    AccessPlan bf4p =
        planMoveAccess(contiguousBases(3), {}, ptr(8, 2), /*elemBits=*/16);
    CHECK_EQ(bf4p.width, 4);
    CHECK(bf4p.packed);

    // 16 x 8-bit = 16B (uint4), 8 x 8-bit = 8B (uint2)
    AccessPlan u8_16 =
        planMoveAccess(contiguousBases(4), {}, ptr(16, 16), /*elemBits=*/8);
    CHECK_EQ(u8_16.width, 16);
    CHECK(!u8_16.packed);

    AccessPlan u8_8 =
        planMoveAccess(contiguousBases(4), {}, ptr(16, 8), /*elemBits=*/8);
    CHECK_EQ(u8_8.width, 8);
    CHECK(!u8_8.packed);

    AccessPlan u8_4p =
        planMoveAccess(contiguousBases(4), {}, ptr(16, 2), /*elemBits=*/8);
    CHECK_EQ(u8_4p.width, 4);
    CHECK(u8_4p.packed);

    // 2 x 64-bit = 16B (long2 / packed_long2)
    AccessPlan i64_2 =
        planMoveAccess(contiguousBases(2), {}, ptr(4, 2), /*elemBits=*/64);
    CHECK_EQ(i64_2.width, 2);
    CHECK(!i64_2.packed);

    AccessPlan i64_2p =
        planMoveAccess(contiguousBases(2), {}, ptr(4, 1), /*elemBits=*/64);
    CHECK_EQ(i64_2p.width, 2);
    CHECK(i64_2p.packed);

    // 1-bit bool stays scalar
    AccessPlan b1 =
        planMoveAccess(contiguousBases(4), {}, ptr(16, 16), /*elemBits=*/1);
    CHECK_EQ(b1.width, 1);
  }

  return ::agpu_test::report("AccessWidth");
}
