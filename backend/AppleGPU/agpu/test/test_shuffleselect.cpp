// Complementary-mask pair-sum shuffle collapse: proves mask properties over
// all 32 lanes and fails closed whenever the proof does not hold.
#include "agpu/emit/EmitPrune.h"
#include "agpu/msl/Context.h"
#include "agpu/msl/ShuffleSelect.h"
#include "agpu/msl/ValueNumber.h"
#include "harness.h"
#include "render.h"

using namespace agpu;
using agpu_test::render;

namespace {

std::size_t countOf(const std::string &text, const std::string &needle) {
  std::size_t n = 0, pos = 0;
  while ((pos = text.find(needle, pos)) != std::string::npos) {
    ++n;
    pos += needle.size();
  }
  return n;
}

void runPipeline(msl::Context &c, msl::Block &body,
                 const std::vector<std::pair<msl::Str, msl::Type>> &params) {
  msl::reuseEqualValues(c, body, params);
  if (msl::collapseMaskedShuffleSums(c, body, "lane"))
    msl::reuseEqualValues(c, body, params);
  pruneDead(body);
}

} // namespace

int main() {
  const msl::Type i32 = msl::Context::i32();
  const msl::Type i16 = msl::Type::scalar(msl::Scalar::I16);
  const msl::Type f32 = msl::Context::f32();
  const msl::Type u32 = msl::Context::u32();

  CASE("complementary pair sums collapse two shuffles into one");
  {
    msl::Context c;
    msl::Block body{
        c.declStmt(i32, "k1", c.lit(1)),
        c.declStmt(i32, "x", c.subscript(c.var("in"), c.var("lane"))),
        c.declStmt(i32, "bit",
                   c.binary(msl::BinOp::And,
                            c.binary(msl::BinOp::Shr, c.var("lane"), c.lit(2)),
                            c.lit(1))),
        c.declStmt(i32, "inv",
                   c.binary(msl::BinOp::Sub, c.var("k1"), c.var("bit"))),
        c.declStmt(i32, "ml",
                   c.binary(msl::BinOp::Mul, c.var("x"), c.var("inv"))),
        c.declStmt(i32, "pl",
                   c.call("simd_shuffle_xor", {c.var("ml"), c.lit(4, u32)})),
        c.declStmt(i32, "left",
                   c.binary(msl::BinOp::Add, c.var("ml"), c.var("pl"))),
        c.declStmt(i32, "mr",
                   c.binary(msl::BinOp::Mul, c.var("x"), c.var("bit"))),
        c.declStmt(i32, "pr",
                   c.call("simd_shuffle_xor", {c.var("mr"), c.lit(4, u32)})),
        c.declStmt(i32, "right",
                   c.binary(msl::BinOp::Add, c.var("mr"), c.var("pr"))),
        c.assign(c.var("out_l"), c.var("left")),
        c.assign(c.var("out_r"), c.var("right")),
    };
    runPipeline(c, body, {{"lane", i32}});
    const std::string t = render(body);
    CHECK(countOf(t, "simd_shuffle_xor") == 1);
    CHECK(countOf(t, "simd_shuffle_xor(x, 4u)") == 1);
    CHECK(countOf(t, "inv ? x : ") == 1);
    CHECK(countOf(t, "bit ? x : ") == 1);
    CHECK(countOf(t, "ml") == 0);
    CHECK(countOf(t, "mr") == 0);
  }

  CASE("widened short mask-mul sums also collapse to one shuffle");
  {
    msl::Context c;
    msl::Block body{
        c.declStmt(i32, "k1", c.lit(1)),
        c.declStmt(i16, "idx", c.cast(i16, c.var("lane"))),
        c.declStmt(i32, "bit",
                   c.binary(msl::BinOp::And, c.var("lane"), c.lit(1))),
        c.declStmt(i32, "inv",
                   c.binary(msl::BinOp::Sub, c.var("k1"), c.var("bit"))),
        c.declStmt(i16, "s_inv", c.cast(i16, c.var("inv"))),
        c.declStmt(i16, "s_bit", c.cast(i16, c.var("bit"))),
        c.declStmt(i16, "ml16",
                   c.binary(msl::BinOp::Mul, c.var("idx"), c.var("s_inv"))),
        c.declStmt(i32, "ml", c.cast(i32, c.var("ml16"))),
        c.declStmt(i32, "pl",
                   c.call("simd_shuffle_xor", {c.var("ml"), c.lit(1, u32)})),
        c.declStmt(i32, "left",
                   c.binary(msl::BinOp::Add, c.var("ml"), c.var("pl"))),
        c.declStmt(i16, "mr16",
                   c.binary(msl::BinOp::Mul, c.var("idx"), c.var("s_bit"))),
        c.declStmt(i32, "mr", c.cast(i32, c.var("mr16"))),
        c.declStmt(i32, "pr",
                   c.call("simd_shuffle_xor", {c.var("mr"), c.lit(1, u32)})),
        c.declStmt(i32, "right",
                   c.binary(msl::BinOp::Add, c.var("mr"), c.var("pr"))),
        c.assign(c.var("out_l"), c.var("left")),
        c.assign(c.var("out_r"), c.var("right")),
    };
    runPipeline(c, body, {{"lane", i32}});
    const std::string t = render(body);
    CHECK(countOf(t, "simd_shuffle_xor") == 1);
    CHECK(countOf(t, "ml16") == 0);
    CHECK(countOf(t, "mr16") == 0);
  }

  CASE("wrong lane bit (non-complementary across xorOffset) is rejected");
  {
    msl::Context c;
    msl::Block body{
        c.declStmt(i32, "x", c.subscript(c.var("in"), c.var("lane"))),
        c.declStmt(i32, "bit1",
                   c.binary(msl::BinOp::And,
                            c.binary(msl::BinOp::Shr, c.var("lane"), c.lit(1)),
                            c.lit(1))),
        c.declStmt(i32, "m",
                   c.binary(msl::BinOp::Mul, c.var("x"), c.var("bit1"))),
        // xorOffset=1 flips bit 0, NOT bit 1 -> bit1(L^1) == bit1(L) !=
        // 1-bit1(L)!
        c.declStmt(i32, "p",
                   c.call("simd_shuffle_xor", {c.var("m"), c.lit(1, u32)})),
        c.declStmt(i32, "s", c.binary(msl::BinOp::Add, c.var("m"), c.var("p"))),
        c.assign(c.var("out"), c.var("s")),
    };
    CHECK(!msl::collapseMaskedShuffleSums(c, body, "lane"));
    CHECK(countOf(render(body), "simd_shuffle_xor(m, 1u)") == 1);
  }

  CASE("non-0/1 mask (values 0 and 2) is rejected");
  {
    msl::Context c;
    msl::Block body{
        c.declStmt(i32, "x", c.subscript(c.var("in"), c.var("lane"))),
        c.declStmt(i32, "mval",
                   c.binary(msl::BinOp::Mul,
                            c.binary(msl::BinOp::And, c.var("lane"), c.lit(1)),
                            c.lit(2))),
        c.declStmt(i32, "m",
                   c.binary(msl::BinOp::Mul, c.var("x"), c.var("mval"))),
        c.declStmt(i32, "p",
                   c.call("simd_shuffle_xor", {c.var("m"), c.lit(1, u32)})),
        c.declStmt(i32, "s", c.binary(msl::BinOp::Add, c.var("m"), c.var("p"))),
        c.assign(c.var("out"), c.var("s")),
    };
    CHECK(!msl::collapseMaskedShuffleSums(c, body, "lane"));
  }

  CASE("runtime-dependent mask is rejected");
  {
    msl::Context c;
    msl::Block body{
        c.declStmt(i32, "x", c.subscript(c.var("in"), c.var("lane"))),
        c.declStmt(i32, "m",
                   c.binary(msl::BinOp::Mul, c.var("x"), c.var("dyn_mask"))),
        c.declStmt(i32, "p",
                   c.call("simd_shuffle_xor", {c.var("m"), c.lit(1, u32)})),
        c.declStmt(i32, "s", c.binary(msl::BinOp::Add, c.var("m"), c.var("p"))),
        c.assign(c.var("out"), c.var("s")),
    };
    CHECK(!msl::collapseMaskedShuffleSums(c, body, "lane"));
  }

  CASE("float sum is never rewritten (NaN*0 is NaN, not 0)");
  {
    msl::Context c;
    msl::Block body{
        c.declStmt(f32, "x", c.subscript(c.var("in"), c.var("lane"))),
        c.declStmt(
            f32, "bit",
            c.cast(f32, c.binary(msl::BinOp::And, c.var("lane"), c.lit(1)))),
        c.declStmt(f32, "m",
                   c.binary(msl::BinOp::Mul, c.var("x"), c.var("bit"))),
        c.declStmt(f32, "p",
                   c.call("simd_shuffle_xor", {c.var("m"), c.lit(1, u32)})),
        c.declStmt(f32, "s", c.binary(msl::BinOp::Add, c.var("m"), c.var("p"))),
        c.assign(c.var("out"), c.var("s")),
    };
    CHECK(!msl::collapseMaskedShuffleSums(c, body, "lane"));
  }

  CASE("untrusted/shadowed lane declaration is rejected");
  {
    msl::Context c;
    msl::Block body{
        c.declStmt(i32, "lane", c.subscript(c.var("buf"), c.lit(0))),
        c.declStmt(i32, "x", c.subscript(c.var("in"), c.var("lane"))),
        c.declStmt(i32, "bit",
                   c.binary(msl::BinOp::And, c.var("lane"), c.lit(1))),
        c.declStmt(i32, "m",
                   c.binary(msl::BinOp::Mul, c.var("x"), c.var("bit"))),
        c.declStmt(i32, "p",
                   c.call("simd_shuffle_xor", {c.var("m"), c.lit(1, u32)})),
        c.declStmt(i32, "s", c.binary(msl::BinOp::Add, c.var("m"), c.var("p"))),
        c.assign(c.var("out"), c.var("s")),
    };
    CHECK(!msl::collapseMaskedShuffleSums(c, body, "lane"));
  }

  CASE("lane = slane rebase after a loop still allows shuffle collapse");
  {
    msl::Context c;
    msl::Block loopBody{
        c.declStmt(i32, "x", c.subscript(c.var("in"), c.var("lane"))),
        c.declStmt(i32, "ml",
                   c.binary(msl::BinOp::Mul, c.var("x"), c.var("inv"))),
        c.declStmt(i32, "pl",
                   c.call("simd_shuffle_xor", {c.var("ml"), c.lit(1, u32)})),
        c.declStmt(i32, "left",
                   c.binary(msl::BinOp::Add, c.var("ml"), c.var("pl"))),
        c.declStmt(i32, "mr",
                   c.binary(msl::BinOp::Mul, c.var("x"), c.var("bit"))),
        c.declStmt(i32, "pr",
                   c.call("simd_shuffle_xor", {c.var("mr"), c.lit(1, u32)})),
        c.declStmt(i32, "right",
                   c.binary(msl::BinOp::Add, c.var("mr"), c.var("pr"))),
        c.assign(c.var("out_l"), c.var("left")),
        c.assign(c.var("out_r"), c.var("right")),
    };
    msl::Block body{
        c.declStmt(i32, "k1", c.lit(1)),
        c.declStmt(i32, "bit",
                   c.binary(msl::BinOp::And, c.var("lane"), c.lit(1))),
        c.declStmt(i32, "inv",
                   c.binary(msl::BinOp::Sub, c.var("k1"), c.var("bit"))),
        c.forStmt(c.declStmt(i32, "i", c.lit(0)),
                  c.binary(msl::BinOp::Lt, c.var("i"), c.lit(8)),
                  c.assign(c.var("i"),
                           c.binary(msl::BinOp::Add, c.var("i"), c.lit(1))),
                  std::move(loopBody)),
        c.assign(c.var("lane"), c.var("slane")),
    };
    runPipeline(c, body, {{"lane", i32}, {"slane", i32}});
    const std::string t = render(body);
    CHECK(countOf(t, "simd_shuffle_xor") == 1);
    CHECK(countOf(t, "ml") == 0);
    CHECK(countOf(t, "mr") == 0);
  }

  return ::agpu_test::report("ShuffleSelect");
}
