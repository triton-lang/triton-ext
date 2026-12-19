// The elementwise region folded into a dot.
#include "agpu/emit/EmitEpilogue.h"
#include "agpu/msl/Printer.h"
#include "harness.h"
#include "render.h"

#include <sstream>

using namespace agpu;
using agpu_test::render;

int main() {
  // ── the two lists agree ────────────────────────────────────────────────

  CASE("every recognised operation has a renderable expression");
  {
    // Over the whole table: a row added without a rendering fails here rather
    // than by passing a nullptr into declStmt.
    msl::Context c;
    for (const EpilogueBinary &e : kEpilogueBinary) {
      CHECK(isEpilogueOp(e.op));
      msl::Expr *r =
          epilogueExpr(c, EpilogueStep{e.op, c.var("b")}, c.var("acc"));
      CHECK(r != nullptr);
      CHECK(!render(r).empty());
    }
    for (const EpilogueUnary &e : kEpilogueUnary) {
      CHECK(isEpilogueOp(e.op));
      msl::Expr *r = epilogueExpr(c, EpilogueStep{e.op}, c.var("acc"));
      CHECK(r != nullptr);
      CHECK(!render(r).empty());
    }
  }

  CASE("an operation outside the table renders nothing");
  {
    msl::Context c;
    CHECK(!isEpilogueOp("tt.dot"));
    CHECK(epilogueExpr(c, EpilogueStep{"tt.dot", c.var("b")}, c.var("acc")) ==
          nullptr);
  }

  // ── the binaries ───────────────────────────────────────────────────────

  CASE("each binary renders its own operator");
  {
    msl::Context c;
    CHECK_EQ(render(epilogueExpr(c, {"arith.addf", c.var("b")}, c.var("a"))),
             std::string("a + b"));
    CHECK_EQ(render(epilogueExpr(c, {"arith.subf", c.var("b")}, c.var("a"))),
             std::string("a - b"));
    CHECK_EQ(render(epilogueExpr(c, {"arith.mulf", c.var("b")}, c.var("a"))),
             std::string("a * b"));
    CHECK_EQ(render(epilogueExpr(c, {"arith.divf", c.var("b")}, c.var("a"))),
             std::string("__agpu_div(a, b)"));
    CHECK_EQ(render(epilogueExpr(c, {"arith.divf", c.var("b")}, c.var("a"),
                                 f32(), MathPolicy::Fast)),
             std::string("a / b"));
    CHECK_EQ(
        render(epilogueExpr(c, {"tt.precise_divf", c.var("b")}, c.var("a"))),
        std::string("__agpu_div(a, b)"));
    CHECK_EQ(render(epilogueExpr(c, {"tt.precise_divf", c.var("b")}, c.var("a"),
                                 f32(), MathPolicy::Fast)),
             std::string("__agpu_div(a, b)"));
  }

  CASE("a binary with no right operand asserts as a caller error");
  {
    msl::Context c;
    CHECK(isEpilogueBinary("arith.addf"));
    CHECK(epilogueExpr(c, EpilogueStep{"arith.addf"}, c.var("a")) == nullptr);
  }

  // ── the unaries ────────────────────────────────────────────────────────

  CASE("a unary renders its math function");
  {
    msl::Context c;
    // `abs` is also overloaded for integers, which makes a float argument
    // ambiguous, so the emitter spells it `fabs`.
    CHECK_EQ(render(epilogueExpr(c, {"math.absf"}, c.var("a"))),
             std::string("metal::fabs(a)"));
    CHECK_EQ(render(epilogueExpr(c, {"math.exp"}, c.var("a"))),
             std::string("metal::exp(a)"));
  }

  CASE("fusable is decided by policy");
  {
    // Folding a transcendental into a K loop evaluates it once per step rather
    // than once per output. That is what fusableOnly filters for.
    CHECK(isEpilogueUnary("math.absf", /*fusableOnly=*/true));
    CHECK(!isEpilogueUnary("math.exp", /*fusableOnly=*/true));
    CHECK(isEpilogueUnary("math.exp", /*fusableOnly=*/false));
    msl::Context c;
    CHECK(epilogueExpr(c, {"math.exp"}, c.var("a")) != nullptr);
  }

  CASE("typed EpilogueOp renders identically without string lookup");
  {
    msl::Context c;
    const EpilogueOp add = epilogueOpOf("arith.addf");
    CHECK(add.valid() && add.isBinary() && !add.propagatesNan());
    CHECK_EQ(render(epilogueExpr(c, add, c.var("b"), c.var("a"))),
             std::string("a + b"));
    const EpilogueOp mx = epilogueOpOf("arith.maximumf");
    CHECK(mx.valid() && mx.propagatesNan());
    const EpilogueOp ex = epilogueOpOf("math.exp");
    CHECK(ex.valid() && ex.isUnary());
    CHECK_EQ(render(epilogueExpr(c, ex, nullptr, c.var("a"))),
             std::string("metal::exp(a)"));
    CHECK(!epilogueOpOf("tt.dot").valid());
  }

  return ::agpu_test::report("EmitEpilogue");
}
