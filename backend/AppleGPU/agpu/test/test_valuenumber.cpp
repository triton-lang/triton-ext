// One declaration per value: repeats dropped, readers renamed.
#include "agpu/msl/Context.h"
#include "agpu/msl/ValueNumber.h"
#include "harness.h"
#include "render.h"

using namespace agpu;
using agpu_test::render;

namespace {

bool has(const std::string &text, const char *s) {
  return text.find(s) != std::string::npos;
}

msl::Expr *plus(msl::Context &c, msl::Expr *a, msl::Expr *b) {
  return c.binary(msl::BinOp::Add, a, b);
}

} // namespace

int main() {
  const msl::Type i32 = msl::Context::i32();
  const msl::Type f32 = msl::Context::f32();

  CASE("a repeated value is dropped and its reader renamed");
  {
    msl::Context c;
    msl::Block body{
        c.declStmt(i32, "a", plus(c, c.var("x"), c.var("y"))),
        c.declStmt(i32, "b", plus(c, c.var("x"), c.var("y"))),
        c.assign(c.var("o"), c.var("b")),
    };
    msl::reuseEqualValues(body);
    const std::string t = render(body);
    CHECK(!has(t, "int b"));
    CHECK(has(t, "o = a"));
  }

  CASE("twin chains through accumulators meet");
  {
    msl::Context c;
    msl::Block body;
    for (const char *r : {"0", "1"}) {
      const std::string acc = std::string("r") + r, t = std::string("t") + r,
                        u = std::string("u") + r;
      body.push_back(c.declStmt(i32, acc, c.var("p")));
      body.push_back(c.declStmt(i32, t, plus(c, c.var(acc), c.var("q"))));
      body.push_back(c.assign(c.var(acc), c.var(t)));
      body.push_back(
          c.declStmt(i32, u, c.binary(msl::BinOp::Mul, c.var(acc), c.lit(2))));
      body.push_back(c.assign(c.var(std::string("o") + r), c.var(u)));
    }
    msl::reuseEqualValues(body);
    const std::string t = render(body);
    CHECK(has(t, "int u0 = t0 * 2"));
    CHECK(!has(t, "int u1"));
    CHECK(has(t, "o1 = u0"));
  }

  CASE("a value one arm assigns does not stand in the other arm");
  {
    msl::Context c;
    msl::Block thenArm{c.assign(c.var("x"), c.var("a"))};
    msl::Block elseArm{
        c.declStmt(i32, "u", plus(c, c.var("x"), c.lit(1))),
        c.assign(c.var("o"), c.var("u")),
    };
    msl::Block body{
        c.declStmt(i32, "a", c.var("y")),
        c.declStmt(i32, "x", c.var("z")),
        c.declStmt(i32, "h", plus(c, c.var("a"), c.lit(1))),
        c.ifElse(c.var("p"), std::move(thenArm), std::move(elseArm)),
        c.assign(c.var("w"), c.var("h")),
    };
    msl::reuseEqualValues(body);
    const std::string t = render(body);
    CHECK(has(t, "int u = x + 1"));
    CHECK(has(t, "o = u"));
  }

  CASE("a loop's own writes have no value inside it");
  {
    msl::Context c;
    msl::Block loop{
        c.declStmt(i32, "u", plus(c, c.var("x"), c.lit(1))),
        c.assign(c.var("x"), c.var("u")),
    };
    msl::Block body{
        c.declStmt(i32, "a", c.var("y")),
        c.declStmt(i32, "x", c.var("a")),
        c.declStmt(i32, "h", plus(c, c.var("a"), c.lit(1))),
        c.whileStmt(c.var("p"), std::move(loop)),
        c.assign(c.var("w"), c.var("h")),
    };
    msl::reuseEqualValues(body);
    CHECK(has(render(body), "int u = x + 1"));
  }

  CASE("a read of memory is not reused across a store");
  {
    msl::Context c;
    msl::Block body{
        c.declStmt(f32, "l1", c.subscript(c.var("buf"), c.var("i"))),
        c.assign(c.subscript(c.var("buf"), c.var("i")), c.litF(3)),
        c.declStmt(f32, "l2", c.subscript(c.var("buf"), c.var("i"))),
        c.assign(c.var("o"), plus(c, c.var("l1"), c.var("l2"))),
    };
    msl::reuseEqualValues(body);
    CHECK(has(render(body), "float l2"));
  }

  CASE("a threadgroup scalar is read anew");
  {
    msl::Context c;
    msl::Block body{
        c.declStmt(i32.inAddrSpace(msl::AddrSpace::Threadgroup), "s"),
        c.declStmt(i32, "b1", c.var("s")),
        c.hardBarrier(),
        c.declStmt(i32, "b2", c.var("s")),
        c.assign(c.var("o"), plus(c, c.var("b1"), c.var("b2"))),
    };
    msl::reuseEqualValues(body);
    CHECK(has(render(body), "int b2 = s"));
  }

  CASE("a lane call is reused only in its own block");
  {
    msl::Context c;
    const auto shuffle = [&] {
      return c.call("simd_shuffle_xor", {c.var("v"), c.lit(1)});
    };
    msl::Block arm{
        c.declStmt(i32, "b", shuffle()),
        c.assign(c.var("o"), c.var("b")),
    };
    msl::Block body{
        c.declStmt(i32, "v", c.var("x")),     c.declStmt(i32, "a", shuffle()),
        c.declStmt(i32, "d", shuffle()),      c.assign(c.var("w"), c.var("d")),
        c.ifStmt(c.var("p"), std::move(arm)),
    };
    msl::reuseEqualValues(body);
    const std::string t = render(body);
    CHECK(!has(t, "int d"));
    CHECK(has(t, "w = a"));
    CHECK(has(t, "int b = simd_shuffle_xor"));
  }

  CASE("an assignment's target keeps its own name");
  {
    msl::Context c;
    msl::Block body{
        c.declStmt(i32, "h", c.var("a")),
        c.declStmt(i32, "v", c.var("h")),
        c.assign(c.var("v"), plus(c, c.var("v"), c.lit(1))),
        c.assign(c.var("o"), c.var("v")),
    };
    msl::reuseEqualValues(body);
    const std::string t = render(body);
    CHECK(has(t, "v = h + 1"));
    CHECK(!has(t, "h = h + 1"));
  }

  CASE("bits reinterpreted back to their own type are the source");
  {
    msl::Context c;
    msl::Block body{
        c.declStmt(i32, "i", c.var("x")),
        c.declStmt(f32, "f", c.bitcast(f32, c.var("i"))),
        c.declStmt(i32, "j", c.bitcast(i32, c.var("f"))),
        c.assign(c.var("o"), c.var("j")),
    };
    msl::reuseEqualValues(body);
    const std::string t = render(body);
    CHECK(!has(t, "int j"));
    CHECK(has(t, "o = i"));
  }

  CASE("shadowing an outer holder does not alias a later equal value to it");
  {
    msl::Context c;
    msl::Block inner{
        c.declStmt(i32, "a", c.lit(2)),
        c.declStmt(i32, "b", c.lit(1)),
        c.assign(c.var("o"), c.var("b")),
    };
    msl::Block body{
        c.declStmt(i32, "a", c.lit(1)),
        c.scope(std::move(inner)),
    };
    msl::reuseEqualValues(body);
    const std::string t = render(body);
    CHECK(has(t, "int b = 1"));
    CHECK(has(t, "o = b"));
  }

  CASE("an indirect write through a pointer invalidates address-taken locals");
  {
    msl::Context c;
    const msl::Type i32Ptr = i32.pointerTo(msl::AddrSpace::Thread);
    msl::Block body{
        c.declStmt(i32, "x", c.lit(1)),
        c.declStmt(i32Ptr, "p", c.addrOf(c.var("x"))),
        c.declStmt(i32, "a", plus(c, c.var("x"), c.lit(1))),
        c.assign(c.deref(c.var("p")), c.lit(2)),
        c.declStmt(i32, "b", plus(c, c.var("x"), c.lit(1))),
        c.assign(c.var("o"), plus(c, c.var("a"), c.var("b"))),
    };
    msl::reuseEqualValues(body);
    CHECK(has(render(body), "int b = x + 1"));
  }

  CASE("user device functions and pointer-expression calls are never CSE'd");
  {
    msl::Context c;
    msl::Block body{
        c.declStmt(i32, "a", c.call("fn_side_effect", {c.lit(1)})),
        c.declStmt(i32, "b", c.call("fn_side_effect", {c.lit(1)})),
        c.assign(c.var("o"), plus(c, c.var("a"), c.var("b"))),
    };
    msl::reuseEqualValues(body);
    CHECK(has(render(body), "int b = fn_side_effect"));
  }

  CASE("a lane collective is not reused across a conditional exit");
  {
    msl::Context c;
    const auto sum = [&] { return c.call("simd_sum", {c.var("v")}); };
    msl::Block body{
        c.declStmt(i32, "v", c.var("x")),
        c.declStmt(i32, "a", sum()),
        c.ifStmt(c.var("p"), msl::Block{c.returnStmt()}),
        c.declStmt(i32, "b", sum()),
        c.assign(c.var("o"), plus(c, c.var("a"), c.var("b"))),
    };
    msl::reuseEqualValues(body);
    CHECK(has(render(body), "int b = simd_sum"));
  }

  CASE("integer constant folding collapses x*1 + y*0 and bool xor -1");
  {
    msl::Context c;
    const msl::Type bTy = msl::Context::boolTy();
    msl::Block body{
        c.declStmt(i32, "k0", c.lit(0)),
        c.declStmt(i32, "k1", c.lit(1)),
        c.declStmt(i32, "p1",
                   c.binary(msl::BinOp::Mul, c.var("x"), c.var("k1"))),
        c.declStmt(i32, "p0",
                   c.binary(msl::BinOp::Mul, c.var("y"), c.var("k0"))),
        c.declStmt(i32, "s", plus(c, c.var("p0"), c.var("p1"))),
        c.declStmt(bTy, "ktrue", c.lit(-1)),
        c.declStmt(bTy, "neg",
                   c.binary(msl::BinOp::Xor, c.var("flag"), c.var("ktrue"))),
        c.assign(c.var("o"), c.var("s")),
        c.assign(c.var("ob"), c.var("neg")),
    };
    msl::reuseEqualValues(c, body, {{"x", i32}, {"y", i32}, {"flag", bTy}});
    const std::string t = render(body);
    CHECK(!has(t, "int p1"));
    CHECK(!has(t, "int p0"));
    CHECK(!has(t, "int s"));
    CHECK(has(t, "o = x"));
    CHECK(has(t, "bool neg = !flag"));
  }

  CASE("float mul by 0.0f is never folded");
  {
    msl::Context c;
    msl::Block body{
        c.declStmt(f32, "z", c.litF(0.0)),
        c.declStmt(f32, "m", c.binary(msl::BinOp::Mul, c.var("x"), c.var("z"))),
        c.assign(c.var("o"), c.var("m")),
    };
    msl::reuseEqualValues(c, body, {{"x", f32}});
    CHECK(has(render(body), "float m = x * z"));
  }

  CASE("repeated isnan and float compare keys are reused once per pair");
  {
    msl::Context c;
    const msl::Type bTy = msl::Context::boolTy();
    const auto makeCmp = [&](msl::BinOp op) {
      msl::Expr *nanOr =
          c.binary(msl::BinOp::LOr, c.call("metal::isnan", {c.var("a")}),
                   c.call("metal::isnan", {c.var("b")}));
      msl::Expr *rel = c.binary(op, c.call("__agpu_f32_key", {c.var("a")}),
                                c.call("__agpu_f32_key", {c.var("b")}));
      return c.binary(msl::BinOp::LAnd, c.unary(msl::UnOp::LNot, nanOr), rel);
    };
    msl::Block body{
        c.declStmt(bTy, "na", c.call("metal::isnan", {c.var("a")})),
        c.declStmt(bTy, "nb", c.call("metal::isnan", {c.var("b")})),
        c.declStmt(bTy, "eq", makeCmp(msl::BinOp::Eq)),
        c.declStmt(bTy, "lt", makeCmp(msl::BinOp::Lt)),
        c.assign(c.var("o1"), c.var("eq")),
        c.assign(c.var("o2"), c.var("lt")),
    };
    msl::reuseEqualValues(c, body, {{"a", f32}, {"b", f32}});
    const std::string t = render(body);
    auto count = [&](const std::string &needle) {
      std::size_t n = 0, pos = 0;
      while ((pos = t.find(needle, pos)) != std::string::npos) {
        ++n;
        pos += needle.size();
      }
      return n;
    };
    CHECK(count("metal::isnan(a)") == 1);
    CHECK(count("metal::isnan(b)") == 1);
    CHECK(count("__agpu_f32_key(a)") == 1);
    CHECK(count("__agpu_f32_key(b)") == 1);
    CHECK(has(t, "!(na || nb)"));
  }

  CASE("single-use fcmp is not split into extra decls");
  {
    msl::Context c;
    const msl::Type bTy = msl::Context::boolTy();
    msl::Expr *nanOr =
        c.binary(msl::BinOp::LOr, c.call("metal::isnan", {c.var("a")}),
                 c.call("metal::isnan", {c.var("b")}));
    msl::Expr *rel =
        c.binary(msl::BinOp::Lt, c.call("__agpu_f32_key", {c.var("a")}),
                 c.call("__agpu_f32_key", {c.var("b")}));
    msl::Block body{
        c.declStmt(
            bTy, "lt",
            c.binary(msl::BinOp::LAnd, c.unary(msl::UnOp::LNot, nanOr), rel)),
        c.assign(c.var("o"), c.var("lt")),
    };
    msl::reuseEqualValues(c, body, {{"a", f32}, {"b", f32}});
    const std::string t = render(body);
    CHECK(!has(t, "_vn"));
  }

  return ::agpu_test::report("ValueNumber");
}
