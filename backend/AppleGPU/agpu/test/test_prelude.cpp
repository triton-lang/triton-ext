// The helper definitions a kernel needs before it can link.
#include "agpu/emit/EmitConvert.h"
#include "agpu/emit/PrintModule.h"
#include "harness.h"

#include <sstream>

using namespace agpu;

namespace {

std::string prelude(const HelperSet &h) {
  std::ostringstream os;
  printPrelude(os, h);
  return os.str();
}

AtomicFacts atomicOf(RmwOp op, ElemClass elem, unsigned bits) {
  AtomicFacts f;
  f.op = op;
  f.elem = elem;
  f.bits = bits;
  return f;
}

} // namespace

int main() {
  CASE("every module opens with the includes, helpers or not");
  {
    HelperSet h;
    CHECK(!h.any());
    const std::string out = prelude(h);
    CHECK_HAS(out, "#include <metal_stdlib>");
    CHECK_HAS(out, "#include <metal_simdgroup_matrix>");
    CHECK_HAS(out, "using namespace metal;");
  }

  CASE("a kernel needing no helpers gets the header and nothing else");
  {
    HelperSet h;
    std::ostringstream os;
    printModuleHeader(os);
    CHECK_EQ(prelude(h), os.str());
  }

  CASE("a second kernel in one file does not repeat the header");
  {
    HelperSet h;
    std::ostringstream os;
    printPrelude(os, h, /*header=*/false);
    CHECK_EQ(os.str(), std::string(""));
  }

  CASE("a native atomic asks for no helper");
  {
    HelperSet h;
    h.require(planAtomic(atomicOf(RmwOp::Add, ElemClass::Int, 32),
                         MemOrder::Relaxed));
    CHECK(!h.any());
  }

  CASE("a float CAS atomic asks for its helper");
  {
    HelperSet h;
    h.require(planAtomic(atomicOf(RmwOp::Max, ElemClass::Float, 32),
                         MemOrder::Relaxed));
    CHECK(h.has(Helper::AtomicRmwF32));
    CHECK(!h.has(Helper::AtomicRmwPacked16));
    CHECK_HAS(prelude(h), "__agpu_atomic_rmw_f32");
  }

  CASE("a 16-bit float atomic asks for the packed helper");
  {
    HelperSet h;
    h.require(planAtomic(atomicOf(RmwOp::Add, ElemClass::Float, 16),
                         MemOrder::Relaxed));
    CHECK(h.has(Helper::AtomicRmwPacked16));
    CHECK(!h.has(Helper::AtomicRmwF32));
    CHECK_HAS(prelude(h), "__agpu_atomic_rmw_packed16");
  }

  CASE("the RMW selectors in the helper body come from the enum");
  {
    HelperSet h;
    h.add(Helper::AtomicRmwF32);
    h.add(Helper::AtomicRmwPacked16);
    const std::string out = prelude(h);

    CHECK(out.find("op == " + std::to_string(emuRmwCode(EmuRmw::Add)) +
                   " ? old + v") != std::string::npos);
    CHECK(out.find("op == " + std::to_string(emuRmwCode(EmuRmw::Max)) +
                   " ? metal::max(old, v)") != std::string::npos);
    CHECK(out.find("op == " + std::to_string(emuRmwCode(EmuRmw::Min)) +
                   " ? metal::min(old, v)") != std::string::npos);

    CHECK(out.find("op == " + std::to_string(emuRmwCode(EmuRmw::Max)) +
                   " ? metal::max(cur, v)") != std::string::npos);
  }

  CASE("the packed atomic narrows through a dedicated helper");
  {
    HelperSet h;
    h.require(planAtomic(atomicOf(RmwOp::Add, ElemClass::Float, 16),
                         MemOrder::Relaxed));
    const std::string out = prelude(h);
    CHECK_HAS(out, "__agpu_narrow16<T>(next)");
    CHECK(out.find("as_type<ushort>(T(next))") == std::string::npos);

    CHECK(h.has(Helper::RtneIntHalf));
    CHECK(h.has(Helper::RtneIntBfloat));
    CHECK_HAS(out, "inline ushort __agpu_rtne_int_half");
    CHECK_HAS(out, "inline ushort __agpu_rtne_int_bfloat");
    CHECK(out.find("__agpu_rtne_int_half") <
          out.find("__agpu_atomic_rmw_packed16"));
  }

  CASE("an unsupported atomic asks for nothing");
  {
    HelperSet h;
    h.require(planAtomic(atomicOf(RmwOp::Add, ElemClass::Int, 64),
                         MemOrder::Relaxed));
    CHECK(!h.any());
  }

  CASE("erf uses its own tighter fit");
  {
    HelperSet h;
    h.add(Helper::Erf);
    const std::string out = prelude(h);
    CHECK_HAS(out, "0.3275911f");
    CHECK_LACKS(out, "1.26551223f");
    CHECK_HAS(out, "metal::sign(x)");
  }

  CASE("erf is a helper because Metal has none");
  {
    HelperSet h;
    h.require(MathFn::Erf);
    CHECK(h.has(Helper::Erf));
    CHECK_HAS(prelude(h), "__agpu_erf");

    HelperSet other;
    other.require(MathFn::Exp);
    CHECK(!other.any());
  }

  CASE("fp8 packs round to nearest-even");
  {
    HelperSet h;
    h.add(Helper::Fp8PackE4M3);
    const std::string out = prelude(h);
    CHECK_HAS(out, "rem > 0x80000u || rem == 0x80000u && m & 1u");
  }

  CASE("fp8 encodes subnormals");
  {
    HelperSet h;
    h.add(Helper::Fp8PackE4M3);
    h.add(Helper::Fp8UnpackE4M3);
    const std::string out = prelude(h);
    CHECK_HAS(out, "if (ex < -6)");
    CHECK(out.find("while ((m & 0x8u) == 0u)") != std::string::npos);
  }

  CASE("e4m3 and e5m2 saturate overflow and infinity to their largest finite");
  {
    HelperSet h;
    h.add(Helper::Fp8PackE4M3);
    h.add(Helper::Fp8PackE5M2);
    const std::string out = prelude(h);
    CHECK_HAS(out, "ex >= 16 || ex == 15 && mant > 0x600000u");
    CHECK_HAS(out, "sgn | 0x7eu");
    CHECK_HAS(out, "ex >= 31 || ex == 30 && mant > 0x600000u");
    CHECK_HAS(out, "sgn | 0x7bu");
    CHECK_HAS(out, "mant ? 0x7fu : 0x7eu");
    CHECK_HAS(out, "mant ? 0x7eu : 0x7bu");
  }

  CASE("round-toward-zero saturates to the largest finite half");
  {
    HelperSet h;
    h.add(Helper::RtzHalf);
    const std::string out = prelude(h);
    CHECK_HAS(out, "sgn | 0x7bffu");
    CHECK_HAS(out, "(mant ? 0x200u : 0u)");
  }

  CASE("round-to-nearest-even saturates to infinity, unlike toward-zero");
  {
    HelperSet rtne, rtz;
    rtne.add(Helper::RtneIntHalf);
    rtz.add(Helper::RtzHalf);
    CHECK_HAS(prelude(rtne), "sgn | 0x7c00u");
    CHECK_HAS(prelude(rtz), "sgn | 0x7bffu");
  }

  CASE("bfloat's nearest-even rounds before truncating");
  {
    HelperSet ne, z;
    ne.add(Helper::RtneIntBfloat);
    z.add(Helper::RtzBfloat);
    const std::string neSrc = prelude(ne);
    CHECK_HAS(neSrc, "u + 0x7fffu + lsb");
    // The NaN arm quiets the payload, through a select.
    CHECK_HAS(neSrc, "0x40u : 0u");
    CHECK(neSrc.find("if (") == std::string::npos);
    CHECK_LACKS(prelude(z), "0x7fffu");
  }

  CASE("asking twice emits one definition");
  {
    HelperSet h;
    for (int i = 0; i < 3; ++i)
      h.require(planAtomic(atomicOf(RmwOp::Max, ElemClass::Float, 32),
                           MemOrder::Relaxed));
    const std::string out = prelude(h);
    std::size_t n = 0;
    for (std::size_t i = out.find("inline float __agpu_atomic_rmw_f32");
         i != std::string::npos;
         i = out.find("inline float __agpu_atomic_rmw_f32", i + 1))
      ++n;
    CHECK_EQ(n, 1u);
  }

  CASE("several helpers emit in a fixed order");
  {
    HelperSet h;
    h.add(Helper::AtomicRmwF32);
    h.add(Helper::AtomicRmwPacked16);
    h.add(Helper::Erf);
    CHECK_EQ(prelude(h), prelude(h));
    const std::string out = prelude(h);
    CHECK(out.find("__agpu_atomic_rmw_f32") < out.find("__agpu_erf"));
    CHECK(out.find("__agpu_erf") < out.find("__agpu_atomic_rmw_packed16"));

    HelperSet reversed;
    reversed.add(Helper::Erf);
    reversed.add(Helper::AtomicRmwPacked16);
    reversed.add(Helper::AtomicRmwF32);
    CHECK_EQ(prelude(reversed), out);
  }

  CASE("every helper that can be named has a body that defines it");
  {
    for (unsigned i = 0; i < unsigned(Helper::Count); ++i) {
      const Helper which = Helper(i);
      const char *name = helperName(which);
      const std::string src = helperSource(which);
      CHECK(name != nullptr && *name != '\0');
      CHECK(!src.empty());
      CHECK_HAS(src, name);

      HelperSet only;
      only.add(which);
      CHECK_HAS(prelude(only), name);
    }
  }

  CASE("every conversion needing a helper names one the prelude defines");
  {
    const ElemType narrow[] = {f16(), bf16(), e4m3(), e5m2()};
    const Rounding modes[] = {Rounding::Default, Rounding::RTNE, Rounding::RTZ};
    for (ElemType to : narrow)
      for (Rounding r : modes) {
        for (ConvertPlan p :
             {planConvert(f32(), to, r), planConvert(to, f32(), r)}) {
          if (!p.usable() || !p.needsHelper())
            continue;
          HelperSet h;
          h.require(p);
          CHECK(h.any());
          const std::string name = convertHelperName(p);
          CHECK(!name.empty());
          CHECK_HAS(prelude(h), name);
        }
      }
  }

  CASE("erf's table entry names the prelude helper");
  {
    CHECK_EQ(std::string(mathNameOf(MathFn::Erf)),
             std::string(msl::builtin::helper::Erf));
    CHECK(checkMath(MathFn::Erf, f32()).ok());
    CHECK(checkMath(MathFn::Erf, i32()).isDecline());
  }

  CASE("cbrt lowers to the prelude, because Metal has none in either space");
  {
    CHECK_EQ(std::string(mathNameOf(MathFn::Cbrt)),
             std::string(msl::builtin::helper::Cbrt));
    CHECK(checkMath(MathFn::Cbrt, f32()).ok());
    CHECK(checkMath(MathFn::Cbrt, i32()).isDecline());
  }

  CASE("every helper-backed math function has its body emitted");
  {
    for (const MathSpelling &s : kMathSpellings) {
      const bool spelledAsHelper = std::string(s.name).rfind("__agpu_", 0) == 0;
      Helper h;
      CHECK_EQ(spelledAsHelper, mathHelper(s.fn, h));
      if (!spelledAsHelper)
        continue;
      CHECK_EQ(std::string(s.name), std::string(helperName(h)));
      const std::string body = helperSource(h);
      CHECK_HAS(body, helperName(h));
    }
  }

  CASE("requiring a helper-backed function pulls its body in");
  {
    HelperSet hs;
    CHECK(!hs.has(Helper::Cbrt));
    hs.require(MathFn::Cbrt);
    CHECK(hs.has(Helper::Cbrt));
    HelperSet plain;
    plain.require(MathFn::Sqrt);
    CHECK(!plain.has(Helper::Cbrt));
    CHECK(!plain.has(Helper::Erf));
  }

  CASE("an f64 argument is narrowed from its two words, never loaded as one");
  {
    const std::string body = helperSource(Helper::NarrowF64);
    CHECK_HAS(body, "uint hi");
    CHECK_HAS(body, "uint lo");
    CHECK_LACKS(body, "double");
    // 1023 - 127 is the whole of the conversion: re-bias, then round.
    CHECK_HAS(body, "1023");
    CHECK_HAS(body, "127");
  }

  CASE("an f32 fma pulls in the soft path it falls back to");
  {
    HelperSet hs;
    hs.require(MathFn3::Fma, f32());
    CHECK(hs.has(Helper::Fma));
    CHECK(hs.has(Helper::SoftFma));

    HelperSet other;
    other.require(MathFn3::Clamp, f32());
    CHECK(!other.has(Helper::Fma));
    other.require(MathFn3::Fma, f16());
    CHECK(!other.has(Helper::Fma));
  }

  CASE("the soft path is defined before the fma that calls it");
  {
    CHECK((unsigned)Helper::SoftFma < (unsigned)Helper::Fma);
  }

  CASE("a subnormal operand or result leaves the hardware fma");
  {
    const std::string body = helperSource(Helper::Fma);
    CHECK_HAS(body, "metal::fma");
    CHECK_HAS(body, helperName(Helper::SoftFma));
    // Operands and result each get their own test: a flushed operand can
    // leave a result that looks perfectly normal.
    std::size_t tests = 0;
    for (std::size_t at = body.find("- 1u < 0x7fffffu");
         at != std::string::npos; at = body.find("- 1u < 0x7fffffu", at + 1))
      ++tests;
    CHECK_EQ(tests, 3u);
    CHECK_HAS(body, "r == 0.0f");
    CHECK_HAS(body, "__builtin_expect(bad, 0)");
  }

  CASE("a zero operand keeps the hardware fma, which is exact there");
  {
    const std::string body = helperSource(Helper::Fma);
    CHECK_LACKS(body, "0x7f800000u) == 0u");
    CHECK_HAS(body, "< 174u");
    CHECK_HAS(body, "mc >> 23 < 24u");
  }

  CASE("the soft path runs the hardware fma only where nothing is subnormal");
  {
    const std::string body = helperSource(Helper::SoftFma);
    CHECK_HAS(body, "metal::fma(fa, fb, g)");
    CHECK_HAS(body, "0x3f800000u");
    CHECK_LACKS(body, "ulong");
  }

  CASE("f32 division, exact or tolerant, pulls in the soft path it guards");
  {
    HelperSet hs;
    hs.require(EwOp::DivF, f32());
    CHECK(hs.has(Helper::DivF));
    CHECK(hs.has(Helper::SoftDivF));
    CHECK((unsigned)Helper::SoftDivF < (unsigned)Helper::DivF);

    HelperSet tolerant;
    tolerant.require(MathFn2::Divide, f32());
    CHECK(tolerant.has(Helper::DivF));

    HelperSet other;
    other.require(EwOp::DivF, f16());
    other.require(MathFn2::Fmod, f32());
    CHECK(!other.any());
  }

  CASE("a subnormal operand or quotient leaves the hardware divide");
  {
    const std::string body = helperSource(Helper::DivF);
    CHECK_HAS(body, "a / b");
    CHECK_HAS(body, helperName(Helper::SoftDivF));
    CHECK_HAS(body, "0x7fffffu");
    CHECK_HAS(body, "0x800000u");
    CHECK_HAS(body, "__builtin_expect(near, 0)");

    const std::string soft = helperSource(Helper::SoftDivF);
    CHECK_HAS(soft, "__attribute__((noinline))");
    CHECK_HAS(soft, "fa / fb");
    CHECK_HAS(soft, "metal::fma(-q, fb, fa)");
    CHECK_HAS(soft, "0x3f800000u");
    CHECK_LACKS(soft, "ulong");

    const std::string sfma = helperSource(Helper::SoftFma);
    CHECK_HAS(sfma, "__attribute__((noinline))");
  }

  CASE("an f32 or bf16 relation pulls in its key; half and NaN tests do not");
  {
    HelperSet hs;
    hs.require(FCmp::OGt, compareByFor(f32()));
    hs.require(FCmp::ULt, compareByFor(bf16()));
    CHECK(hs.has(Helper::F32Key));
    CHECK(hs.has(Helper::Bf16Key));

    HelperSet other;
    other.require(FCmp::OGt, compareByFor(f16()));
    other.require(FCmp::Uno, compareByFor(f32()));
    other.require(FCmp::True, compareByFor(bf16()));
    CHECK(!other.any());
  }

  CASE("a key is the magnitude, negated branchlessly under the sign bit");
  {
    const std::string f = helperSource(Helper::F32Key);
    CHECK_HAS(f, "as_type<uint>(x)");
    CHECK_HAS(f, "0x7fffffff");
    CHECK_HAS(f, "u >> 31u");
    CHECK_HAS(f, "(m ^ s) - s");

    const std::string b = helperSource(Helper::Bf16Key);
    CHECK_HAS(b, "as_type<ushort>(x)");
    CHECK_HAS(b, "0x7fff");
    CHECK_HAS(b, "u >> 15u");
    CHECK_HAS(b, "(m ^ s) - s");

    const std::string mn = helperSource(Helper::F32MaxNan);
    CHECK_HAS(mn, "__agpu_f32_max_nan");
    CHECK_HAS(mn, "metal::isnan(a) || metal::isnan(b)");
  }

  CASE("sqrt is the precise one, with a soft path for subnormals");
  {
    HelperSet hs;
    hs.require(MathFn::Sqrt);
    CHECK(hs.has(Helper::SqrtF));

    const std::string body = helperSource(Helper::SqrtF);
    // metal::sqrt(12.25) answers 3.5000002, one ulp above the exact root.
    CHECK_HAS(body, "metal::precise::sqrt(x)");
    CHECK_HAS(body, "metal::precise::sqrt((float)(m << 1u))");
    CHECK_HAS(body, "0x1a000000");
    CHECK_HAS(body, "0x7fc00000");
    CHECK_HAS(body, "__builtin_expect(");
  }

  CASE("a soft multiply exists for f32 and bf16 and rounds once");
  {
    CHECK(softMulHelperFor(f32()) == Helper::SoftMulF32);
    CHECK(softMulHelperFor(bf16()) == Helper::SoftMulBf16);
    CHECK(!softMulHelperFor(f16()));
    CHECK(!softMulHelperFor(i32()));

    const std::string f = helperSource(Helper::SoftMulF32);
    CHECK_HAS(f, "(ulong)sa * (ulong)sb");
    CHECK_HAS(f, "metal::clz(p)");
    CHECK_HAS(f, "(ulong)1u << (sh - 1)");
    CHECK_HAS(f, "0x7f800000u");
    CHECK_LACKS(f, " half ");

    const std::string b = helperSource(Helper::SoftMulBf16);
    CHECK_HAS(b, "as_type<ushort>(a)");
    CHECK_HAS(b, "0x7f80u");
  }

  CASE("a keyed min or max brings its key, ahead of it in the prelude");
  {
    HelperSet hs;
    hs.require(MathFn2::Max, f32());
    hs.require(MathFn2::Min, bf16());
    CHECK(hs.has(Helper::F32Max) && hs.has(Helper::F32Key));
    CHECK(hs.has(Helper::Bf16Min) && hs.has(Helper::Bf16Key));
    CHECK(!hs.has(Helper::F32Min));
    CHECK((unsigned)Helper::F32Key < (unsigned)Helper::F32Max);
    CHECK((unsigned)Helper::Bf16Key < (unsigned)Helper::Bf16Min);

    HelperSet half;
    half.require(MathFn2::Max, f16());
    CHECK(!half.any());

    const std::string mx = helperSource(Helper::F32Max);
    CHECK_HAS(mx, "metal::isnan(b) ? a : metal::isnan(a) ? b :");
    CHECK_HAS(mx, "__agpu_f32_key(a) >= __agpu_f32_key(b) ? a : b");
    CHECK_HAS(helperSource(Helper::Bf16Min),
              "__agpu_bf16_key(a) <= __agpu_bf16_key(b) ? a : b");
  }

  CASE("cbrt guards infinities so the Newton step does not yield NaN");
  {
    const std::string body = helperSource(Helper::Cbrt);
    CHECK_HAS(body, "metal::isinf(a)");
  }

  CASE("rtz bfloat quiets low-payload NaNs so they do not become inf");
  {
    const std::string body = helperSource(Helper::RtzBfloat);
    CHECK_HAS(body, "0x7fffffffu");
    CHECK_HAS(body, "0x7f800000u");
    CHECK_HAS(body, "0x40u");
  }

  CASE("every helper in Helpers.def renders non-empty balanced MSL, caches, "
       "and declares all callees in order");
  {
    HelperSet all;
    for (int i = 0; i < (int)Helper::Count; ++i) {
      const Helper h = static_cast<Helper>(i);
      all.add(h);
      const std::string &s1 = helperSource(h);
      const std::string &s2 = helperSource(h);
      CHECK(&s1 == &s2); // cached by identity
      CHECK(!s1.empty());
      CHECK_HAS(s1, helperName(h));
      int depth = 0;
      for (char ch : s1) {
        if (ch == '{')
          ++depth;
        else if (ch == '}')
          --depth;
      }
      CHECK_EQ(depth, 0);
      // Every other helper referenced in `s1` must be pulled in by
      // `HelperSet::add(h)` and must precede `h` in emission order.
      HelperSet single;
      single.add(h);
      for (int j = 0; j < (int)Helper::Count; ++j) {
        if (j == i)
          continue;
        const std::string callee =
            std::string(helperName(static_cast<Helper>(j))) + "(";
        if (s1.find(callee) != std::string::npos) {
          CHECK(single.has(static_cast<Helper>(j)));
          CHECK(j < i);
        }
      }
    }
    static constexpr std::uint64_t kSnapshots[] = {
        0x5f1e4c42c7a01c99ull, // 0 __agpu_atomic_rmw_f32
        0x9a427a0a609552acull, // 1 __agpu_erf
        0x7690571c4d362d57ull, // 2 __agpu_cbrt
        0x9c5afd715d37c9bcull, // 3 __agpu_rtne_int_half
        0xe6246a639a00e1c7ull, // 4 __agpu_rtne_int_bfloat
        0xf1b49f16ec11010dull, // 5 __agpu_rtne_half
        0xeb3cb6400002e3cbull, // 6 __agpu_rtne_bfloat
        0xbc91849e9cd886bcull, // 7 __agpu_rtz_half
        0x2e5f3a966cd426e3ull, // 8 __agpu_rtz_bfloat
        0x8f9cae44f156ede0ull, // 9 __agpu_atomic_rmw_packed16
        0x3f63bc7ddc57e1b9ull, // 10 __agpu_f32_to_e4m3
        0x2d6ad4bde1be22e4ull, // 11 __agpu_e4m3_to_f32
        0xbddc847b6dd50f4full, // 12 __agpu_f32_to_e5m2
        0x6b63556bf1ad5d5bull, // 13 __agpu_e5m2_to_f32
        0x7201d6028f2a6899ull, // 14 __agpu_f32_to_e4b8
        0x13e7da1913d39faeull, // 15 __agpu_e4b8_to_f32
        0xef29cd8e5eda5673ull, // 16 __agpu_f32_to_e5b16
        0x450e59489271dc92ull, // 17 __agpu_e5b16_to_f32
        0xde8271ceef554936ull, // 18 __agpu_e2m1_to_f32
        0x1ab95f42d01badc3ull, // 19 __agpu_print_append
        0x4d2be968ee0a16caull, // 20 __agpu_assert_record
        0x914209e10ac5d8b2ull, // 21 __agpu_f64_to_f32
        0xcea9c0ae84eb84eaull, // 22 __agpu_soft_fma
        0x093e5f02a347a161ull, // 23 __agpu_fma
        0xe0684f1ca568d11bull, // 24 __agpu_soft_div
        0xb5c0036da7fd22e7ull, // 25 __agpu_div
        0x67e6d0e752c2792aull, // 26 __agpu_sqrt
        0xf2d90484f33246ccull, // 27 __agpu_soft_mul
        0x6a6274b2377cd9d8ull, // 28 __agpu_bf16_soft_mul
        0x7027ca456911ef23ull, // 29 __agpu_f32_key
        0x453f6840a19e4068ull, // 30 __agpu_bf16_key
        0x7137cf02cd567900ull, // 31 __agpu_f32_unkey
        0x6914ba8362f8f483ull, // 32 __agpu_f32_min
        0x6255255fa2fae95bull, // 33 __agpu_f32_max
        0x8ad7836684a52b23ull, // 34 __agpu_bf16_min
        0xe4f065836344b47full, // 35 __agpu_bf16_max
        0x9987bdaef978cba0ull, // 36 __agpu_f32_min_nan
        0xbd2087af1c2eeb4cull, // 37 __agpu_f32_max_nan
        0x41383828506d1e58ull, // 38 __agpu_bf16_min_nan
        0x08baf56e1367a0bcull, // 39 __agpu_bf16_max_nan
    };
    static_assert(sizeof(kSnapshots) / sizeof(kSnapshots[0]) ==
                  static_cast<std::size_t>(Helper::Count));
    for (int i = 0; i < (int)Helper::Count; ++i) {
      std::uint64_t hash = 0xcbf29ce484222325ull;
      for (unsigned char ch : helperSource(static_cast<Helper>(i))) {
        hash ^= ch;
        hash *= 0x100000001b3ull;
      }
      CHECK_EQ(hash, kSnapshots[i]);
    }
    std::ostringstream os;
    printPrelude(os, all);
    const std::string full = os.str();
    CHECK(full.size() > 5000);
    for (int i = 0; i < (int)Helper::Count; ++i)
      CHECK_HAS(full, helperName(static_cast<Helper>(i)));
  }

  return ::agpu_test::report("Prelude");
}
