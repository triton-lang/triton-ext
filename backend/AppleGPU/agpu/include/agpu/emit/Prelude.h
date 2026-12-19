// Prelude.h - the helper definitions a kernel needs before it can link.
#ifndef AGPU_PRELUDE_H
#define AGPU_PRELUDE_H

#include "agpu/core/EnumBitset.h"
#include "agpu/msl/Builtins.h"
#include "agpu/plan/AssertPlan.h"
#include "agpu/plan/AtomicPlan.h"
#include "agpu/plan/Elementwise.h"
#include "agpu/plan/MathFn.h"
#include "agpu/plan/PrintPlan.h"
#include "agpu/plan/ReductionPlan.h"
#include "agpu/plan/TypeConvert.h"

#include <cstdint>
#include <iomanip>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace agpu {

// Emission order. A helper must precede any helper that calls it.
enum class Helper {
#define HELPER(Name, Symbol, Deps) Name,
#include "agpu/msl/Helpers.def"

  Count,
};

namespace hn = msl::builtin::helper;

inline const char *helperName(Helper h) {
  switch (h) {
#define HELPER(Name, Symbol, Deps)                                             \
  case Helper::Name:                                                           \
    return hn::Name;
#include "agpu/msl/Helpers.def"
  case Helper::Count:
    break;
  }
  return "";
}

// One row per fp8 encoding: which helper packs it and which unpacks it.
struct Fp8Helpers {
  FloatKind kind;
  Helper pack;
  Helper unpack;
};

inline constexpr Fp8Helpers kFp8Helpers[] = {
    {FloatKind::E4M3, Helper::Fp8PackE4M3, Helper::Fp8UnpackE4M3},
    {FloatKind::E5M2, Helper::Fp8PackE5M2, Helper::Fp8UnpackE5M2},
    {FloatKind::E4B8, Helper::Fp8PackE4B8, Helper::Fp8UnpackE4B8},
    {FloatKind::E5B16, Helper::Fp8PackE5B16, Helper::Fp8UnpackE5B16},
};

inline bool convertHelper(const ConvertPlan &p, Helper &out) {
  const bool brain = p.to.floatKind == FloatKind::Brain;
  switch (p.kind) {
  case ConvertKind::NarrowRtz:
    out = brain ? Helper::RtzBfloat : Helper::RtzHalf;
    return true;
  case ConvertKind::NarrowRtne:
    out = brain ? Helper::RtneBfloat : Helper::RtneHalf;
    return true;
  case ConvertKind::Fp8Pack:
  case ConvertKind::Fp8Unpack:
    for (const Fp8Helpers &h : kFp8Helpers)
      if (h.kind == p.fp8) {
        out = p.kind == ConvertKind::Fp8Pack ? h.pack : h.unpack;
        return true;
      }
    return false;
  default:
    return false;
  }
}

// The helper that narrows to a 16-bit float and returns its bits, for the
// plans that have one.
inline std::optional<Helper> narrowIntHelperFor(const ConvertPlan &p) {
  if (p.kind != ConvertKind::NarrowRtne || p.to.kind != ElemType::Kind::Float ||
      p.to.bits != 16)
    return std::nullopt;
  return p.to.floatKind == FloatKind::Brain ? Helper::RtneIntBfloat
                                            : Helper::RtneIntHalf;
}

// Which prelude helper a math function lowers to. False for everything Metal
// spells itself.
inline bool mathHelper(MathFn fn, Helper &out,
                       MathPolicy policy = MathPolicy::Strict) {
  switch (fn) {
  case MathFn::Erf:
    out = Helper::Erf;
    return true;
  case MathFn::Cbrt:
    out = Helper::Cbrt;
    return true;
  case MathFn::Sqrt:
    if (policy == MathPolicy::Fast)
      return false;
    out = Helper::SqrtF;
    return true;
  default:
    return false;
  }
}

inline std::optional<Helper> softMulHelperFor(ElemType elem) {
  if (elem.kind != ElemType::Kind::Float)
    return std::nullopt;
  if (elem.floatKind == FloatKind::Brain)
    return Helper::SoftMulBf16;
  if (elem.bits == 32)
    return Helper::SoftMulF32;
  return std::nullopt;
}

class HelperSet {
public:
  // Adds `h` and all transitive dependencies declared in `msl/Helpers.def`.
  void add(Helper h) {
    if (bits_.has(h))
      return;
    bits_.add(h);
    switch (h) {
#define DEP(D) add(Helper::D);
#define HELPER(Name, Symbol, Deps)                                             \
  case Helper::Name:                                                           \
    Deps break;
#include "agpu/msl/Helpers.def"
    case Helper::Count:
      break;
    }
  }
  bool has(Helper h) const { return bits_.has(h); }
  bool any() const { return bits_.any(); }

  void require(const AtomicPlan &p) {
    switch (p.strategy) {
    case AtomicStrategy::FloatCas:
      add(Helper::AtomicRmwF32);
      return;
    case AtomicStrategy::Packed16:
      add(Helper::AtomicRmwPacked16);
      return;
    default:
      return;
    }
  }

  void require(MathFn fn, MathPolicy policy = MathPolicy::Strict) {
    Helper h;
    if (mathHelper(fn, h, policy))
      add(h);
  }

  void require(MathFn fn, ElemType elem,
               MathPolicy policy = MathPolicy::Strict) {
    require(fn, policy);
    if (mathResultNarrows(fn, elem) && elem == bf16())
      add(Helper::RtneBfloat);
  }

  void require(MathFn3 fn, ElemType elem,
               MathPolicy policy = MathPolicy::Strict) {
    if (mathWidensToFloat(elem) && elem == bf16())
      add(Helper::RtneBfloat);
    if (policy == MathPolicy::Fast || fn != MathFn3::Fma ||
        elem.kind != ElemType::Kind::Float || elem.bits != 32)
      return;
    add(Helper::Fma);
  }

  void require(MathFn2 fn, ElemType elem, bool propagateNan = false,
               MathPolicy policy = MathPolicy::Strict) {
    if (fn == MathFn2::Divide && policy == MathPolicy::Strict &&
        divideNeedsHelper(elem))
      add(Helper::DivF);
    const bool minMax = fn == MathFn2::Min || fn == MathFn2::Max;
    const CompareBy by = compareByFor(elem, policy);
    if (minMax)
      requireMinMax(fn == MathFn2::Max, by, propagateNan);
    if (elem == bf16() && (!minMax || by == CompareBy::Value))
      add(Helper::RtneBfloat);
  }

  void require(EwOp op, ElemType elem, MathPolicy = MathPolicy::Strict) {
    if (op == EwOp::DivF && divideNeedsHelper(elem))
      add(Helper::DivF);
  }

  void requireKeyedFold() {
    add(Helper::F32Key);
    add(Helper::F32Unkey);
  }

  void require(const ReductionPlan &plan) {
    if (plan.laneFoldsKeys(plan.scratch.warpSize))
      requireKeyedFold();
    if (plan.laneIntrinsic(plan.scratch.warpSize) && plan.elemAt(0) == bf16())
      add(Helper::RtneBfloat);
  }

  void require(FCmp pred, CompareBy by, bool self = false) {
    if (planFCmp(pred, by, self).kind == FCmpPlan::Kind::Relation)
      requireKey(by);
  }

  void require(const ConvertPlan &p) {
    Helper h;
    if (!convertHelper(p, h))
      return;
    add(h);
    if (p.narrows != ConvertKind::None)
      require(p.narrowing());
  }

private:
  void requireKey(CompareBy by) {
    if (by == CompareBy::F32Key)
      add(Helper::F32Key);
    else if (by == CompareBy::Bf16Key)
      add(Helper::Bf16Key);
  }

  void requireMinMax(bool max, CompareBy by, bool propagateNan = false) {
    if (by == CompareBy::F32Key) {
      if (propagateNan)
        add(max ? Helper::F32MaxNan : Helper::F32MinNan);
      else
        add(max ? Helper::F32Max : Helper::F32Min);
    } else if (by == CompareBy::Bf16Key) {
      if (propagateNan)
        add(max ? Helper::Bf16MaxNan : Helper::Bf16MinNan);
      else
        add(max ? Helper::Bf16Max : Helper::Bf16Min);
    }
  }

  EnumBitset<Helper, std::uint64_t> bits_;
};

// ── parameterized MSL helper templates ────────────────────────────────────

namespace detail {

inline std::string hexU(uint32_t v) {
  std::ostringstream os;
  os << "0x" << std::hex << v << "u";
  return os.str();
}

// The `op` ladder both CAS helpers carry, generated from `AtomicPlan.h`'s
// `EmuRmw` codes.
inline std::string emuRmwLadder(const char *cur) {
  std::ostringstream os;
  os << "op == " << static_cast<int>(EmuRmw::Add) << " ? " << cur
     << " + v : op == " << static_cast<int>(EmuRmw::Max) << " ? metal::max("
     << cur << ", v) : op == " << static_cast<int>(EmuRmw::Min)
     << " ? metal::min(" << cur << ", v) : v";
  return os.str();
}

// IEEE/FP8 RTNE packer from f32: shared by `RtneIntHalf` (16-bit) and all four
// 8-bit FP8 formats (e4m3, e5m2, e4b8, e5b16).
struct FloatPackSpec {
  const char *name;
  const char *retTy;
  int sgnShift;
  uint32_t sgnMask;
  int mantBits;
  int bias;
  int minSubExp;
  std::string nanRet;
  std::string ovfCond;
  std::string ovfRet;
  bool zeroUnderflow; // FNUZ formats map negative zero / underflow to +0
  bool takesRtz = false;
};

inline std::string buildFloatPacker(const FloatPackSpec &s) {
  const int drop = 23 - s.mantBits;
  const uint32_t remMask = (1u << drop) - 1u;
  const uint32_t halfBit = 1u << (drop - 1);
  const std::string ufZero = s.zeroUnderflow
                                 ? std::string("(") + s.retTy + ")0u"
                                 : std::string("(") + s.retTy + ")sgn";
  const std::string subRet =
      s.zeroUnderflow ? std::string("(") + s.retTy + ")(m ? sgn | m : 0u)"
                      : std::string("(") + s.retTy + ")(sgn | m)";
  const char *ifNearest = s.takesRtz ? "if (!rtz && (" : "if (";
  const char *endNearest = s.takesRtz ? "))" : ")";
  std::ostringstream os;
  os << "inline " << s.retTy << " " << s.name << "(float v"
     << (s.takesRtz ? ", bool rtz = false" : "") << ") {\n"
     << "  uint u = as_type<uint>(v);\n"
     << "  uint sgn = u >> " << s.sgnShift << " & " << hexU(s.sgnMask) << ";\n"
     << "  int e32 = (int)(u >> 23 & 0xffu);\n"
     << "  uint mant = u & 0x7fffffu;\n"
     << "  if (e32 == 0xffu) {\n"
     << "    return " << s.nanRet << ";\n"
     << "  }\n"
     << "  int ex = e32 - 127 + " << s.bias << ";\n"
     << "  if (" << s.ovfCond << ") {\n"
     << "    return " << s.ovfRet << ";\n"
     << "  }\n"
     << "  if (ex <= 0) {\n"
     << "    if (ex < " << s.minSubExp << ") {\n"
     << "      return " << ufZero << ";\n"
     << "    }\n"
     << "    uint fm = mant | 0x800000u;\n"
     << "    int sh = " << (drop + 1) << " - ex;\n"
     << "    uint m = fm >> sh;\n"
     << "    uint rem = fm & (1u << sh) - 1u;\n"
     << "    uint half_ = 1u << (sh - 1);\n"
     << "    " << ifNearest << "rem > half_ || rem == half_ && m & 1u"
     << endNearest << " m += 1;\n"
     << "    return " << subRet << ";\n"
     << "  }\n"
     << "  uint m = mant >> " << drop << ";\n"
     << "  uint rem = mant & " << hexU(remMask) << ";\n"
     << "  uint bits = sgn | (uint)ex << " << s.mantBits << " | m;\n"
     << "  " << ifNearest << "rem > " << hexU(halfBit)
     << " || rem == " << hexU(halfBit) << " && m & 1u" << endNearest
     << " bits += 1;\n"
     << "  return (" << s.retTy << ")bits;\n"
     << "}";
  return os.str();
}

// FP8 byte -> f32 unpacker for all four FP8 encodings.
inline std::string buildFp8Unpacker(const char *name, int mantBits, int bias,
                                    bool fnuz, const char *specialCond,
                                    const char *specialRet) {
  const int expBits = 7 - mantBits;
  const uint32_t expMask = (1u << expBits) - 1u;
  const uint32_t mantMask = (1u << mantBits) - 1u;
  const uint32_t implicitBit = 1u << mantBits;
  const int mantShift = 23 - mantBits;
  std::ostringstream os;
  os << "inline float " << name << "(uchar b) {\n";
  if (fnuz)
    os << "  if (b == 0x80u) {\n"
       << "    return as_type<float>(0x7fc00000u);\n"
       << "  }\n";
  os << "  uint sgn = ((uint)b & 0x80u) << 24;\n"
     << "  uint e = (uint)b >> " << mantBits << " & " << hexU(expMask) << ";\n"
     << "  uint m = (uint)b & " << hexU(mantMask) << ";\n"
     << "  if (e == 0u) {\n"
     << "    if (m == 0u) {\n"
     << "      return as_type<float>(sgn);\n"
     << "    }\n"
     << "    int sh = 0;\n"
     << "    while ((m & " << hexU(implicitBit) << ") == 0u) {\n"
     << "      m <<= 1;\n"
     << "      sh += 1;\n"
     << "    }\n"
     << "    m &= " << hexU(mantMask) << ";\n"
     << "    uint e32 = (uint)(" << (127 - bias + 1) << " - sh);\n"
     << "    return as_type<float>(sgn | e32 << 23 | m << " << mantShift
     << ");\n"
     << "  }\n";
  if (specialCond && specialRet)
    os << "  if (" << specialCond << ") {\n"
       << "    return " << specialRet << ";\n"
       << "  }\n";
  os << "  uint e32 = e + 127u - " << bias << "u;\n"
     << "  return as_type<float>(sgn | e32 << 23 | m << " << mantShift << ");\n"
     << "}";
  return os.str();
}

// Ring-buffer appender shared by `tt.print` and `tt.assert`. Offsets come
// straight from `PrintPlan.h` / `AssertPlan.h` so host & device stay in sync.
inline std::string buildRecordAppender(const char *name, int headWord,
                                       int maxRecords, int headerWords,
                                       int recordWords,
                                       const std::vector<const char *> &params,
                                       const std::vector<int> &offsets) {
  std::ostringstream os;
  os << "inline void " << name << "(device atomic_uint * buf";
  for (const char *p : params)
    os << ", uint " << p;
  os << ") {\n"
     << "  uint slot = atomic_fetch_add_explicit(buf";
  if (headWord != 0)
    os << " + " << headWord;
  os << ", 1u, memory_order_relaxed);\n"
     << "  if (slot >= " << maxRecords << "u) {\n"
     << "    return;\n"
     << "  }\n"
     << "  device atomic_uint * rec = buf + " << headerWords << " + slot * "
     << recordWords << ";\n";
  for (std::size_t i = 0; i < params.size(); ++i) {
    os << "  atomic_store_explicit(rec";
    if (offsets[i] != 0)
      os << " + " << offsets[i];
    os << ", " << params[i] << ", memory_order_relaxed);\n";
  }
  os << "}";
  return os.str();
}

// Subnormal-preserving IEEE multiply for f32 (23 mantissa bits) and bf16 (7).
inline std::string buildSoftMul(const char *name, const char *ty,
                                int mantBits) {
  const bool bf = mantBits == 7;
  const auto ret = [&](const std::string &payload) -> std::string {
    if (bf)
      return "return as_type<bfloat>((ushort)(sg >> 16u | " + payload + "));";
    return "return as_type<float>(sg | " + payload + ");";
  };
  const std::string qnan = bf ? "0x7fc0u" : "0x7fc00000u";
  const std::string inf = bf ? "0x7f80u" : "0x7f800000u";
  std::ostringstream os;
  os << "inline " << ty << " " << name << "(" << ty << " a, " << ty
     << " b) {\n";
  if (bf)
    os << "  uint ua = (uint)as_type<ushort>(a) << 16u;\n"
       << "  uint ub = (uint)as_type<ushort>(b) << 16u;\n";
  else
    os << "  uint ua = as_type<uint>(a);\n"
       << "  uint ub = as_type<uint>(b);\n";
  os << "  uint sg = (ua ^ ub) & 0x80000000u;\n"
     << "  uint ea = ua >> 23u & 0xffu;\n"
     << "  uint ma = ua & 0x7fffffu;\n"
     << "  uint eb = ub >> 23u & 0xffu;\n"
     << "  uint mb = ub & 0x7fffffu;\n"
     << "  if (ea == 255u || eb == 255u) {\n"
     << "    if (ea == 255u && ma != 0u || eb == 255u && mb != 0u) {\n"
     << "      " << ret(qnan) << "\n"
     << "    }\n"
     << "    if ((ea | ma) == 0u || (eb | mb) == 0u) {\n"
     << "      " << ret(qnan) << "\n"
     << "    }\n"
     << "    " << ret(inf) << "\n"
     << "  }\n"
     << "  if ((ea | ma) == 0u || (eb | mb) == 0u) {\n"
     << "    " << ret("0u") << "\n"
     << "  }\n"
     << "  int xa = ea != 0u ? (int)ea : 1;\n"
     << "  uint sa = ea != 0u ? ma | 0x800000u : ma;\n"
     << "  int xb = eb != 0u ? (int)eb : 1;\n"
     << "  uint sb = eb != 0u ? mb | 0x800000u : mb;\n"
     << "  ulong p = (ulong)sa * (ulong)sb;\n"
     << "  int k = xa + xb - 300;\n"
     << "  int lo = metal::max(63 - (int)metal::clz(p) + k, -126);\n"
     << "  if (lo > 127) {\n"
     << "    " << ret(inf) << "\n"
     << "  }\n"
     << "  int sh = lo - " << mantBits << " - k;\n"
     << "  if (sh > 63) {\n"
     << "    " << ret("0u") << "\n"
     << "  }\n"
     << "  ulong q = p >> sh;\n"
     << "  if (sh > 0) {\n"
     << "    ulong rem = p - (q << sh);\n"
     << "    ulong tie = (ulong)1u << (sh - 1);\n"
     << "    if (rem > tie || rem == tie && (q & 1ul) != 0ul) q = q + 1ul;\n"
     << "  }\n"
     << "  uint bits = (uint)((lo + 126) << " << mantBits << ") + (uint)q;\n"
     << "  if (bits >= " << inf << ") {\n"
     << "    " << ret(inf) << "\n"
     << "  }\n"
     << "  " << ret("bits") << "\n"
     << "}";
  return os.str();
}

inline std::string buildFloatKey(const char *name, const char *inTy,
                                 const char *bitsTy, const char *magMask,
                                 const char *signMask) {
  std::ostringstream os;
  os << "inline int " << name << "(" << inTy << " x) {\n"
     << "  uint u = (uint)as_type<" << bitsTy << ">(x);\n"
     << "  int m = (int)(u & " << magMask << ");\n"
     << "  return (u & " << signMask << ") != 0u ? -m : m;\n"
     << "}";
  return os.str();
}

inline std::string buildKeyedMinMax(const char *name, const char *ty,
                                    const char *keyFn, bool isMax,
                                    bool propNan) {
  const char *cmp = isMax ? ">=" : "<=";
  std::ostringstream os;
  os << "inline " << ty << " " << name << "(" << ty << " a, " << ty
     << " b) {\n  return ";
  if (propNan)
    os << "(metal::isnan(a) || metal::isnan(b)) ? a + b : ";
  else
    os << "metal::isnan(b) ? a : metal::isnan(a) ? b : ";
  os << keyFn << "(a) " << cmp << " " << keyFn << "(b) ? a : b;\n}";
  return os.str();
}

// Normalises an f32 operand (normal or subnormal) into an unbiased exponent
// `e<x>` and significand `f<x>` in [1, 2) (signed when `keepSign` is true).
inline std::string emitNormF32(const char *x, bool keepSign) {
  std::ostringstream os;
  if (keepSign) {
    os << "  bool z" << x << " = (u" << x << " >> 23 & 0xffu) == 0u;\n"
       << "  uint k" << x << " = z" << x << " ? as_type<uint>((float)(u" << x
       << " & 0x7fffffu)) : u" << x << ";\n"
       << "  int e" << x << " = (int)(k" << x << " >> 23 & 0xffu) - (z" << x
       << " ? 276 : 127);\n"
       << "  float f" << x << " = as_type<float>(k" << x
       << " & 0x7fffffu | 0x3f800000u | u" << x << " & 0x80000000u);\n";
  } else {
    os << "  bool z" << x << " = m" << x << " >> 23 == 0u;\n"
       << "  uint k" << x << " = z" << x << " ? as_type<uint>((float)m" << x
       << ") : m" << x << ";\n"
       << "  int e" << x << " = (int)(k" << x << " >> 23) - (z" << x
       << " ? 276 : 127);\n"
       << "  float f" << x << " = as_type<float>(k" << x
       << " & 0x7fffffu | 0x3f800000u);\n";
  }
  return os.str();
}

// Repacks a scaled f32 result (`uVar`, exponent `E`, sign `sg`) handling
// overflow, normal range, and RTNE subnormal underflow with caller-supplied
// exact-tie resolution.
inline std::string emitSubnormalRepack(const char *uVar, const char *qVar,
                                       int maxShift, const char *tieBody) {
  std::ostringstream os;
  os << "  if (E > 127) {\n"
     << "    return as_type<float>(sg | 0x7f800000u);\n"
     << "  }\n"
     << "  if (E >= -126) {\n"
     << "    return as_type<float>(sg | (uint)(E + 127) << 23 | " << uVar
     << " & 0x7fffffu);\n"
     << "  }\n"
     << "  int sh = -126 - E;\n"
     << "  if (sh > " << maxShift << ") {\n"
     << "    return as_type<float>(sg);\n"
     << "  }\n"
     << "  uint M = " << uVar << " & 0x7fffffu | 0x800000u;\n"
     << "  uint rem = M & (1u << sh) - 1u;\n"
     << "  uint hb = 1u << (sh - 1);\n"
     << "  uint " << qVar << " = M >> sh;\n"
     << "  if (rem > hb) {\n"
     << "    " << qVar << " = " << qVar << " + 1u;\n"
     << "  } else if (rem == hb) {\n"
     << tieBody << "  }\n"
     << "  return as_type<float>(sg | " << qVar << ");\n"
     << "}";
  return os.str();
}

} // namespace detail

inline std::string buildHelperSource(Helper h) {
  using namespace detail;
  switch (h) {
  case Helper::AtomicRmwF32:
    return std::string("inline float __agpu_atomic_rmw_f32(device atomic_uint "
                       "* p, float v, int op) {\n"
                       "  uint expected = atomic_load_explicit(p, "
                       "memory_order_relaxed);\n"
                       "  float old;\n"
                       "  while (true) {\n"
                       "    old = as_type<float>(expected);\n"
                       "    float next = ") +
           emuRmwLadder("old") +
           ";\n"
           "    if (atomic_compare_exchange_weak_explicit(p, &expected, "
           "as_type<uint>(next), memory_order_relaxed, memory_order_relaxed)) "
           "break;\n"
           "  }\n"
           "  return old;\n"
           "}";

  case Helper::Erf:
    return R"msl(inline float __agpu_erf(float x) {
  float s = metal::sign(x);
  float a = metal::abs(x);
  float t = 1.0f / (1.0f + 0.3275911f * a);
  float y = 1.0f - ((((1.0614054f * t - 1.4531521f) * t + 1.4214138f) * t - 0.28449672f) * t + 0.2548296f) * t * metal::exp(-a * a);
  return s * y;
})msl";

  case Helper::Cbrt:
    return R"msl(inline float __agpu_cbrt(float x) {
  float a = metal::abs(x);
  if (a == 0.0f || metal::isinf(a)) {
    return x;
  }
  float y = metal::precise::pow(a, 1.0f / 3.0f);
  y = y - (y - a / (y * y)) * (1.0f / 3.0f);
  return x < 0.0f ? -y : y;
})msl";

  case Helper::RtneIntHalf:
    return buildFloatPacker({hn::RtneIntHalf, "ushort", 16, 0x8000u, 10, 15,
                             -10,
                             "(ushort)(sgn | 0x7c00u | (mant ? 0x200u : 0u))",
                             "ex >= 31", "(ushort)(sgn | 0x7c00u)", false});

  case Helper::RtneIntBfloat:
    return R"msl(inline ushort __agpu_rtne_int_bfloat(float v) {
  uint u = as_type<uint>(v);
  uint lsb = u >> 16 & 1u;
  uint sum = u + 0x7fffu + lsb;
  uint rounded = sum >> 16;
  uint special = u >> 16 & 0xff80u | (u & 0x7fffffu ? 0x40u : 0u);
  return (ushort)((u >> 23 & 0xffu) == 0xffu ? special : rounded);
})msl";

  case Helper::RtneHalf:
    return R"msl(inline half __agpu_rtne_half(float v) {
  return as_type<half>(__agpu_rtne_int_half(v));
})msl";

  case Helper::RtneBfloat:
    return R"msl(inline bfloat __agpu_rtne_bfloat(float v) {
  return as_type<bfloat>(__agpu_rtne_int_bfloat(v));
})msl";

  case Helper::RtzHalf:
    return R"msl(inline half __agpu_rtz_half(float v) {
  uint u = as_type<uint>(v);
  ushort bits;
  uint sgn = u >> 16 & 0x8000u;
  int ex = (int)(u >> 23 & 0xffu) - 112;
  uint mant = u & 0x7fffffu;
  if ((u >> 23 & 0xffu) == 0xffu) {
    bits = (ushort)(sgn | 0x7c00u | (mant ? 0x200u : 0u));
  } else if (ex >= 31) {
    bits = (ushort)(sgn | 0x7bffu);
  } else if (ex <= 0) {
    if (ex < -10) {
      bits = (ushort)sgn;
    } else {
      uint m = (mant | 0x800000u) >> (14 - ex);
      bits = (ushort)(sgn | m);
    }
  } else {
    bits = (ushort)(sgn | (uint)ex << 10 | mant >> 13);
  }
  return as_type<half>(bits);
})msl";

  case Helper::RtzBfloat:
    return R"msl(inline bfloat __agpu_rtz_bfloat(float v) {
  uint u = as_type<uint>(v);
  return as_type<bfloat>((ushort)((u & 0x7fffffffu) > 0x7f800000u ? u >> 16 & 0xffffu | 0x40u : u >> 16 & 0xffffu));
})msl";

  case Helper::AtomicRmwPacked16:
    return std::string("template <typename T>\n"
                       "inline ushort __agpu_narrow16(float v);\n"
                       "template <>\n"
                       "inline ushort __agpu_narrow16<half>(float v) {\n"
                       "  return __agpu_rtne_int_half(v);\n"
                       "}\n"
                       "template <>\n"
                       "inline ushort __agpu_narrow16<bfloat>(float v) {\n"
                       "  return __agpu_rtne_int_bfloat(v);\n"
                       "}\n\n"
                       "template <typename T>\n"
                       "inline T __agpu_atomic_rmw_packed16(device atomic_uint "
                       "* word, bool high, float v, int op) {\n"
                       "  uint expected = atomic_load_explicit(word, "
                       "memory_order_relaxed);\n"
                       "  T old;\n"
                       "  while (true) {\n"
                       "    ushort bits = high ? ushort(expected >> 16) : "
                       "ushort(expected & 0xffffu);\n"
                       "    old = as_type<T>(bits);\n"
                       "    float cur = float(old);\n"
                       "    float next = ") +
           emuRmwLadder("cur") +
           ";\n"
           "    ushort nb = __agpu_narrow16<T>(next);\n"
           "    uint merged = high ? expected & 0xffffu | uint(nb) << 16 : "
           "expected & 0xffff0000u | uint(nb);\n"
           "    if (atomic_compare_exchange_weak_explicit(word, &expected, "
           "merged, memory_order_relaxed, memory_order_relaxed)) break;\n"
           "  }\n"
           "  return old;\n"
           "}";

  case Helper::Fp8PackE4M3:
    return buildFloatPacker({hn::Fp8PackE4M3, "uchar", 24, 0x80u, 3, 7, -6,
                             "(uchar)(sgn | (mant ? 0x7fu : 0x7eu))",
                             "ex >= 16 || ex == 15 && mant > 0x600000u",
                             "(uchar)(sgn | 0x7eu)", false, true});

  case Helper::Fp8UnpackE4M3:
    return buildFp8Unpacker(hn::Fp8UnpackE4M3, 3, 7, false,
                            "e == 0xfu && m == 0x7u",
                            "as_type<float>(sgn | 0x7f800000u | 0x400000u)");

  case Helper::Fp8PackE5M2:
    return buildFloatPacker({hn::Fp8PackE5M2, "uchar", 24, 0x80u, 2, 15, -2,
                             "(uchar)(sgn | (mant ? 0x7eu : 0x7bu))",
                             "ex >= 31 || ex == 30 && mant > 0x600000u",
                             "(uchar)(sgn | 0x7bu)", false, true});

  case Helper::Fp8UnpackE5M2:
    return buildFp8Unpacker(hn::Fp8UnpackE5M2, 2, 15, false, "e == 0x1fu",
                            "as_type<float>(sgn | 0x7f800000u | m << 21)");

  case Helper::Fp8PackE4B8:
    return buildFloatPacker({hn::Fp8PackE4B8, "uchar", 24, 0x80u, 3, 8, -6,
                             "(uchar)0x80u",
                             "ex >= 16 || ex == 15 && mant > 0x700000u",
                             "(uchar)(sgn | 0x7fu)", true, true});

  case Helper::Fp8UnpackE4B8:
    return buildFp8Unpacker(hn::Fp8UnpackE4B8, 3, 8, true, nullptr, nullptr);

  case Helper::Fp8PackE5B16:
    return buildFloatPacker({hn::Fp8PackE5B16, "uchar", 24, 0x80u, 2, 16, -2,
                             "(uchar)0x80u",
                             "ex >= 32 || ex == 31 && mant > 0x600000u",
                             "(uchar)(sgn | 0x7fu)", true, true});

  case Helper::Fp8UnpackE5B16:
    return buildFp8Unpacker(hn::Fp8UnpackE5B16, 2, 16, true, nullptr, nullptr);

  case Helper::Fp4Unpack:
    return R"msl(inline float __agpu_e2m1_to_f32(uchar nib) {
  const float kV[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return kV[(uint)nib & 0xfu];
})msl";

  case Helper::PrintAppend:
    return buildRecordAppender(
        hn::PrintAppend, printHeaderWord(PrintHeader::Head),
        kPrintBufferRecords, kPrintHeaderWords, kPrintRecordWords,
        {"site", "pid", "tid", "index", "type", "value", "operand"},
        {printFieldWord(PrintField::Site), printFieldWord(PrintField::Pid),
         printFieldWord(PrintField::Tid), printFieldWord(PrintField::Index),
         printFieldWord(PrintField::Type), printFieldWord(PrintField::Value),
         printFieldWord(PrintField::Operand)});

  case Helper::AssertRecord:
    return buildRecordAppender(
        hn::AssertRecord, assertHeaderWord(AssertHeader::Head),
        kAssertBufferRecords, kAssertHeaderWords, kAssertRecordWords,
        {"site", "pid", "tid"},
        {assertFieldWord(AssertField::Site), assertFieldWord(AssertField::Pid),
         assertFieldWord(AssertField::Tid)});

  case Helper::NarrowF64:
    return R"msl(inline float __agpu_f64_to_f32(uint hi, uint lo) {
  uint ex = hi >> 20 & 0x7ffu;
  ulong mant = (ulong)(hi & 0xfffffu) << 32 | (ulong)lo;
  if (ex == 0x7ffu) {
    return as_type<float>(hi & 0x80000000u | (mant != (ulong)0 ? 0x7fc00000u : 0x7f800000u));
  }
  if (ex == 0u) {
    return as_type<float>(hi & 0x80000000u);
  }
  int E = (int)ex - 1023;
  if (E > 127) {
    return as_type<float>(hi & 0x80000000u | 0x7f800000u);
  }
  ulong sig = (ulong)1 << 52 | mant;
  int shift = E >= -126 ? 29 : 29 + (-126 - E);
  if (shift > 54) {
    return as_type<float>(hi & 0x80000000u);
  }
  ulong q = sig >> shift;
  ulong rem = sig & ((ulong)1 << shift) - (ulong)1;
  ulong hb = (ulong)1 << (shift - 1);
  if (rem > hb || rem == hb && q & (ulong)1) q = q + (ulong)1;
  if (shift == 29) {
    if (q >= (ulong)1 << 24) {
      q = q >> 1;
      E = E + 1;
      if (E > 127) {
        return as_type<float>(hi & 0x80000000u | 0x7f800000u);
      }
    }
    return as_type<float>(hi & 0x80000000u | (uint)(E + 127) << 23 | (uint)q & 0x7fffffu);
  } else {
    return as_type<float>(hi & 0x80000000u | (uint)q);
  }
})msl";

  case Helper::SoftFma:
    return std::string(
               R"msl(__attribute__((noinline)) static float __agpu_soft_fma(float a, float b, float c) {
  uint ua = as_type<uint>(a);
  uint ma = ua & 0x7fffffffu;
  uint ub = as_type<uint>(b);
  uint mb = ub & 0x7fffffffu;
  uint uc = as_type<uint>(c);
  uint mc = uc & 0x7fffffffu;
  uint ps = (ua ^ ub) & 0x80000000u;
  if (ma > 0x7f800000u || mb > 0x7f800000u || mc > 0x7f800000u) {
    return as_type<float>(0x7fc00000u);
  }
  if (ma == 0x7f800000u || mb == 0x7f800000u) {
    if (ma == 0u || mb == 0u) {
      return as_type<float>(0x7fc00000u);
    }
    if (mc == 0x7f800000u && (uc & 0x80000000u) != ps) {
      return as_type<float>(0x7fc00000u);
    }
    return as_type<float>(ps | 0x7f800000u);
  }
  if (mc == 0x7f800000u) {
    return c;
  }
  if (ma == 0u || mb == 0u) {
    if (mc != 0u) {
      return c;
    }
    return as_type<float>(ps & uc);
  }
)msl") + emitNormF32("a", true) +
           emitNormF32("b", true) + emitNormF32("c", true) +
           R"msl(  int S = ea + eb;
  float g = 0.0f;
  if (mc != 0u) {
    int d = ec - S;
    if (d > 60) {
      fa = fa * as_type<float>(0x21800000u);
      g = fc;
      S = ec;
    } else if (d < -60) {
      g = as_type<float>(uc & 0x80000000u | 0x21800000u);
    } else {
      g = as_type<float>(as_type<uint>(fc) + ((uint)d << 23));
    }
  }
  float y = metal::fma(fa, fb, g);
  uint uy = as_type<uint>(y);
  if ((uy & 0x7fffffffu) == 0u) {
    return 0.0f;
  }
  int E = (int)(uy >> 23 & 0xffu) - 127 + S;
  uint sg = uy & 0x80000000u;
)msl" + emitSubnormalRepack("uy", "q", 25, R"msl(    float u1 = fa * fb;
    float u2 = metal::fma(fa, fb, -u1);
    float a1 = g + u2;
    float t1 = a1 - g;
    float zz = g - (a1 - t1) + (u2 - t1);
    float b1 = u1 + a1;
    float t2 = b1 - u1;
    float b2 = u1 - (b1 - t2) + (a1 - t2);
    float r2 = b1 - y + b2 + zz;
    if (r2 == 0.0f) {
      q = q + (q & 1u);
    } else if ((as_type<uint>(r2) & 0x80000000u) == sg) q = q + 1u;
)msl");

  case Helper::Fma:
    return R"msl(inline float __agpu_fma(float a, float b, float c) {
  float r = metal::fma(a, b, c);
  bool near = metal::min3(metal::fabs(a), metal::fabs(b), metal::fabs(c)) < as_type<float>(0x800000u) || r == 0.0f;
  uint ma = as_type<uint>(a) & 0x7fffffffu;
  uint mb = as_type<uint>(b) & 0x7fffffffu;
  uint mc = as_type<uint>(c) & 0x7fffffffu;
  bool bad = near && (ma - 1u < 0x7fffffu || mb - 1u < 0x7fffffu || mc - 1u < 0x7fffffu || r == 0.0f && ((ma >> 23) + (mb >> 23) < 174u || mc >> 23 < 24u));
  if (__builtin_expect(bad, 0)) {
    return __agpu_soft_fma(a, b, c);
  }
  return r;
})msl";

  case Helper::SoftDivF:
    return std::string(
               R"msl(inline float __agpu_soft_div(float a, float b) {
  uint ua = as_type<uint>(a);
  uint ma = ua & 0x7fffffffu;
  uint ub = as_type<uint>(b);
  uint mb = ub & 0x7fffffffu;
  uint sg = (ua ^ ub) & 0x80000000u;
  if (ma > 0x7f800000u || mb > 0x7f800000u) {
    return as_type<float>(0x7fc00000u);
  }
  if (ma == 0x7f800000u) {
    if (mb == 0x7f800000u) {
      return as_type<float>(0x7fc00000u);
    }
    return as_type<float>(sg | 0x7f800000u);
  }
  if (mb == 0x7f800000u) {
    return as_type<float>(sg);
  }
  if (mb == 0u) {
    if (ma == 0u) {
      return as_type<float>(0x7fc00000u);
    }
    return as_type<float>(sg | 0x7f800000u);
  }
  if (ma == 0u) {
    return as_type<float>(sg);
  }
)msl") + emitNormF32("a", false) +
           emitNormF32("b", false) +
           R"msl(  float q = fa / fb;
  uint uq = as_type<uint>(q);
  int E = (int)(uq >> 23) - 127 + (ea - eb);
)msl" +
           emitSubnormalRepack("uq", "qq", 24,
                               R"msl(    float r = metal::fma(-q, fb, fa);
    if (r > 0.0f) {
      qq = qq + 1u;
    } else if (r == 0.0f) qq = qq + (qq & 1u);
)msl");

  case Helper::DivF:
    return R"msl(inline float __agpu_div(float a, float b) {
  float r = a / b;
  bool near = metal::min3(metal::fabs(a), metal::fabs(b), metal::fabs(r)) < as_type<float>(0x800000u);
  if (__builtin_expect(near, 0)) {
    uint ua = as_type<uint>(a);
    uint ub = as_type<uint>(b);
    if ((ua & 0x7fffffffu) == 0u) {
      return (ub & 0x7fffffffu) - 1u < 0x7fffffu ? as_type<float>((ua ^ ub) & 0x80000000u) : r;
    }
    return __agpu_soft_div(a, b);
  }
  return r;
})msl";

  case Helper::SqrtF:
    return R"msl(inline float __agpu_sqrt(float x) {
  uint u = as_type<uint>(x);
  uint m = u & 0x7fffffu;
  if (__builtin_expect((u & 0x7f800000u) == 0u && m != 0u, 0)) {
    if (u >> 31u != 0u) {
      return as_type<float>(0x7fc00000u);
    }
    return metal::precise::sqrt((float)(m << 1u)) * as_type<float>(0x1a000000u);
  }
  return metal::precise::sqrt(x);
})msl";

  case Helper::SoftMulF32:
    return buildSoftMul(hn::SoftMulF32, "float", 23);

  case Helper::SoftMulBf16:
    return buildSoftMul(hn::SoftMulBf16, "bfloat", 7);

  case Helper::F32Key:
    return buildFloatKey(hn::F32Key, "float", "uint", "0x7fffffffu",
                         "0x80000000u");

  case Helper::Bf16Key:
    return buildFloatKey(hn::Bf16Key, "bfloat", "ushort", "0x7fffu", "0x8000u");

  case Helper::F32Unkey:
    return R"msl(inline float __agpu_f32_unkey(int k) {
  uint m = (uint)(k < 0 ? -(k + 1) : k);
  return as_type<float>(k < 0 ? m | 0x80000000u : m);
})msl";

  case Helper::F32Min:
  case Helper::F32Max:
  case Helper::F32MinNan:
  case Helper::F32MaxNan: {
    const bool isMax = h == Helper::F32Max || h == Helper::F32MaxNan;
    const bool propNan = h == Helper::F32MinNan || h == Helper::F32MaxNan;
    return buildKeyedMinMax(helperName(h), "float", hn::F32Key, isMax, propNan);
  }

  case Helper::Bf16Min:
  case Helper::Bf16Max:
  case Helper::Bf16MinNan:
  case Helper::Bf16MaxNan: {
    const bool isMax = h == Helper::Bf16Max || h == Helper::Bf16MaxNan;
    const bool propNan = h == Helper::Bf16MinNan || h == Helper::Bf16MaxNan;
    return buildKeyedMinMax(helperName(h), "bfloat", hn::Bf16Key, isMax,
                            propNan);
  }

  case Helper::Count:
    break;
  }
  return {};
}

// Each helper's MSL source is constant; build and cache it once per process.
inline const std::string &helperSource(Helper h) {
  static const std::string kEmpty;
  const std::size_t idx = static_cast<std::size_t>(h);
  if (idx >= static_cast<std::size_t>(Helper::Count))
    return kEmpty;
  static std::string cache[static_cast<std::size_t>(Helper::Count)];
  static std::once_flag once[static_cast<std::size_t>(Helper::Count)];
  std::call_once(once[idx], [&] { cache[idx] = buildHelperSource(h); });
  return cache[idx];
}

} // namespace agpu

#endif // AGPU_PRELUDE_H
