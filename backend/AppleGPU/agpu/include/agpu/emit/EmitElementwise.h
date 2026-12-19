// EmitElementwise.h - the per-element operations, emitted.
//
// NaN compares false against everything including itself, so MSL's ordered
// operators need an explicit isnan() term for half the float predicates.
#ifndef AGPU_EMIT_ELEMENTWISE_H
#define AGPU_EMIT_ELEMENTWISE_H

#include "agpu/msl/Builtins.h"
#include "agpu/msl/Context.h"
#include "agpu/plan/Elementwise.h"
#include "agpu/plan/MathFn.h"

namespace agpu {

// Operand promotion and result type both come from `typesFor`: `divui` on an
// i32 reads both operands as uint and declares its result uint.
inline msl::Expr *ewExpr(msl::Context &c, EwOp op, ElemType elem, msl::Expr *a,
                         msl::Expr *b, MathPolicy = MathPolicy::Strict) {
  // MSL has no 1-bit arithmetic, so on i1 three operators differ from their
  // names.
  msl::BinOp bo;
  if (!spellingOf(op, elem, bo))
    return nullptr;
  if (op == EwOp::DivF && divideNeedsHelper(elem))
    return c.call(msl::builtin::helper::DivF, {a, b});

  const EwTypes t = typesFor(op, elem);
  const ElemType want = evalWidthFor(t.operand);
  if (!(want == elem)) {
    const msl::Type to = mslTypeOf(want);
    a = c.cast(to, a);
    b = c.cast(to, b);
  }
  return c.binary(bo, a, b);
}

// ── NaN ───────────────────────────────────────────────────────────────────

inline msl::Expr *isNanExpr(msl::Context &c, msl::Expr *v) {
  return c.call(msl::builtin::math::Isnan, {v});
}

inline msl::Expr *eitherIsNan(msl::Context &c, msl::Expr *a, msl::Expr *b) {
  return c.binary(msl::BinOp::LOr, isNanExpr(c, a), isNanExpr(c, b));
}

// ── float comparison ──────────────────────────────────────────────────────

inline msl::Expr *keyedOperand(msl::Context &c, CompareBy by, msl::Expr *x) {
  switch (by) {
  case CompareBy::F32Key:
    return c.call(msl::builtin::helper::F32Key, {x});
  case CompareBy::Bf16Key:
    return c.call(msl::builtin::helper::Bf16Key, {x});
  case CompareBy::Value:
    break;
  }
  return x;
}

// Operands are names: the guarded forms mention each operand twice (operator
// and isnan). Bind a computed value before calling.
inline msl::Expr *fcmpExpr(msl::Context &c, FCmp pred, const msl::Str &a,
                           const msl::Str &b, CompareBy by = CompareBy::Value) {
  const bool self = a == b;
  const FCmpPlan p = planFCmp(pred, by, self);
  const auto side = [&](const msl::Str &x) {
    return keyedOperand(c, by, c.var(x));
  };
  switch (p.kind) {
  case FCmpPlan::Kind::Constant:
    return c.litBool(p.constantValue);

  case FCmpPlan::Kind::NanTest: {
    msl::Expr *any =
        self ? isNanExpr(c, c.var(a)) : eitherIsNan(c, c.var(a), c.var(b));
    return p.wantNan ? any : c.unary(msl::UnOp::LNot, any);
  }

  case FCmpPlan::Kind::Relation: {
    msl::Expr *cmp = c.binary(p.op, side(a), side(b));
    switch (p.guard) {
    case NanGuard::None:
      return cmp;
    case NanGuard::MaskOut:
      return c.binary(
          msl::BinOp::LAnd,
          c.unary(msl::UnOp::LNot, eitherIsNan(c, c.var(a), c.var(b))), cmp);
    case NanGuard::OrIn:
      // NaN cases the ordered operator dropped go back in.
      return c.binary(msl::BinOp::LOr, eitherIsNan(c, c.var(a), c.var(b)), cmp);
    }
    return cmp;
  }
  }
  return nullptr;
}

inline msl::Expr *narrowMathResult(msl::Context &c, ElemType to,
                                   msl::Expr *val) {
  if (to == bf16())
    return c.call(msl::builtin::helper::RtneBfloat, {val});
  return c.cast(mslTypeOf(to), val);
}

inline msl::Expr *mathCall(msl::Context &c, const char *name, ElemType elem,
                           msl::SmallVec<msl::Expr *, 4> args) {
  if (!mathWidensToFloat(elem))
    return c.call(name, std::move(args));
  for (msl::Expr *&arg : args)
    arg = c.cast(mslTypeOf(f32()), arg);
  return narrowMathResult(c, elem, c.call(name, std::move(args)));
}

// ── min and max ───────────────────────────────────────────────────────────

// The NaN arm is `a + b`: it yields a NaN of the right type without naming
// one per float width.
inline const char *keyedMinMaxName(MathFn2 fn, CompareBy by,
                                   bool propagateNan = false) {
  namespace hn = msl::builtin::helper;
  const bool max = fn == MathFn2::Max;
  switch (by) {
  case CompareBy::F32Key:
    if (propagateNan)
      return max ? hn::F32MaxNan : hn::F32MinNan;
    return max ? hn::F32Max : hn::F32Min;
  case CompareBy::Bf16Key:
    if (propagateNan)
      return max ? hn::Bf16MaxNan : hn::Bf16MinNan;
    return max ? hn::Bf16Max : hn::Bf16Min;
  case CompareBy::Value:
    break;
  }
  return nullptr;
}

inline msl::Expr *minMaxPick(msl::Context &c, MathFn2 fn, ElemType elem,
                             msl::Expr *a, msl::Expr *b,
                             bool propagateNan = false,
                             MathPolicy policy = MathPolicy::Strict) {
  if (const char *keyed =
          keyedMinMaxName(fn, compareByFor(elem, policy), propagateNan))
    return c.call(keyed, {a, b});
  return mathCall(c, mathNameOf(fn), elem, {a, b});
}

inline msl::Expr *minMaxExprOf(msl::Context &c, MathFn2 fn, ElemType elem,
                               msl::Expr *a, msl::Expr *b, bool propagateNan,
                               MathPolicy policy = MathPolicy::Strict) {
  const CompareBy by = compareByFor(elem, policy);
  if (const char *keyed =
          keyedMinMaxName(fn, by, minMaxPropagatesNan(fn, elem, propagateNan)))
    return c.call(keyed, {a, b});
  msl::Expr *call = mathCall(c, mathNameOf(fn), elem, {a, b});
  if (!minMaxPropagatesNan(fn, elem, propagateNan))
    return call;
  return c.ternary(eitherIsNan(c, a, b), c.binary(msl::BinOp::Add, a, b), call);
}

inline msl::Expr *minMaxExpr(msl::Context &c, MathFn2 fn, ElemType elem,
                             const msl::Str &a, const msl::Str &b,
                             bool propagateNan,
                             MathPolicy policy = MathPolicy::Strict) {
  return minMaxExprOf(c, fn, elem, c.var(a), c.var(b), propagateNan, policy);
}

// ── the call-shaped math ──────────────────────────────────────────────────

// The operand type picks the spelling (`abs` is ambiguous on a float, `fabs`
// doesn't exist for integers) and whether the result needs narrowing back.
inline msl::Expr *mathExpr(msl::Context &c, MathFn fn, ElemType operand,
                           msl::Expr *v,
                           MathPolicy policy = MathPolicy::Strict) {
  // fp8's `abs` is bit arithmetic (clear the sign bit); the call form does
  // not compile.
  if (const int64_t mask = mathBitMaskOf(fn, operand)) {
    msl::Expr *masked = c.binary(msl::BinOp::And, v, c.lit(mask));
    if (!fp8AbsKeepsNan(operand))
      return masked;
    return c.ternary(c.binary(msl::BinOp::Eq, v, c.litHex(kFp8FnuzNan)), v,
                     masked);
  }

  msl::Expr *arg = mathResultNarrows(fn, operand) && operand == bf16()
                       ? static_cast<msl::Expr *>(c.cast(mslTypeOf(f32()), v))
                       : v;
  const char *callee = (fn == MathFn::Sqrt && policy == MathPolicy::Fast)
                           ? msl::builtin::accuracy::Sqrt.precise
                           : mathNameOf(fn, operand);
  msl::Expr *call = c.call(callee, {arg});
  if (!mathResultNarrows(fn, operand))
    return call;
  return narrowMathResult(c, operand, call);
}

inline msl::Expr *mathExpr(msl::Context &c, MathFn2 fn, msl::Expr *a,
                           msl::Expr *b) {
  return c.call(mathNameOf(fn), {a, b});
}

inline msl::Expr *mathExpr(msl::Context &c, MathFn2 fn, ElemType elem,
                           msl::Expr *a, msl::Expr *b,
                           MathPolicy policy = MathPolicy::Strict) {
  if (fn == MathFn2::Divide && divideNeedsHelper(elem)) {
    if (policy == MathPolicy::Fast)
      return c.binary(msl::BinOp::Div, a, b);
    return c.call(msl::builtin::helper::DivF, {a, b});
  }
  return mathCall(c, mathNameOf(fn), elem, {a, b});
}

inline msl::Expr *mathExpr(msl::Context &c, MathFn3 fn, msl::Expr *a,
                           msl::Expr *b, msl::Expr *d) {
  return c.call(mathNameOf(fn), {a, b, d});
}

// `metal::fma` flushes a subnormal operand or result to zero, so f32 goes
// through the helper that falls back to integer arithmetic there.
inline msl::Expr *mathExpr(msl::Context &c, MathFn3 fn, ElemType elem,
                           msl::Expr *a, msl::Expr *b, msl::Expr *d,
                           bool keepSubnormals = true) {
  if (keepSubnormals && fn == MathFn3::Fma &&
      elem.kind == ElemType::Kind::Float && elem.bits == 32)
    return c.call(msl::builtin::helper::Fma, {a, b, d});
  return mathCall(c, mathNameOf(fn), elem, {a, b, d});
}

// `metal::clamp` drops NaN like min/max do. Under `propagateNan` any NaN in
// `v`, `lo`, or `hi` propagates to the result.
inline msl::Expr *clampExpr(msl::Context &c, MathFn3 fn, ElemType elem,
                            const msl::Str &v, msl::Expr *lo, msl::Expr *hi,
                            bool propagateNan,
                            MathPolicy policy = MathPolicy::Strict) {
  msl::Expr *call =
      mathExpr(c, fn, elem, c.var(v), lo, hi, policy == MathPolicy::Strict);
  if (!math3PropagatesNan(fn, elem, propagateNan))
    return call;
  msl::Expr *anyNan =
      c.binary(msl::BinOp::LOr, isNanExpr(c, c.var(v)),
               c.binary(msl::BinOp::LOr, isNanExpr(c, lo), isNanExpr(c, hi)));
  return c.ternary(
      anyNan,
      c.binary(msl::BinOp::Add, c.binary(msl::BinOp::Add, c.var(v), lo), hi),
      call);
}

} // namespace agpu

#endif // AGPU_EMIT_ELEMENTWISE_H
