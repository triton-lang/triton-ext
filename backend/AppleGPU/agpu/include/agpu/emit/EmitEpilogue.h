// EmitEpilogue.h - the elementwise region folded into a dot.
//
// A chain of elementwise operations applied to the accumulator:
// `(acc * alpha + bias)`, `exp(acc)`. Folded into the fragment loop, so the
// values never round-trip through the pool.
#ifndef AGPU_EMIT_EPILOGUE_H
#define AGPU_EMIT_EPILOGUE_H

#include "agpu/emit/EmitElementwise.h"
#include "agpu/plan/EpilogueOps.h"

namespace agpu {

// One epilogue step: an operation name and its right operand if it has one.
struct EpilogueStep {
  std::string_view op;
  // The second operand, for a binary step; null for a unary one. Arity comes
  // from the table.
  msl::Expr *rhs = nullptr;
};

// The accumulator is fp32 until a step rounds it to the tensor's element, so
// the caller states what it holds. Max and Min are calls, spelled by
// epilogueExpr through MathFn2.
inline msl::BinOp epilogueOperator(EpilogueBinOp op) {
  switch (op) {
  case EpilogueBinOp::Sub:
    return msl::BinOp::Sub;
  case EpilogueBinOp::Mul:
    return msl::BinOp::Mul;
  case EpilogueBinOp::Div:
    return msl::BinOp::Div;
  default:
    break;
  }
  return msl::BinOp::Add;
}

// Typed epilogue step renderer: no string table lookups during emission.
inline msl::Expr *epilogueExpr(msl::Context &c, EpilogueOp op, msl::Expr *rhs,
                               msl::Expr *acc, ElemType elem = f32(),
                               MathPolicy policy = MathPolicy::Strict) {
  if (!acc || !op.valid())
    return nullptr;

  if (op.isBinary()) {
    if (!rhs)
      return nullptr;
    switch (op.bin) {
    case EpilogueBinOp::PreciseDiv:
      return mathExpr(c, MathFn2::Divide, elem, acc, rhs, MathPolicy::Strict);
    case EpilogueBinOp::Div:
      return mathExpr(c, MathFn2::Divide, elem, acc, rhs, policy);
    case EpilogueBinOp::Max:
    case EpilogueBinOp::MaxPropagate:
      return minMaxExprOf(c, MathFn2::Max, elem, acc, rhs,
                          op.bin == EpilogueBinOp::MaxPropagate, policy);
    case EpilogueBinOp::Min:
    case EpilogueBinOp::MinPropagate:
      return minMaxExprOf(c, MathFn2::Min, elem, acc, rhs,
                          op.bin == EpilogueBinOp::MinPropagate, policy);
    default:
      break;
    }
    return c.binary(epilogueOperator(op.bin), acc, rhs);
  }

  return mathExpr(c, op.unary, elem, acc, policy);
}

// One step applied to `acc`, or null when the op is not an epilogue op.
inline msl::Expr *epilogueExpr(msl::Context &c, const EpilogueStep &step,
                               msl::Expr *acc, ElemType elem = f32(),
                               MathPolicy policy = MathPolicy::Strict) {
  return epilogueExpr(c, epilogueOpOf(step.op), step.rhs, acc, elem, policy);
}

} // namespace agpu

#endif // AGPU_EMIT_EPILOGUE_H
