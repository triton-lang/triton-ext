// EmitShuffle.h - a layout conversion that stays inside the warp.
#ifndef AGPU_EMIT_SHUFFLE_H
#define AGPU_EMIT_SHUFFLE_H

#include "agpu/core/Names.h"
#include "agpu/msl/Builtins.h"
#include "agpu/msl/Context.h"
#include "agpu/plan/Elementwise.h"
#include "agpu/plan/ShufflePlan.h"
#include "agpu/plan/ShuffleType.h"

namespace agpu {

// `simd_shuffle` and friends take only 32-bit scalars and vectors of them; a
// `long`, `bool` or `half` is a compile error at the call, so the value
// travels bitcast to an accepted type and back. A `fill` value, for the
// `_and_fill_` variants, travels the same way; `modulo` follows `arg`.
inline msl::Expr *shuffleOf(msl::Context &c, const char *builtin, ElemType elem,
                            const msl::Str &v, msl::Expr *arg,
                            msl::Expr *fill = nullptr,
                            msl::Expr *modulo = nullptr) {
  const msl::Scalar s = mslTypeOf(elem).scalarKind();
  const auto call = [&](auto wrap) {
    msl::SmallVec<msl::Expr *, 4> args{wrap(c.var(v))};
    if (fill)
      args.push_back(wrap(fill));
    args.push_back(arg);
    if (modulo)
      args.push_back(modulo);
    return c.call(builtin, std::move(args));
  };

  switch (shuffleFormOf(s)) {
  case ShuffleForm::SplitU32Pair:
    return c.bitcast(msl::Type::scalar(s), call([&](msl::Expr *x) {
                       return c.bitcast(msl::Type::vector(msl::Scalar::U32, 2),
                                        x);
                     }));
  case ShuffleForm::BoolAsU8:
    return c.cast(msl::Type::scalar(s), call([&](msl::Expr *x) {
                    return c.cast(msl::Type::scalar(msl::Scalar::U8), x);
                  }));
  case ShuffleForm::NarrowAsBits:
    return c.bitcast(msl::Type::scalar(s), call([&](msl::Expr *x) {
                       return c.bitcast(msl::Type::scalar(shuffleBitsOf(s)), x);
                     }));
  case ShuffleForm::Direct:
    break;
  }
  return call([](msl::Expr *x) { return x; });
}

struct ShuffleNames : ThreadNames {
  msl::Str srcLane = "sl";
  msl::Str table = "lanetab";
};

// Linear permutations become an XOR chain over the set bits of the lane id;
// anything else needs a lookup table, since there is no closed form.
inline msl::Expr *srcLaneExprFor(msl::Context &c, const ShufflePerm &sp,
                                 const msl::Str &tableName,
                                 const msl::Str &laneId) {
  if (!sp.linear)
    return c.subscript(c.var(tableName), c.var(laneId));

  msl::Expr *acc = sp.offset ? c.lit((int64_t)sp.offset) : nullptr;

  bool identityBasis = sp.basis.size() > 0;
  for (std::size_t b = 0; b < sp.basis.size(); ++b)
    identityBasis = identityBasis && sp.basis[b] == (int32_t)(1u << b);
  if (identityBasis)
    return acc ? c.binary(msl::BinOp::Xor, c.var(laneId), acc)
               : (msl::Expr *)c.var(laneId);

  for (std::size_t b = 0; b < sp.basis.size(); ++b) {
    if (sp.basis[b] == 0)
      continue;
    msl::Expr *bit = c.binary(
        msl::BinOp::And,
        c.binary(msl::BinOp::Shr, c.var(laneId), c.lit((int64_t)b)), c.lit(1));
    msl::Expr *term =
        c.binary(msl::BinOp::Mul, bit, c.lit((int64_t)sp.basis[b]));
    acc = acc ? c.binary(msl::BinOp::Xor, acc, term) : term;
  }
  return acc ? acc : c.lit(0);
}

inline msl::Expr *srcLaneExpr(msl::Context &c, const ShufflePlan &p,
                              const ShuffleNames &nm) {
  if (p.perms.empty())
    return c.var(nm.laneId);
  return srcLaneExprFor(c, p.perms.front(), nm.table, nm.laneId);
}

// Returns the names holding the result. A pure rebind returns the source names
// unchanged and emits nothing.
inline msl::SmallVec<msl::Str, 8>
emitShuffle(msl::Context &c, msl::Block &body, const ShufflePlan &p,
            const msl::SmallVec<msl::Str, 8> &srcNames,
            const msl::SmallVec<msl::Str, 8> &dstNames, ElemType elem,
            const ShuffleNames &nm) {
  msl::SmallVec<msl::Str, 8> out;
  if (!p.usable())
    return out;

  if (p.isRebind()) {
    for (const ShuffleStep &s : p.steps)
      out.push_back(srcNames[s.srcReg]);
    return out;
  }

  // One lane index (and table, if non-linear) per unique permutation.
  std::vector<msl::Str> laneVars;
  laneVars.reserve(p.perms.size());
  for (std::size_t pi = 0; pi < p.perms.size(); ++pi) {
    const ShufflePerm &sp = p.perms[pi];
    const msl::Str suffix = pi == 0 ? msl::Str() : "_" + std::to_string(pi);
    const msl::Str tabName = nm.table + suffix;
    const msl::Str slName = nm.srcLane + suffix;
    if (!sp.linear) {
      msl::SmallVec<msl::Expr *, 4> lanes;
      for (int32_t l : sp.lanes)
        lanes.push_back(c.lit((int64_t)l));
      body.push_back(
          c.arrayDecl(msl::Context::i32(), tabName, std::move(lanes)));
    }
    body.push_back(c.declStmt(msl::Context::i32(), slName,
                              srcLaneExprFor(c, sp, tabName, nm.laneId)));
    laneVars.push_back(slName);
  }

  for (std::size_t r = 0; r < p.steps.size(); ++r) {
    const ShuffleStep &s = p.steps[r];
    if (s.identity()) {
      out.push_back(srcNames[s.srcReg]);
      continue;
    }
    const int pi = s.permIndex >= 0 ? s.permIndex : 0;
    body.push_back(c.declStmt(mslTypeOf(elem), dstNames[r],
                              shuffleOf(c, msl::builtin::simd::Shuffle, elem,
                                        srcNames[s.srcReg],
                                        c.var(laneVars[(std::size_t)pi]))));
    out.push_back(dstNames[r]);
  }
  return out;
}
} // namespace agpu

#endif // AGPU_EMIT_SHUFFLE_H
