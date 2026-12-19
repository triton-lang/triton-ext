// EmitReduce.h - a reduction, emitted from its plan. The combine region is
// user TTIR and comes in as a callback.
#ifndef AGPU_EMIT_REDUCE_H
#define AGPU_EMIT_REDUCE_H

#include "agpu/core/Decline.h"
#include "agpu/core/Names.h"
#include "agpu/emit/EmitShuffle.h"
#include "agpu/msl/Builtins.h"
#include "agpu/msl/Context.h"
#include "agpu/plan/Combiner.h"
#include "agpu/plan/ReductionPlan.h"

#include <functional>

namespace agpu {

// Lowers the user's combine region. Takes the block to append to and the two
// operand name lists; returns the result names, or why it could not.
using CombineNames = msl::SmallVec<msl::Str, 4>;
using CombineFn = std::function<Result<CombineNames>(
    msl::Block &, const CombineNames &, const CombineNames &)>;

struct ReduceNames : ScratchNames {
  msl::Str acc = "acc";
  msl::Str peer = "peer";
};

// Metal allows threadgroup declarations only in a kernel, so the pool declares
// the scratch and this file only addresses into it.

// The first slot belonging to `warp`.
inline msl::Expr *anchorExpr(msl::Context &c, const ScratchLayout &slots,
                             msl::Expr *warp) {
  return c.binary(msl::BinOp::Mul, warp, c.lit(slots.warpStride()));
}

inline msl::Expr *slotExpr(msl::Context &c, const ScratchLayout &slots,
                           msl::Expr *warp, const msl::Str &lane,
                           int groupIdx = 0) {
  msl::Expr *e =
      slots.uniformLanes
          ? warp
          : c.binary(msl::BinOp::Add, anchorExpr(c, slots, warp), c.var(lane));
  if (const int64_t base = slots.groupBase(groupIdx))
    e = c.binary(msl::BinOp::Add, e, c.lit(base));
  return e;
}

inline msl::Expr *shuffleXor(msl::Context &c, const msl::Str &v, int64_t mask,
                             ElemType elem = i32()) {
  return shuffleOf(c, msl::builtin::simd::ShuffleXor, elem, v,
                   c.lit(mask, msl::Context::u32()));
}

// Fold the registers one thread owns, in order. No lane crossing.
inline Result<CombineNames>
emitLocalFold(msl::Context &c, msl::Block &body, const ReductionPlan &plan,
              const ReductionGroup &g,
              const msl::SmallVec<msl::SmallVec<msl::Str, 8>, 4> &srcNames,
              const ReduceNames &nm, int groupIdx, const CombineFn &combine) {
  using R = Result<CombineNames>;
  const int nOp = (int)srcNames.size();
  CombineNames accs;
  for (int k = 0; k < nOp; ++k) {
    const msl::Str a =
        nm.acc + std::to_string(groupIdx) + "_" + std::to_string(k);
    body.push_back(c.declStmt(mslTypeOf(plan.elemAt(k)), a,
                              c.var(srcNames[k][g.sourceRegs[0]])));
    accs.push_back(a);
  }
  for (std::size_t i = 1; i < g.sourceRegs.size(); ++i) {
    CombineNames rhs;
    for (int k = 0; k < nOp; ++k)
      rhs.push_back(srcNames[k][g.sourceRegs[i]]);
    const Result<CombineNames> out = combine(body, accs, rhs);
    if (!out.ok())
      return R::no(out.why);
    for (int k = 0; k < nOp; ++k)
      body.push_back(c.assign(c.var(accs[k]), c.var(out.value[k])));
  }
  return R::of(accs);
}

// One hardware simd_* fold (with keyed integer min/max for f32/bf16 so
// subnormals and -0.0f survive intact).
inline void emitSimdFold(msl::Context &c, msl::Block &body,
                         const ReductionPlan &plan, const msl::Str &varName,
                         const char *fn) {
  // One node per use: value numbering would rename a shared target as a read.
  const auto acc = [&] { return c.var(varName); };
  if (!plan.laneFoldsKeys(plan.scratch.warpSize)) {
    if (plan.elemAt(0) == bf16()) {
      msl::Expr *folded = c.call(fn, {c.cast(msl::Context::f32(), acc())});
      body.push_back(
          c.assign(acc(), c.call(msl::builtin::helper::RtneBfloat, {folded})));
      return;
    }
    body.push_back(c.assign(acc(), c.call(fn, {acc()})));
    return;
  }
  // A NaN lane's key decodes to NaN and loses unless every lane is NaN.
  // Subtract the sign bit so -0.0f maps to -1 while +0.0f stays 0, preserving
  // -0.0f on all-negative-zero reductions with a single F32Key call.
  // bfloat widens once to float and narrows back via __agpu_rtne_bfloat.
  const bool max = plan.combiner == Combiner::MaxF;
  const bool isBf16 = plan.elemAt(0) == bf16();
  const msl::Type u32 = msl::Context::u32();
  const msl::Str fName = varName + "_f";
  if (isBf16)
    body.push_back(c.declStmt(msl::Context::f32(), fName,
                              c.cast(msl::Context::f32(), acc())));
  const auto fVal = [&] { return isBf16 ? c.var(fName) : acc(); };
  msl::Expr *signBit =
      c.cast(msl::Context::i32(),
             c.binary(msl::BinOp::Shr, c.bitcast(u32, fVal()), c.lit(31, u32)));
  msl::Expr *orderedKey = c.binary(
      msl::BinOp::Sub, c.call(msl::builtin::helper::F32Key, {fVal()}), signBit);
  msl::Expr *key =
      c.ternary(c.call(msl::builtin::math::Isnan, {fVal()}),
                c.lit(max ? (-0x7fffffff - 1) : 0x7fffffff), orderedKey);
  msl::Expr *folded =
      c.call(msl::builtin::helper::F32Unkey, {c.call(fn, {key})});
  if (isBf16)
    folded = c.call(msl::builtin::helper::RtneBfloat, {folded});
  body.push_back(c.assign(acc(), folded));
}

// The lane phase: one XOR shuffle per planned step, high bit first.
inline Decision emitLaneSteps(msl::Context &c, msl::Block &body,
                              const ReductionPlan &plan, CombineNames &accs,
                              const ReduceNames &nm, int groupIdx,
                              const CombineFn &combine) {
  const int nOp = (int)accs.size();
  if (const char *fn = plan.laneIntrinsic(plan.scratch.warpSize)) {
    emitSimdFold(c, body, plan, accs[0], fn);
    return Decision::emitted();
  }
  for (std::size_t si = 0; si < plan.laneSteps.size(); ++si) {
    const ReduceStep &st = plan.laneSteps[si];
    CombineNames peers;
    for (int k = 0; k < nOp; ++k) {
      const msl::Str p = nm.peer + std::to_string(groupIdx) + "_" +
                         std::to_string(si) + "_" + std::to_string(k);
      body.push_back(
          c.declStmt(mslTypeOf(plan.elemAt(k)), p,
                     shuffleXor(c, accs[k], st.xorOffset, plan.elemAt(k))));
      peers.push_back(p);
    }
    const Result<CombineNames> out = combine(body, accs, peers);
    if (!out.ok())
      return out.why;
    for (int k = 0; k < nOp; ++k)
      body.push_back(c.assign(c.var(accs[k]), c.var(out.value[k])));
  }
  return Decision::emitted();
}

inline msl::Expr *simdPadIdentityExpr(msl::Context &c, Combiner fn,
                                      ElemType e) {
  switch (simdPadIdentityOf(fn)) {
  case SimdPadIdentity::NegZeroF:
    return c.litF(-0.0, mslTypeOf(e));
  case SimdPadIdentity::OneF:
    return c.litF(1.0, mslTypeOf(e));
  case SimdPadIdentity::OneI:
    return c.lit(1, mslTypeOf(e));
  case SimdPadIdentity::Zero:
    break;
  }
  return c.lit(0, mslTypeOf(e));
}

// The cross-warp phase for every survivor group at once: each group publishes
// to its own slot range, one barrier, then each warp combines its own subset,
// anchored on its id. Groups of one reduction are independent, so they share
// the opening and closing barriers.
inline Decision emitWarpSteps(msl::Context &c, msl::Block &body,
                              const ReductionPlan &plan, int64_t numWarps,
                              std::vector<CombineNames> &groupAccs,
                              const ReduceNames &nm, const CombineFn &combine) {
  if (!plan.crossWarp() || groupAccs.empty())
    return Decision::emitted();
  const int nOp = (int)groupAccs[0].size();
  const ScratchLayout &slots = plan.scratch;

  // Every warp publishes, including those outside this reduction's subset, so
  // the reservation is numWarps slots per group (or numWarps * 32 when lanes
  // differ).
  body.push_back(c.barrier());
  {
    msl::Block pub;
    msl::Block &pubInto = slots.uniformLanes ? pub : body;
    for (std::size_t gi = 0; gi < groupAccs.size(); ++gi)
      for (int k = 0; k < nOp; ++k) {
        msl::Expr *idx =
            slotExpr(c, slots, c.var(nm.warpId), nm.laneId, (int)gi);
        pubInto.push_back(
            c.assign(c.subscript(c.var(nm.scratch[(std::size_t)k]), idx),
                     c.var(groupAccs[gi][k])));
      }
    if (slots.uniformLanes)
      c.guardedInto(body, c.binary(msl::BinOp::Eq, c.var(nm.laneId), c.lit(0)),
                    std::move(pub));
  }
  body.push_back(c.barrier());

  const char *warpSimdFn = nOp == 1 ? plan.warpIntrinsic() : nullptr;

  for (std::size_t gi = 0; gi < groupAccs.size(); ++gi) {
    // The executing warp's subset anchor: `(warp & ~warpMask) * 32 + lane`.
    // warpSubset holds XOR offsets, so reads are relative to this anchor.
    msl::Expr *base =
        slotExpr(c, slots,
                 c.binary(msl::BinOp::And, c.var(nm.warpId),
                          c.lit((int64_t)plan.anchorMask(numWarps))),
                 nm.laneId, (int)gi);

    if (warpSimdFn) {
      const int64_t wCount = (int64_t)plan.warpSubset.size();
      const ElemType e = plan.elemAt(0);
      const msl::Str w = nm.acc + "w" + std::to_string(gi) + "_0";
      msl::Expr *init = nullptr;
      if (wCount == slots.warpSize) {
        init = c.subscript(c.var(nm.scratch[0]),
                           c.binary(msl::BinOp::Add, base, c.var(nm.laneId)));
      } else if (combinerIsIdempotent(plan.combiner)) {
        msl::Expr *off =
            c.ternary(c.binary(msl::BinOp::Lt, c.var(nm.laneId), c.lit(wCount)),
                      c.var(nm.laneId), c.lit(0));
        init = c.subscript(c.var(nm.scratch[0]),
                           c.binary(msl::BinOp::Add, base, off));
      } else {
        msl::Expr *ident = simdPadIdentityExpr(c, plan.combiner, e);
        init = c.ternary(
            c.binary(msl::BinOp::Lt, c.var(nm.laneId), c.lit(wCount)),
            c.subscript(c.var(nm.scratch[0]),
                        c.binary(msl::BinOp::Add, base, c.var(nm.laneId))),
            ident);
      }
      body.push_back(c.declStmt(mslTypeOf(e), w, init));
      emitSimdFold(c, body, plan, w, warpSimdFn);
      groupAccs[gi] = {w};
      continue;
    }

    // Re-seed from the anchor slot; for a non-anchor warp that is not `accs`.
    CombineNames wacc;
    for (int k = 0; k < nOp; ++k) {
      const msl::Str w =
          nm.acc + "w" + std::to_string(gi) + "_" + std::to_string(k);
      body.push_back(
          c.declStmt(mslTypeOf(plan.elemAt(k)), w,
                     c.subscript(c.var(nm.scratch[(std::size_t)k]), base)));
      wacc.push_back(w);
    }

    for (std::size_t wi = 1; wi < plan.warpSubset.size(); ++wi) {
      CombineNames peers;
      for (int k = 0; k < nOp; ++k) {
        const msl::Str p = nm.peer + "w" + std::to_string(gi) + "_" +
                           std::to_string(wi) + "_" + std::to_string(k);
        msl::Expr *idx =
            c.binary(msl::BinOp::Add, base,
                     c.lit(slots.anchorSlots(plan.warpSubset[wi])));
        body.push_back(
            c.declStmt(mslTypeOf(plan.elemAt(k)), p,
                       c.subscript(c.var(nm.scratch[(std::size_t)k]), idx)));
        peers.push_back(p);
      }
      const Result<CombineNames> out = combine(body, wacc, peers);
      if (!out.ok())
        return out.why;
      for (int k = 0; k < nOp; ++k)
        body.push_back(c.assign(c.var(wacc[k]), c.var(out.value[k])));
    }
    groupAccs[gi] = wacc;
  }

  // Closes the scratch epoch: the pool overlays this scratch with other
  // regions, so a later write there must not overtake these reads.
  body.push_back(c.barrier());
  return Decision::emitted();
}

using ReduceResults = std::vector<CombineNames>;

// A whole reduction: for each survivor group, fold locally, then across lanes;
// then all groups across warps. Returns the accumulator names per group, in
// plan order.
inline Result<ReduceResults>
emitReduce(msl::Context &c, msl::Block &body, const ReductionPlan &plan,
           int64_t numWarps,
           const msl::SmallVec<msl::SmallVec<msl::Str, 8>, 4> &srcNames,
           const ReduceNames &nm, const CombineFn &combine) {
  using R = Result<ReduceResults>;
  const auto refused = [] {
    return R::no(Decision::declined(
        "emitReduce", "the emitter refused the plan it was given"));
  };
  if (srcNames.empty() || !plan.operandsShareLayout())
    return refused();
  for (std::size_t k = 1; k < srcNames.size(); ++k)
    if (srcNames[k].size() != srcNames[0].size())
      return refused();

  if (plan.crossWarp() && (int)nm.scratch.size() < (int)srcNames.size())
    return refused();

  ReduceResults results;
  for (int gi = 0; gi < plan.groupCount(); ++gi) {
    const ReductionGroup &g = plan.groups[gi];
    Result<CombineNames> accs =
        emitLocalFold(c, body, plan, g, srcNames, nm, gi, combine);
    if (!accs.ok())
      return R::no(accs.why);
    if (const Decision d =
            emitLaneSteps(c, body, plan, accs.value, nm, gi, combine);
        !d.ok())
      return R::no(d);
    results.push_back(accs.value);
  }
  if (const Decision d =
          emitWarpSteps(c, body, plan, numWarps, results, nm, combine);
      !d.ok())
    return R::no(d);
  return R::of(std::move(results));
}

} // namespace agpu

#endif // AGPU_EMIT_REDUCE_H
