// EmitElection - the test that picks one thread out of a redundant set.
//
// Where a layout bit does not move the address, threads differing only in it
// address the same location and an atomic must be applied once.
// `plan::electFor` picks the thread; this spells the test.
#ifndef AGPU_EMIT_ELECTION_H
#define AGPU_EMIT_ELECTION_H

#include "agpu/core/Names.h"
#include "agpu/msl/Builtins.h"
#include "agpu/msl/Context.h"
#include "agpu/plan/AtomicPlan.h"

namespace agpu {

// The condition under which this thread performs the access, or null when
// every thread does.
inline msl::Expr *electionExpr(msl::Context &c, const ThreadElection &e,
                               const ThreadNames &nm) {
  if (e.firstThreadOnly)
    // `.x`: `tid` is the uint3 the ABI declares.
    return c.binary(msl::BinOp::Eq,
                    c.member(c.var(nm.threadId), msl::builtin::comp::X),
                    c.lit(0));

  msl::Expr *cond = nullptr;
  auto freeIsZero = [&](const msl::Str &name, unsigned mask) {
    return c.binary(
        msl::BinOp::Eq,
        c.binary(msl::BinOp::And, c.var(name), c.lit((int64_t)mask)), c.lit(0));
  };
  if (e.needsLaneTest)
    cond = freeIsZero(nm.laneId, e.laneMask);
  if (e.needsWarpTest) {
    msl::Expr *w = freeIsZero(nm.warpId, e.warpMask);
    cond = cond ? c.binary(msl::BinOp::LAnd, cond, w) : w;
  }
  return cond;
}

// Broadcasts `varName` from the elected lane (free lane bits cleared) to all
// lanes in the warp via `simd_shuffle`, bitcasting `bf16` through `ushort`.
inline void emitLaneBroadcast(msl::Context &c, msl::Block &body,
                              const ThreadElection &e, const msl::Str &varName,
                              bool isBf16, const ThreadNames &nm) {
  msl::Expr *srcLane =
      c.binary(msl::BinOp::And, c.var(nm.laneId),
               c.litHex(static_cast<int64_t>(~e.laneMask & 0x1fu)));
  if (isBf16) {
    msl::Expr *bits =
        c.bitcast(msl::Type::scalar(msl::Scalar::U16), c.var(varName));
    msl::Expr *shuf = c.call(msl::builtin::simd::Shuffle, {bits, srcLane});
    body.push_back(c.assign(
        c.var(varName), c.bitcast(msl::Type::scalar(msl::Scalar::BF16), shuf)));
  } else {
    body.push_back(c.assign(c.var(varName), c.call(msl::builtin::simd::Shuffle,
                                                   {c.var(varName), srcLane})));
  }
}

// Per-owner scratch slot index for a warp-crossing election: 0 when one thread
// serves the whole threadgroup, else `ownerWarp * kWarpSize + ownerLane`.
inline msl::Expr *electedOwnerSlotIndex(msl::Context &c,
                                        const ThreadElection &e,
                                        const ThreadNames &nm) {
  if (e.firstThreadOnly)
    return c.lit(0);
  const msl::Type u32 = msl::Context::u32();
  msl::Expr *ownerWarp =
      e.warpMask ? c.binary(msl::BinOp::And, c.cast(u32, c.var(nm.warpId)),
                            c.litHex(static_cast<int64_t>(~e.warpMask)))
                 : c.cast(u32, c.var(nm.warpId));
  msl::Expr *ownerLane =
      e.laneMask ? c.binary(msl::BinOp::And, c.cast(u32, c.var(nm.laneId)),
                            c.litHex(static_cast<int64_t>(~e.laneMask & 0x1fu)))
                 : c.cast(u32, c.var(nm.laneId));
  return c.binary(msl::BinOp::Add,
                  c.binary(msl::BinOp::Mul, ownerWarp, c.lit(kWarpSize, u32)),
                  ownerLane);
}

// Publishes `varName` from elected threads into `scratch[slot]` and broadcasts
// back to every thread, bracketed by pool-epoch threadgroup barriers.
inline void emitElectedScratchBroadcast(msl::Context &c, msl::Block &body,
                                        const ThreadElection &e,
                                        const msl::Str &scratchName,
                                        const msl::Str &varName,
                                        const ThreadNames &nm) {
  msl::Expr *slot =
      c.subscript(c.var(scratchName), electedOwnerSlotIndex(c, e, nm));
  body.push_back(c.barrier());
  msl::Block publish;
  publish.push_back(c.assign(slot, c.var(varName)));
  c.guardedInto(body, electionExpr(c, e, nm), std::move(publish));
  body.push_back(c.barrier());
  body.push_back(c.assign(c.var(varName), slot));
  // Closes the scratch epoch so later pool-overlaid writes cannot overtake
  // this read.
  body.push_back(c.barrier());
}

} // namespace agpu

#endif // AGPU_EMIT_ELECTION_H
