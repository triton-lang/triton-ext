// EmitElection.h - picks one writer among threads sharing an address.
#ifndef AGPU_EMIT_ELECTION_H
#define AGPU_EMIT_ELECTION_H

#include "agpu/core/Names.h"
#include "agpu/msl/Builtins.h"
#include "agpu/msl/Context.h"

namespace agpu {

// Masks of the lane and warp bits that do not move the address.
struct AddressSpread {
  unsigned laneFree = 0;
  unsigned warpFree = 0;
  bool scalar = false; // all threads share one address

  bool shared() const { return scalar || laneFree || warpFree; }
};

// Null when every thread has its own address.
inline msl::Expr *electionExpr(msl::Context &c, const AddressSpread &s,
                               const ThreadNames &nm = {}) {
  using msl::BinOp;
  if (s.scalar)
    return c.binary(BinOp::Eq,
                    c.member(c.var(nm.threadId), msl::builtin::comp::X),
                    c.lit(0));

  auto isZero = [&](const msl::Str &id, unsigned free) -> msl::Expr * {
    if (!free)
      return nullptr;
    return c.binary(BinOp::Eq, c.binary(BinOp::And, c.var(id), c.lit(free)),
                    c.lit(0));
  };
  return c.allOf(isZero(nm.laneId, s.laneFree), isZero(nm.warpId, s.warpFree));
}

} // namespace agpu

#endif // AGPU_EMIT_ELECTION_H
