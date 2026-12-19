// FragLane - which element of a simdgroup 8x8 fragment a lane holds.
//
// `simdgroup_float8x8::thread_elements()` exposes two scalars per lane, at a
// fixed lane -> (row, column) mapping the toolchain does not document.
// Measured on Apple silicon; same for `simdgroup_half8x8` and
// `simdgroup_bfloat8x8`:
//
//   row(lane)    = ((lane >> 1) & 3) | (((lane >> 4) & 1) << 2)
//   col(lane, i) = ((lane & 1) << 1) | (((lane >> 3) & 1) << 2) | i
#ifndef AGPU_EMIT_FRAG_LANE_H
#define AGPU_EMIT_FRAG_LANE_H

#include "agpu/core/Units.h"
#include "agpu/msl/Context.h"

#include <cstdint>

namespace agpu {

// Build a compact bit-extract/shift expression directly from `Units.h`'s
// 5-bit simdgroup lane basis (`kFragLaneRowBasis` / `kFragLaneColBasis`),
// coalescing adjacent contiguous bits so `((lane >> 1) & 3)` stays one mask.
inline msl::Expr *fragLaneAxisExpr(msl::Context &c, const msl::Str &laneId,
                                   const int32_t (&basis)[5]) {
  msl::Expr *acc = nullptr;
  for (int b = 0; b < 5;) {
    const int32_t v = basis[b];
    if (v == 0) {
      ++b;
      continue;
    }
    int shift = 0;
    while ((v >> shift) > 1)
      ++shift;
    int width = 1;
    while (b + width < 5 && basis[b + width] == (v << width))
      ++width;
    msl::Expr *shifted = b ? c.binary(msl::BinOp::Shr, c.var(laneId), c.lit(b))
                           : static_cast<msl::Expr *>(c.var(laneId));
    msl::Expr *bits =
        c.binary(msl::BinOp::And, shifted, c.lit((int64_t(1) << width) - 1));
    msl::Expr *term =
        shift ? c.binary(msl::BinOp::Shl, bits, c.lit(shift)) : bits;
    acc = acc ? c.binary(msl::BinOp::Or, acc, term) : term;
    b += width;
  }
  return acc ? acc : c.lit(0);
}

inline msl::Expr *fragLaneRowExpr(msl::Context &c, const msl::Str &laneId) {
  return fragLaneAxisExpr(c, laneId, kFragLaneRowBasis);
}

inline msl::Expr *fragLaneColExpr(msl::Context &c, const msl::Str &laneId,
                                  int64_t elem) {
  msl::Expr *base = fragLaneAxisExpr(c, laneId, kFragLaneColBasis);
  return elem ? c.binary(msl::BinOp::Or, base, c.lit(elem * kFragElemBit))
              : base;
}

inline msl::Expr *fragElemExpr(msl::Context &c, const msl::Str &frag,
                               int64_t elem) {
  return c.subscript(c.member(c.var(frag), "thread_elements()"), c.lit(elem));
}

} // namespace agpu

#endif // AGPU_EMIT_FRAG_LANE_H
