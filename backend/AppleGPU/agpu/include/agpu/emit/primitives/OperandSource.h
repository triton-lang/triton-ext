// OperandSource - where a dot operand's fragments are read from.
#ifndef AGPU_EMIT_OPERAND_SOURCE_H
#define AGPU_EMIT_OPERAND_SOURCE_H

#include "agpu/core/Units.h"
#include "agpu/emit/primitives/SlotExpr.h"
#include "agpu/emit/primitives/Stride.h"
#include "agpu/msl/Context.h"
#include "agpu/plan/WarpSlots.h"

namespace agpu {

struct OperandSource {
  // A's fragment index selects a row band (scales by row stride); B's selects
  // a column band (scales by one element).
  enum class FragAxis { Rows, Cols };

  msl::Str buffer; // pool buffer or device pointer
  Stride leadingDim;
  FragAxis fragAxis = FragAxis::Rows;

  // Corner of the addressed window, in elements. Zero for a staged tile.
  int64_t rowOrigin = 0;
  int64_t colOrigin = 0;

  msl::AddrSpace space = msl::AddrSpace::Threadgroup;

  // A masked load's row bound: rows from `rowsLeft` on, counted from the
  // window's first row, read `fill` instead. Empty for an unmasked operand.
  msl::Str rowsLeft;
  // The row a lane past the bound reads instead, counted the same way: the
  // last row in bounds, or the tensor's first row when none is.
  msl::Str lastRow;
  double fill = 0;
  // Every row starts on an even element, so a lane's two adjacent elements
  // load as one pair.
  bool pairAligned = false;
  // True when `rowsLeft`/`lastRow` are 64-bit (`long`), so `laneRow` matches.
  bool wideBound = false;
  // True for a column-major (transposed) device window: element (r, c) sits at
  // `c * leadingDim + r`, loaded via `simdgroup_load(..., ulong2(0), true)`.
  bool transpose = false;

  // Offset along this operand's fragment axis alone: no origins, no K term.
  msl::Expr *axisOffsetOf(msl::Context &c, SlotCoord pos,
                          const msl::Str &warpId) const {
    msl::Expr *frags =
        c.binary(msl::BinOp::Mul, coordOf(c, pos, warpId), c.lit(kSgFragDim));
    const bool strideByLd =
        transpose ? (fragAxis == FragAxis::Cols) : (fragAxis == FragAxis::Rows);
    return strideByLd ? leadingDim.scale(c, frags) : frags;
  }

  // Where fragment `pos` starts: the corner-adjusted offset along both axes.
  // The K term arrives separately, via kOffsetOf.
  msl::Expr *fragOffsetOf(msl::Context &c, SlotCoord pos,
                          const msl::Str &warpId) const {
    msl::Expr *frags =
        c.binary(msl::BinOp::Mul, coordOf(c, pos, warpId), c.lit(kSgFragDim));
    if (transpose) {
      if (fragAxis == FragAxis::Cols)
        return c.binary(msl::BinOp::Add,
                        leadingDim.scale(c, c.binary(msl::BinOp::Add, frags,
                                                     c.lit(colOrigin))),
                        c.lit(rowOrigin));
      return c.binary(msl::BinOp::Add, leadingDim.scale(c, colOrigin),
                      c.binary(msl::BinOp::Add, frags, c.lit(rowOrigin)));
    }
    msl::Expr *off;
    if (fragAxis == FragAxis::Cols)
      off = c.binary(msl::BinOp::Add,
                     c.binary(msl::BinOp::Add, frags, c.lit(colOrigin)),
                     leadingDim.scale(c, rowOrigin));
    else
      off = c.binary(msl::BinOp::Add,
                     leadingDim.scale(
                         c, c.binary(msl::BinOp::Add, frags, c.lit(rowOrigin))),
                     c.lit(colOrigin));
    return off;
  }

  int64_t sliceStride = 0;

  // One element's offset, for a consumer that reads scalars over fragments.
  // `batch` (null for an unbatched dot) selects a slice by `sliceStride`.
  msl::Expr *elemOffsetOf(msl::Context &c, msl::Expr *row, msl::Expr *col,
                          msl::Expr *batch = nullptr) const {
    msl::Expr *r = c.binary(msl::BinOp::Add, row, c.lit(rowOrigin));
    msl::Expr *co = c.binary(msl::BinOp::Add, col, c.lit(colOrigin));
    msl::Expr *off =
        transpose ? c.binary(msl::BinOp::Add, leadingDim.scale(c, co), r)
                  : c.binary(msl::BinOp::Add, leadingDim.scale(c, r), co);
    if (!batch)
      return off;
    return c.binary(msl::BinOp::Add,
                    c.binary(msl::BinOp::Mul, batch, c.lit(sliceStride)), off);
  }

  // The K step's contribution, which moves along the other axis.
  msl::Expr *kOffsetOf(msl::Context &c, msl::Expr *kFrags) const {
    const bool strideByLd =
        transpose ? (fragAxis == FragAxis::Rows) : (fragAxis == FragAxis::Cols);
    return strideByLd ? leadingDim.scale(c, kFrags) : kFrags;
  }
};

} // namespace agpu

#endif // AGPU_EMIT_OPERAND_SOURCE_H
