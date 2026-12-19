// AgpuDeviceTile - recognising a tile already laid out in device memory, so a
// dot can read its fragments in place and skip the staging pass through
// threadgroup memory. Anything unproven is declined.
#ifndef AGPU_BRIDGE_DEVICE_TILE_H
#define AGPU_BRIDGE_DEVICE_TILE_H

#include "mlir/IR/Value.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::applegpu::bridge {

// One axis of a proven mask: `coord < limit`, the limit a runtime scalar or
// a compile-time number. `present` false means the axis was never masked,
// distinct from a bound of zero, which is an empty window.
struct AxisBound {
  Value limit;
  int64_t constant = 0;
  bool present = false;

  bool operator==(const AxisBound &o) const {
    return present == o.present && limit == o.limit && constant == o.constant;
  }
};

// A tile the MMA can read where it lies: a base pointer and a row stride.
struct DeviceTile {
  Value base;      // the tensor's base pointer, a scalar !tt.ptr
  Value rowStride; // elements between consecutive rows, an integer scalar

  // The stride when it is a compile-time number.
  // `rowStride` null with this nonzero is that case; both empty is a window
  // with no row half at all (`DrainAddend::broadcastRow`).
  int64_t rowStrideK = 0;

  // A modulus wrapped around the row start (e.g. `rm % M`), admitted only
  // under the op's own `tt.contiguity` (see `windowIota`). Constant or runtime.
  // Zero & null: no modulo.
  int64_t rowStartMod = 0;
  Value rowStartModVal;

  // Offsets uniform across the whole tile, summed into the base (e.g. a
  // batched+headed kernel's `b * stride_b + h * stride_h`).
  llvm::SmallVector<Value, 4> baseOffsets;

  // The window's first row and column, integer scalars, or null for zero.
  // Row-major: `base + sum(baseOffsets) + rowStart * rowStride + colStart`.
  // Transposed: `base + sum(baseOffsets) + colStart * rowStride + rowStart`.
  Value rowStart;
  Value colStart;

  // True when column is the strided axis and row has stride 1 (e.g. A.T @ B).
  bool transposed = false;
  // True when `arith.extsi` widened the window's index to 64-bit.
  bool wideIndex = false;

  // A masked load's row bound on the window's rows, and what the rows past it
  // read. A dot operand only; a window proof never sets it.
  AxisBound rowBound;
  double fill = 0;
};

// The device tile behind a dot operand: a row-major window matching
// `simdgroup_load(f, p, stride)`'s addressing, or a load of one masked by a
// bound on its rows alone with a constant fill (or none). Null `base` for
// anything else.
DeviceTile deviceTileOf(Value operand);

// The shared buffer behind a dot operand, when the operand is a
// `ttg.local_load` of it in the dot's block with no shared-memory write in
// between, and the buffer is laid out as a staged operand is: a row-major,
// unswizzled, unpadded 2-D view of the operand's own shape and element, with
// an even pitch and origin. Null for anything else.
Value sharedTileOf(Operation *dot, Value operand);

// The same proof on a tensor of pointers: what a `tt.store` writes through.
DeviceTile deviceWindowOf(Value ptrTensor);

// A mask reduced to per-axis bounds on the window's own coordinates. `ok`
// requires every conjunct be a bound on one of the window's axes, with the
// compared index provably `start + iota` for that axis's own start.
struct WindowBounds {
  AxisBound row, col;

  // A ragged axis can instead be clamped at its origin: `min(start, limit -
  // extent)` shifts the edge tile onto the last full window so the mask is
  // provably true. Overlap columns are stored twice with identical values.
  struct Clamp {
    Value start;
    int64_t to = 0;
  };
  llvm::SmallVector<Clamp, 2> clamps;

  // A non-ragged tile-aligned bound (`start` a multiple of `extent`, `limit` a
  // positive multiple of `extent`): every element in the tile is either all-in
  // or all-out, so one tile-wide `start < limit` guard suffices without
  // per-element predication or unsafe OOB stores on over-launched grids.
  struct UniformBound {
    Value start;
    int64_t limit = 0;

    bool operator==(const UniformBound &o) const {
      return start == o.start && limit == o.limit;
    }
  };
  llvm::SmallVector<UniformBound, 2> uniformBounds;

  // A conjunct uniform across the tile. It bounds no axis: the drain spells
  // it as one guard around the whole drain.
  Value uniform;

  bool ok = false;
};

// The bounds behind `mask`, for a `rows x cols` tile addressed through
// `window`.
WindowBounds windowBoundsOf(Value mask, const DeviceTile &window, int64_t rows,
                            int64_t cols);

// The device window behind a drain-folded operand: a `tt.load` reading a full
// window at `at`'s own coordinates, or a broadcast row or column. A mask on
// the load does not decline here; the caller must prove it against the same
// bounds as the store's.
struct DrainAddend {
  enum class Form { None, Tile, Row, Col };
  Form form = Form::None;
  triton::LoadOp load;
  DeviceTile window;

  bool ok() const { return form != Form::None; }
};

DrainAddend drainAddendOf(Value v, const DeviceTile &at);

// The scalar every element of `v` holds, looking through layout changes and
// broadcasts: a `tt.splat`'s source. Null when `v` is not a splat.
Value splatScalarOf(Value v);

// The number every element of `v` holds, for a dense splat constant.
bool splatConstantOf(Value v, double &out);

// The same value with any `convert_layout` stripped: a convert changes neither
// where an element lives in device memory nor which element an index names.
Value throughLayoutChange(Value v);

// Whether every use of `v` is a `tt.dot` operand, which never needs its layout
// established. Dead-code analysis cannot remove the unused convert afterwards,
// since its scatter writes a threadgroup buffer.
bool usedOnlyByDot(Value v);

} // namespace mlir::triton::applegpu::bridge

#endif // AGPU_BRIDGE_DEVICE_TILE_H
