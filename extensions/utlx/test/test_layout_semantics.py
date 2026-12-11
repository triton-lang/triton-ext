"""Explicit register layouts through ordinary Triton ops."""

import re

import pytest
import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.runtime.jit import constexpr_function

from conftest import DEVICE, is_hip

pytestmark = pytest.mark.skipif(not is_hip(), reason="Requires AMD")

ROWS, COLS = 16, 64

# [16, 64] over 4 waves of 64 lanes, two consecutive values per thread.
TILE: tl.constexpr = tlx.layout(
    shape=((2, ) * 8, (2, ) * 2),
    stride=((4, 8, 16, 32, 64, 128, 256, 512), (1, 2)),
)


@triton.jit
def _where_mixed_layouts(x_ptr, y_ptr, ROWS: tl.constexpr, COLS: tl.constexpr,
                         LAYOUT: tl.constexpr):
    offs = tl.arange(0, ROWS)[:, None] * COLS + tl.arange(0, COLS)[None, :]
    x = tlx.require_layout(tl.load(x_ptr + offs), LAYOUT)
    best = tl.max(x, axis=1)
    slots = tl.arange(0, COLS)[None, :]
    # A plain condition and a broadcast arm with a layout from the reduction.
    y = tl.where(slots == 0, best[:, None], tl.zeros((ROWS, COLS), tl.float32))
    # A condition and an arm whose layouts differ.
    y = tl.where(x == best[:, None], y + 1, y)
    tl.store(y_ptr + offs, y)


def test_where_mixed_layouts():
    x = torch.randn(ROWS, COLS, device=DEVICE)
    y = torch.empty_like(x)
    _where_mixed_layouts[(1, )](x, y, ROWS, COLS, TILE, num_warps=4)
    best = x.max(dim=1, keepdim=True).values
    expected = torch.zeros_like(x)
    expected[:, :1] = best
    expected += (x == best).float()
    torch.testing.assert_close(y, expected)


@constexpr_function
def _row_slice(parent, rows, cols):
    """TILE with its columns sliced away, supplying the parent's shape."""

    class _Slice(tlx.slice_layout):

        def to_ir(self, builder, shape=None, element_type=None):
            return builder.make_slice_encoding_attr(
                1, self.parent.to_ir(builder, (rows, cols), element_type))

    return _Slice(parent, 1)


@triton.jit
def _expand_sliced(y_ptr, ROWS: tl.constexpr, COLS: tl.constexpr,
                   LAYOUT: tl.constexpr):
    rows = tlx.require_layout(
        tl.arange(0, ROWS).to(tl.float32), _row_slice(LAYOUT, ROWS, COLS))
    y = tl.broadcast_to(tl.expand_dims(rows, 1), (ROWS, COLS))
    offs = tl.arange(0, ROWS)[:, None] * COLS + tl.arange(0, COLS)[None, :]
    tl.store(y_ptr + offs, y)


def test_slice_layout_subclass():
    """tlx.slice_layout is a class kernels can subclass, as in the fork."""
    y = torch.empty(ROWS, COLS, device=DEVICE)
    compiled = _expand_sliced[(1, )](y, ROWS, COLS, TILE, num_warps=4)
    expected = torch.arange(ROWS, device=DEVICE,
                            dtype=torch.float32)[:, None].expand(ROWS, COLS)
    torch.testing.assert_close(y, expected)
    assert "#ttg.slice<{dim = 1" in compiled.asm["ttgir"]


@triton.jit
def _join_with_zeros_like(x_ptr, y_ptr, ROWS: tl.constexpr, COLS: tl.constexpr,
                          LAYOUT: tl.constexpr):
    offs = tl.arange(0, ROWS)[:, None] * COLS + tl.arange(0, COLS)[None, :]
    x = tlx.require_layout(tl.load(x_ptr + offs), LAYOUT)
    # zeros_like gives a plain tensor; tt.join needs both operands alike.
    j = tl.join(x, tl.zeros_like(x))
    y_offs = offs[:, :, None] * 2 + tl.arange(0, 2)[None, None, :]
    tl.store(y_ptr + y_offs, j)


def test_join_with_zeros_like():
    x = torch.randn(ROWS, COLS, device=DEVICE)
    y = torch.empty(ROWS, COLS, 2, device=DEVICE)
    _join_with_zeros_like[(1, )](x, y, ROWS, COLS, TILE, num_warps=4)
    torch.testing.assert_close(y,
                               torch.stack([x, torch.zeros_like(x)], -1),
                               rtol=0,
                               atol=0)


@triton.jit
def _ternary_mixed_layouts(x_ptr, a_ptr, y_ptr, z_ptr, scale,
                           ROWS: tl.constexpr, COLS: tl.constexpr,
                           LAYOUT: tl.constexpr):
    offs = tl.arange(0, ROWS)[:, None] * COLS + tl.arange(0, COLS)[None, :]
    x = tlx.require_layout(tl.load(x_ptr + offs), LAYOUT)
    a = tl.load(a_ptr + offs)
    # As tlx.ops.moe_finalize_sharded's FP32 accumulation: a pinned row, a
    # scalar weight and a plain accumulator.
    tl.store(y_ptr + offs, tl.fma(x, scale, a))
    # tl.clamp shares the ternary type checking.
    tl.store(z_ptr + offs, tl.clamp(x, a - 1.0, a + 1.0))


def test_ternary_mixed_layouts():
    x = torch.randint(-8, 8, (ROWS, COLS), device=DEVICE).float()
    a = torch.randint(-8, 8, (ROWS, COLS), device=DEVICE).float()
    y, z = torch.empty_like(x), torch.empty_like(x)
    _ternary_mixed_layouts[(1, )](x,
                                  a,
                                  y,
                                  z,
                                  0.5,
                                  ROWS,
                                  COLS,
                                  TILE,
                                  num_warps=4)
    torch.testing.assert_close(y, x * 0.5 + a, rtol=0, atol=0)
    torch.testing.assert_close(z, torch.clamp(x, a - 1, a + 1), rtol=0, atol=0)


# A [512] row of a 4-wave program: lanes over columns 0 .. 63, every wave holds
# the whole row, registers over the rest.
ROW_512: tl.constexpr = tlx.layout(
    shape=((2, ) * 8, (2, ) * 3),
    stride=((1, 2, 4, 8, 16, 32, 0, 0), (64, 128, 256)),
)
# The same row with each thread's values spread over the waves instead.
SPREAD_512: tl.constexpr = tlx.layout(
    shape=((2, ) * 8, (2, ) * 1),
    stride=((2, 4, 8, 16, 32, 64, 128, 256), (1, )),
)


@triton.jit
def _sq(x):
    # A product the compiler cannot contract into the reduction's adds.
    return tl.inline_asm_elementwise("v_mul_f32 $0, $1, $1",
                                     "=v,v", [x],
                                     dtype=tl.float32,
                                     is_pure=True,
                                     pack=1)


@triton.jit
def _pinned_sums(x_ptr, out1_ptr, out2_ptr, ROW: tl.constexpr,
                 OTHER: tl.constexpr):
    # As tlx.ops.moe_finalize_sharded and tpmoe_mxfp4: rows produced in
    # different layouts, each summed in the pinned ROW layout (tl.sum without
    # an axis reduces a tt.reshape that may reorder elements).
    buf = tlx.local_alloc((512, ), tl.float32, 8)
    for r in tl.static_range(8):
        tlx.local_store(tlx.local_view(buf, r),
                        tl.load(x_ptr + r * 512 + tl.arange(0, 512)))
    tlx.workgroup_barrier()
    for r in tl.static_range(8):
        n = tl.load(x_ptr + r * 512 + tl.arange(0, 512))
        n = tlx.require_layout(n, ROW, pin=True)
        tl.store(out1_ptr + r, tl.sum(_sq(n)))
        m = tlx.local_load(tlx.local_view(buf, r), layout=OTHER)
        m = tlx.require_layout(m, ROW, pin=True)
        tl.store(out2_ptr + r, tl.sum(_sq(m), axis=0))


def test_pinned_reductions_keep_their_layout():
    """A pinned layout fixes a reduction's order: layout passes must not move
    the reduction into its producer's layout, so both sums agree bit for
    bit."""
    bad = 0
    for seed in range(8):
        torch.manual_seed(seed)
        x = torch.randn(8 * 512, device=DEVICE)
        o1, o2 = torch.empty(8, device=DEVICE), torch.empty(8, device=DEVICE)
        compiled = _pinned_sums[(1, )](x,
                                       o1,
                                       o2,
                                       ROW_512,
                                       SPREAD_512,
                                       num_warps=4)
        bad += int((o1.view(torch.int32) != o2.view(torch.int32)).sum())
    assert bad == 0
    # Each reduction first folds its thread's values in order (see
    # test_amd_linear_reductions.py), starting from the pinned layout.
    ttgir = compiled.asm["ttgir"]
    pinned = re.findall(r"\}\) \{utlx.pinned_layout = (#\w+)\} : ", ttgir)
    folded = re.findall(
        r"tt.reshape %\S+ efficient_layout : tensor<512xf32, (#\w+)>", ttgir)
    assert len(pinned) == 16 and len(folded) == 16, (pinned, folded)
    assert len(set(pinned)) == 1 and set(folded) == set(pinned), (pinned,
                                                                  folded)


def _row_layout(h, nw):
    # An [h] row over nw waves, h / (64 nw) contiguous elements a lane.
    spt = h // (64 * nw)
    return tlx.layout(shape=((64, nw), (spt, )),
                      stride=((spt, 64 * spt), (1, )))


@triton.jit
def _boundary_sums(WORDS, STREAM, ALPHA, BETA, OUT_STREAM, OUT_X, SUMS,
                   H: tl.constexpr, L: tl.constexpr, L2: tl.constexpr):
    # As tlx.ops.mm_all_reduce_norm_residual_norm's boundary: a row pinned
    # where its layout is already the one a reshape of a join infers, and a
    # value computed from it that the layout passes move to its stores'
    # layout; both summed in the pinned layout.
    row = tl.program_id(0)
    offs = tlx.require_layout(tl.arange(0, H), L)
    stream = tl.load(STREAM + row * H + offs)
    alpha = tl.load(ALPHA + offs)
    beta = tl.load(BETA + offs)
    words = tlx.buffer_load(WORDS + row * (H // 2),
                            tlx.require_layout(tl.arange(0, H // 2), L2))
    lo = (words << 16).to(tl.float32, bitcast=True)
    hi = (words & -65536).to(tl.float32, bitcast=True)
    branch = tlx.require_layout(tl.reshape(tl.join(lo, hi), (H, )), L)
    post = tl.sum(_sq(branch))
    normed = branch * tl.rsqrt(post / H + 1e-6)
    normed = normed.to(tl.bfloat16).to(tl.float32)
    new_stream = tl.fma(alpha, stream, beta * normed)
    pre = tl.sum(_sq(new_stream))
    tl.store(OUT_STREAM + row * H + offs, new_stream)
    tl.store(OUT_X + row * H + offs,
             (new_stream * tl.rsqrt(pre / H + 1e-5)).to(tl.bfloat16))
    tl.store(SUMS + 2 * row, post)
    tl.store(SUMS + 2 * row + 1, pre)


@triton.jit
def _row_sums_in(X, SUMS, H: tl.constexpr, L: tl.constexpr):
    row = tl.program_id(0)
    x = tl.load(X + row * H + tlx.require_layout(tl.arange(0, H), L))
    tl.store(SUMS + row, tl.sum(_sq(x)))


def test_pinned_reductions_of_moved_values():
    """A row's sums follow its pinned layout also when the pin restates the
    layout the value already has, and when the summed value is moved to the
    layout of its stores."""
    T, H, NW = 16, 8192, 8
    L, L2 = _row_layout(H, NW), _row_layout(H // 2, NW)
    torch.manual_seed(0)
    branch = torch.randn(T, H, device=DEVICE).bfloat16()
    stream = torch.randn(T, H, device=DEVICE) * 2
    alpha = 0.9 + 0.1 * torch.rand(H, device=DEVICE)
    beta = 0.3 + 0.1 * torch.rand(H, device=DEVICE)
    new_stream = torch.empty_like(stream)
    out_x = torch.empty(T, H, dtype=torch.bfloat16, device=DEVICE)
    sums = torch.empty(T, 2, device=DEVICE)
    compiled = _boundary_sums[(T, )](branch.view(torch.int32),
                                     stream,
                                     alpha,
                                     beta,
                                     new_stream,
                                     out_x,
                                     sums,
                                     H,
                                     L,
                                     L2,
                                     num_warps=NW)
    post, pre = torch.empty(T, device=DEVICE), torch.empty(T, device=DEVICE)
    _row_sums_in[(T, )](branch.float(), post, H, L, num_warps=NW)
    _row_sums_in[(T, )](new_stream, pre, H, L, num_warps=NW)
    assert torch.equal(sums[:, 0].contiguous().view(torch.int32),
                       post.view(torch.int32))
    assert torch.equal(sums[:, 1].contiguous().view(torch.int32),
                       pre.view(torch.int32))
    pinned = re.findall(r"\}\) \{utlx.pinned_layout = #\w+\} : ",
                        compiled.asm["ttgir"])
    assert len(pinned) == 2, compiled.asm["ttgir"]
