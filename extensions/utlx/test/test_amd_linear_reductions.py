"""Each thread's elements of a float sum are added in order, as on the fork."""

import re

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from conftest import DEVICE, is_hip

pytestmark = pytest.mark.skipif(not is_hip(), reason="Requires AMD")

ROWS, COLS = 256, 16

# [256, 16] over 4 waves: one row per thread, the row's 16 values in its
# registers in column order.
ROW_PER_THREAD: tl.constexpr = tlx.layout(
    shape=((2, ) * 8, (2, ) * 4),
    stride=((16, 32, 64, 128, 256, 512, 1024, 2048), (1, 2, 4, 8)),
)


@triton.jit
def _row_sums(x_ptr, plain_ptr, squares_ptr, ints_ptr, ROWS: tl.constexpr,
              COLS: tl.constexpr, LAYOUT: tl.constexpr):
    offs = tl.arange(0, ROWS)[:, None] * COLS + tl.arange(0, COLS)[None, :]
    x = tlx.require_layout(tl.load(x_ptr + offs), LAYOUT)
    rows = tl.arange(0, ROWS)
    tl.store(plain_ptr + rows, tl.sum(x, axis=1))
    tl.store(squares_ptr + rows, tl.sum(x * x, axis=1))
    tl.store(ints_ptr + rows, tl.sum(x.to(tl.int32), axis=1))


def _linear_fold(values):
    acc = values[:, 0].copy()
    for c in range(1, values.shape[1]):
        acc = (acc + values[:, c]).astype(np.float32)
    return acc


def test_in_thread_sum_is_linear():
    """A row held by one thread is summed left to right, and its squares are
    rounded before they are added (stock Triton: a tree of packed adds, which
    LLVM also contracts with the multiplies)."""
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(ROWS, COLS, generator=gen) * torch.pow(
        10.0,
        torch.empty(ROWS, COLS).uniform_(-3, 3, generator=gen))
    xs = x.numpy().astype(np.float32)
    x = x.to(DEVICE)
    plain = torch.empty(ROWS, device=DEVICE)
    squares = torch.empty(ROWS, device=DEVICE)
    ints = torch.empty(ROWS, dtype=torch.int32, device=DEVICE)
    compiled = _row_sums[(1, )](x,
                                plain,
                                squares,
                                ints,
                                ROWS,
                                COLS,
                                ROW_PER_THREAD,
                                num_warps=4)
    want_plain = _linear_fold(xs)
    want_squares = _linear_fold((xs * xs).astype(np.float32))
    np.testing.assert_array_equal(plain.cpu().numpy().view(np.int32),
                                  want_plain.view(np.int32))
    np.testing.assert_array_equal(squares.cpu().numpy().view(np.int32),
                                  want_squares.view(np.int32))
    torch.testing.assert_close(ints,
                               x.to(torch.int32).sum(dim=1, dtype=torch.int32))
    ttgir = compiled.asm["ttgir"]
    # The two float sums are folded (15 splits each); the integer sum, exact in
    # any order, is left to the stock lowering.
    assert ttgir.count("tt.split") == 30, ttgir
    assert len(re.findall(r'tt.elementwise_inline_asm "" ', ttgir)) == 32
    assert "v_fmac_f32" not in compiled.asm["amdgcn"] and \
        "v_pk_fma_f32" not in compiled.asm["amdgcn"]
