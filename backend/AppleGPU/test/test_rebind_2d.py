"""Runs 2D tiles, small tiles and scalar stores on the GPU."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="the dispatch path is torch's")

if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
    pytest.skip("needs an Apple GPU", allow_module_level=True)

import triton  # noqa: E402
import triton.language as tl  # noqa: E402


@triton.jit
def add_2d(x_ptr, y_ptr, o_ptr, M, N, BLOCK_M: tl.constexpr,
           BLOCK_N: tl.constexpr):
    offs_m = tl.program_id(axis=0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(axis=1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs = offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(o_ptr + offs, x + y, mask=mask)


@triton.jit
def outer_product(a_ptr, b_ptr, o_ptr, M: tl.constexpr, N: tl.constexpr):
    m = tl.arange(0, M)
    n = tl.arange(0, N)
    a = tl.load(a_ptr + m)[:, None]
    b = tl.load(b_ptr + n)[None, :]
    tl.store(o_ptr + m[:, None] * N + n[None, :], a * b)


@triton.jit
def add_middle_axis(x_ptr, a_ptr, o_ptr, B: tl.constexpr):
    r = tl.arange(0, B)
    offs = (r[:, None, None] * B + r[None, :, None]) * B + r[None, None, :]
    a = tl.load(a_ptr + r)[None, :, None]
    tl.store(o_ptr + offs, tl.load(x_ptr + offs) + a)


@triton.jit
def add_scalar(x_ptr, y_ptr, o_ptr):
    tl.store(o_ptr, tl.load(x_ptr) + tl.load(y_ptr))


@triton.jit
def gather(x_ptr, index_ptr, o_ptr, BLOCK: tl.constexpr):
    r = tl.arange(0, BLOCK)
    index = tl.load(index_ptr + r)
    tl.store(o_ptr + r, tl.load(x_ptr + index + r))


def _rand(*shape):
    return torch.rand(shape, device="mps")


# 40 x 72 needs the mask on both axes. The last three tiles are smaller than the
# threadgroup.
@pytest.mark.parametrize("shape", [(64, 64), (40, 72)])
@pytest.mark.parametrize("block", [(32, 32), (64, 16), (4, 4), (1, 64),
                                   (64, 1)])
def test_add_2d(shape, block):
    torch.manual_seed(0)
    x, y = _rand(*shape), _rand(*shape)
    out = torch.zeros_like(x)
    grid = (triton.cdiv(shape[0], block[0]), triton.cdiv(shape[1], block[1]))
    add_2d[grid](x, y, out, *shape, BLOCK_M=block[0], BLOCK_N=block[1])
    torch.mps.synchronize()
    assert torch.equal(out, x + y)


@pytest.mark.parametrize("M,N", [(64, 64), (16, 32), (4, 4)])
def test_outer_product(M, N):
    torch.manual_seed(0)
    a, b = _rand(M), _rand(N)
    out = torch.zeros((M, N), device="mps")
    outer_product[(1, )](a, b, out, M=M, N=N)
    torch.mps.synchronize()
    assert torch.equal(out, a[:, None] * b[None, :])


def test_a_3d_tile_broadcasts_its_middle_axis():
    torch.manual_seed(0)
    x, a = _rand(8, 8, 8), _rand(8)
    out = torch.zeros_like(x)
    add_middle_axis[(1, )](x, a, out, B=8)
    torch.mps.synchronize()
    assert torch.equal(out, x + a[None, :, None])


def test_scalar_store():
    torch.manual_seed(0)
    x, y = _rand(1), _rand(1)
    out = torch.zeros_like(x)
    add_scalar[(1, )](x, y, out)
    torch.mps.synchronize()
    assert torch.equal(out, x + y)


def test_int64_offsets():
    torch.manual_seed(0)
    n = 256
    x = _rand(2 * n)
    index = torch.randint(0, n, (n, ), device="mps")
    out = torch.zeros(n, device="mps")
    gather[(1, )](x, index, out, BLOCK=n)
    torch.mps.synchronize()
    assert torch.equal(out, x[index + torch.arange(n, device="mps")])
