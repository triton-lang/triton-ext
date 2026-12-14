"""tlx.local_gather / local_scatter / local_reshape.

They lower to ttg.local_gather, ttg.local_scatter and ttg.memdesc_reshape, as
in fork TLX. The compile-only tests target gfx950 and need no GPU; the value
tests run on an AMD GPU.
"""

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget

from conftest import DEVICE, is_hip, tlx

TARGET = GPUTarget("hip", "gfx950", 64)

requires_gather_scatter = pytest.mark.skipif(
    not hasattr(tlx, "local_gather"), reason="uTLX without local_gather")
requires_hip = pytest.mark.skipif(not is_hip(), reason="Requires an AMD GPU")


def _compile(fn, signature, constexprs=None, num_warps=4):
    src = triton.compiler.ASTSource(fn=fn,
                                    signature=signature,
                                    constexprs=constexprs or {})
    return triton.compile(src, target=TARGET, options={"num_warps": num_warps})


@triton.jit
def _gather_1d(X, IDX, Y, N: tl.constexpr, M: tl.constexpr):
    buf = tlx.local_alloc((N, ), tl.float32, 1)[0]
    tlx.local_store(buf, tl.load(X + tl.arange(0, N)))
    idx = tl.load(IDX + tl.arange(0, M))
    tl.store(Y + tl.arange(0, M), tlx.local_gather(buf, idx, 0))


@triton.jit
def _gather_2d(X, IDX, Y, R: tl.constexpr, C: tl.constexpr, M: tl.constexpr):
    r = tl.arange(0, R)[:, None]
    buf = tlx.local_alloc((R, C), tl.float32, 1)[0]
    tlx.local_store(buf, tl.load(X + r * C + tl.arange(0, C)[None, :]))
    idx = tl.load(IDX + r * M + tl.arange(0, M)[None, :])
    tl.store(Y + r * M + tl.arange(0, M)[None, :],
             tlx.local_gather(buf, idx, 1))


@triton.jit
def _scatter_1d(X, IDX, Y, N: tl.constexpr):
    buf = tlx.local_alloc((N, ), tl.int32, 1)[0]
    tlx.local_store(buf, tl.zeros((N, ), tl.int32))
    i = tl.arange(0, N)
    tlx.local_scatter(buf, tl.load(X + i), tl.load(IDX + i), 0)
    tl.store(Y + i, tlx.local_load(buf))


@triton.jit
def _scatter_flags(IDS, Y, E: tl.constexpr, T: tl.constexpr):
    # As tlx.ops.tpmoe_mxfp4 marks active experts: duplicate ids write the
    # same value, out-of-range ids land in a dump slot at E.
    act = tlx.local_alloc((2 * E, ), tl.int32, 1)[0]
    tlx.local_store(tlx.local_slice(act, [0], [E]), tl.zeros((E, ), tl.int32))
    ids = tl.load(IDS + tl.arange(0, T))
    tlx.local_scatter(act, tl.full(ids.shape, 1, tl.int32), tl.minimum(ids, E),
                      0)
    tl.store(Y + tl.arange(0, E),
             tlx.local_load(tlx.local_slice(act, [0], [E])))


@triton.jit
def _reshape(X, Y, R: tl.constexpr, C: tl.constexpr):
    buf = tlx.local_alloc((R * C, ), tl.int16, 1)[0]
    tlx.local_store(buf, tl.load(X + tl.arange(0, R * C)))
    v = tlx.local_load(tlx.local_reshape(buf, [R, C]))
    tl.store(Y + tl.arange(0, R)[:, None] * C + tl.arange(0, C)[None, :], v)


@requires_gather_scatter
@pytest.mark.parametrize("kernel, signature, constexprs, op", [
    (_gather_1d, {
        "X": "*fp32",
        "IDX": "*i32",
        "Y": "*fp32"
    }, {
        "N": 256,
        "M": 128
    }, "ttg.local_gather"),
    (_gather_2d, {
        "X": "*fp32",
        "IDX": "*i32",
        "Y": "*fp32"
    }, {
        "R": 16,
        "C": 64,
        "M": 32
    }, "ttg.local_gather"),
    (_scatter_1d, {
        "X": "*i32",
        "IDX": "*i32",
        "Y": "*i32"
    }, {
        "N": 256
    }, "ttg.local_scatter"),
    (_scatter_flags, {
        "IDS": "*i32",
        "Y": "*i32"
    }, {
        "E": 128,
        "T": 64
    }, "ttg.local_scatter"),
    (_reshape, {
        "X": "*i16",
        "Y": "*i16"
    }, {
        "R": 8,
        "C": 64
    }, "ttg.memdesc_reshape"),
])
def test_compiles_to_ttg_op(kernel, signature, constexprs, op):
    compiled = _compile(kernel, signature, constexprs)
    assert op in compiled.asm["ttgir"]
    assert compiled.asm["amdgcn"]


@requires_hip
@requires_gather_scatter
def test_gather_1d_values():
    x = torch.randn(256, device=DEVICE)
    idx = torch.randint(0, 256, (128, ), device=DEVICE, dtype=torch.int32)
    y = torch.empty(128, device=DEVICE)
    _gather_1d[(1, )](x, idx, y, N=256, M=128)
    torch.testing.assert_close(y, x[idx.long()], rtol=0, atol=0)


@requires_hip
@requires_gather_scatter
def test_gather_2d_values():
    x = torch.randn(16, 64, device=DEVICE)
    idx = torch.randint(0, 64, (16, 32), device=DEVICE, dtype=torch.int32)
    y = torch.empty(16, 32, device=DEVICE)
    _gather_2d[(1, )](x, idx, y, R=16, C=64, M=32)
    torch.testing.assert_close(y,
                               torch.gather(x, 1, idx.long()),
                               rtol=0,
                               atol=0)


@requires_hip
@requires_gather_scatter
def test_scatter_1d_values():
    x = torch.randint(-1000, 1000, (256, ), device=DEVICE, dtype=torch.int32)
    idx = torch.randperm(256, device=DEVICE).to(torch.int32)
    y = torch.empty(256, device=DEVICE, dtype=torch.int32)
    _scatter_1d[(1, )](x, idx, y, N=256)
    ref = torch.zeros_like(x)
    ref[idx.long()] = x
    torch.testing.assert_close(y, ref, rtol=0, atol=0)


@requires_hip
@requires_gather_scatter
def test_scatter_flags_values():
    ids = torch.randint(0, 160, (64, ), device=DEVICE, dtype=torch.int32)
    y = torch.empty(128, device=DEVICE, dtype=torch.int32)
    _scatter_flags[(1, )](ids, y, E=128, T=64)
    ref = torch.zeros(128, device=DEVICE, dtype=torch.int32)
    ref[ids[ids < 128].long()] = 1
    torch.testing.assert_close(y, ref, rtol=0, atol=0)


@requires_hip
@requires_gather_scatter
def test_reshape_values():
    x = torch.randint(-30000, 30000, (512, ), device=DEVICE, dtype=torch.int16)
    y = torch.empty(8, 64, device=DEVICE, dtype=torch.int16)
    _reshape[(1, )](x, y, R=8, C=64)
    torch.testing.assert_close(y, x.view(8, 64), rtol=0, atol=0)
