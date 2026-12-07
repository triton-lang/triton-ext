"""tlx.local_alloc(layout=swizzled_shared_layout_encoding(...)) on AMD.

An explicitly requested swizzled shared layout is the allocation's encoding,
as padded and shared-linear layouts already are: the kernel chose it (e.g.
against bank conflicts), so the layout pass must not replace it with one
derived from the consumers. Without ``layout=`` the layout pass still picks
the encoding. No GPU is needed.
"""

import re

import pytest

import triton
import triton.language as tl
from conftest import tlx
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

M, N = 64, 128


@triton.constexpr_function
def _swizzled(vec, per_phase, max_phase):
    return tlx.swizzled_shared_layout_encoding(vec, per_phase, max_phase,
                                               [1, 0], [1, 1], [1, 1], [1, 1],
                                               [1, 0])


@triton.jit
def _smem_round_trip(x, y, M: tl.constexpr, N: tl.constexpr, VEC: tl.constexpr,
                     PER_PHASE: tl.constexpr, MAX_PHASE: tl.constexpr,
                     REUSE: tl.constexpr):
    """Stage an fp8 tile through SMEM and read it back as an MFMA B operand
    (the read that makes the layout pass retag the buffer's encoding)."""
    mfma: tl.constexpr = tlx.amd_mfma_layout(version=4,
                                             instr_shape=[16, 16, 32],
                                             transposed=True,
                                             warps_per_cta=[4, 1])
    offs = tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]
    if VEC == 0:
        bufs = tlx.local_alloc((M, N), tl.float8e4nv, 2)
    elif REUSE:
        base = tlx.local_alloc((M, N), tl.float8e4nv, 2)
        bufs = tlx.local_alloc((M, N),
                               tl.float8e4nv,
                               2,
                               layout=_swizzled(VEC, PER_PHASE, MAX_PHASE),
                               reuse=base)
    else:
        bufs = tlx.local_alloc((M, N),
                               tl.float8e4nv,
                               2,
                               layout=_swizzled(VEC, PER_PHASE, MAX_PHASE))
    buf = tlx.local_view(bufs, 0)
    tlx.local_store(buf, tl.load(x + offs))
    v = tlx.local_load(buf, layout=tlx.dot_operand_layout(1, mfma, 16))
    tl.store(y + offs, v.to(tl.float32))


def _compile(vec=0, per_phase=0, max_phase=0, reuse=False):
    constexprs = dict(M=M,
                      N=N,
                      VEC=vec,
                      PER_PHASE=per_phase,
                      MAX_PHASE=max_phase,
                      REUSE=reuse)
    signature = {"x": "*fp8e4nv", "y": "*fp32"}
    signature.update({name: "constexpr" for name in constexprs})
    return triton.compile(
        ASTSource(_smem_round_trip, signature=signature,
                  constexprs=constexprs),
        target=GPUTarget("hip", "gfx950", 64),
        options={"num_warps": 4},
    )


@triton.jit
def _dot_from_smem(a_ptr, b_ptr, c_ptr, M: tl.constexpr, N: tl.constexpr,
                   K: tl.constexpr, VEC: tl.constexpr, PER_PHASE: tl.constexpr,
                   MAX_PHASE: tl.constexpr):
    """B staged through SMEM and read without a layout by tl.dot: the read
    TLXInsertAndPropagateLayout retags to suit the dot operand."""
    a = tl.load(a_ptr + tl.arange(0, M)[:, None] * K +
                tl.arange(0, K)[None, :])
    b = tl.load(b_ptr + tl.arange(0, K)[:, None] * N +
                tl.arange(0, N)[None, :])
    if VEC == 0:
        bufs = tlx.local_alloc((K, N), tl.float16, 1)
    else:
        bufs = tlx.local_alloc((K, N),
                               tl.float16,
                               1,
                               layout=_swizzled(VEC, PER_PHASE, MAX_PHASE))
    buf = tlx.local_view(bufs, 0)
    tlx.local_store(buf, b)
    c = tl.dot(a, tlx.local_load(buf))
    tl.store(c_ptr + tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :],
             c)


def _compile_dot(vec=0, per_phase=0, max_phase=0):
    constexprs = dict(M=64,
                      N=64,
                      K=64,
                      VEC=vec,
                      PER_PHASE=per_phase,
                      MAX_PHASE=max_phase)
    signature = {"a_ptr": "*fp16", "b_ptr": "*fp16", "c_ptr": "*fp32"}
    signature.update({name: "constexpr" for name in constexprs})
    return triton.compile(
        ASTSource(_dot_from_smem, signature=signature, constexprs=constexprs),
        target=GPUTarget("hip", "gfx950", 64),
        options={"num_warps": 4},
    )


def _smem_encodings(compiled, op):
    """The shared encodings of the ``op`` results, aliases resolved."""
    ttgir = compiled.asm["ttgir"]
    aliases = dict(re.findall(r"^(#\w+) = (.*)$", ttgir, re.M))
    encodings = []
    for line in ttgir.splitlines():
        if re.search(rf"= {re.escape(op)}\b", line):
            enc = re.findall(r"!ttg\.memdesc<[^,]+, (#\w+)", line)[-1]
            encodings.append(aliases.get(enc, enc))
    return encodings


def _swizzle_attr(vec, per_phase, max_phase):
    return (f"#ttg.swizzled_shared<{{vec = {vec}, perPhase = {per_phase}, "
            f"maxPhase = {max_phase}, order = [1, 0]}}>")


@pytest.mark.parametrize("vec,per_phase,max_phase", [(16, 4, 4), (8, 2, 8)])
def test_swizzled_local_alloc_keeps_its_layout(vec, per_phase, max_phase):
    compiled = _compile(vec, per_phase, max_phase)
    assert _smem_encodings(compiled, "ttg.local_alloc") == [
        _swizzle_attr(vec, per_phase, max_phase)
    ]
    # The swizzle reaches the LDS lowering: 16-byte swizzle vectors keep the
    # 128-bit stores, 8-byte ones split each row run into 64-bit stores.
    amdgcn = compiled.asm["amdgcn"]
    if vec == 16:
        assert "ds_write_b128" in amdgcn
    else:
        assert "ds_write_b128" not in amdgcn
        assert re.search(r"ds_write2?(st64)?_b64", amdgcn)


def test_swizzled_local_alias_keeps_its_layout():
    compiled = _compile(16, 4, 4, reuse=True)
    assert _smem_encodings(compiled,
                           "tlx.local_alias") == [_swizzle_attr(16, 4, 4)]


def test_local_alloc_without_layout_is_unchanged():
    """Without ``layout=`` the encoding is still the layout pass's choice."""
    compiled = _compile()
    assert _smem_encodings(compiled,
                           "ttg.local_alloc") == [_swizzle_attr(1, 1, 1)]
    amdgcn = compiled.asm["amdgcn"]
    assert "ds_write_b128" in amdgcn
    assert "ds_read_b64_tr_b8" in amdgcn


@pytest.mark.parametrize("vec,per_phase,max_phase", [(8, 2, 4), (4, 4, 8)])
def test_swizzled_dot_operand_buffer_keeps_its_layout(vec, per_phase,
                                                      max_phase):
    """A dot reading the buffer does not retag a layout the kernel gave."""
    encodings = _smem_encodings(_compile_dot(vec, per_phase, max_phase),
                                "ttg.local_alloc")
    assert _swizzle_attr(vec, per_phase, max_phase) in encodings


def test_dot_operand_buffer_without_layout_is_retagged():
    """Without ``layout=`` the dot's preferred swizzle is still applied."""
    encodings = _smem_encodings(_compile_dot(), "ttg.local_alloc")
    assert encodings == [_swizzle_attr(8, 2, 8)] * 2
