"""Volatile loads stay global loads on AMD, so spin-wait loops survive; no GPU is needed.

Stock ConvertToBufferOps turns a volatile tt.load into an amdg.buffer_load, which has no volatile semantics: the load
becomes side-effect free and a spin-wait loop around it (the per-program barrier of tlx.ops collectives) is erased."""

import pytest

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def _carried_spin(flags_ptr, out_ptr, value):
    flags = flags_ptr + tl.arange(0, 4)
    seen = tl.load(flags, volatile=True)
    while tl.min(tl.where(seen == value, 1, 0)) == 0:
        seen = tl.load(flags, volatile=True)
    tl.store(out_ptr, 1)


@triton.jit
def _condition_spin(flags_ptr, out_ptr, value):
    flags = flags_ptr + tl.arange(0, 4)
    while tl.min(tl.where(tl.load(flags, volatile=True) == value, 1, 0)) == 0:
        pass
    tl.store(out_ptr, 1)


@triton.jit
def _plain_load(x_ptr, out_ptr):
    offs = tl.arange(0, 256)
    tl.store(out_ptr + offs, tl.load(x_ptr + offs))


@pytest.mark.parametrize("kernel", [_carried_spin, _condition_spin])
def test_spin_wait_on_volatile_load_survives(kernel):
    compiled = triton.compile(
        ASTSource(kernel,
                  signature={
                      "flags_ptr": "*i32",
                      "out_ptr": "*i32",
                      "value": "i32"
                  }),
        target=GPUTarget("hip", "gfx950", 64),
    )
    ttgir = compiled.asm["ttgir"]
    assert "scf.while" in ttgir
    assert "isVolatile = true" in ttgir
    assert "amdg.buffer_load" not in ttgir
    assert "utlx.hidden_volatile_ptr" not in ttgir
    assert "global_load" in compiled.asm["amdgcn"]


def test_non_volatile_loads_still_become_buffer_ops():
    compiled = triton.compile(
        ASTSource(_plain_load, signature={
            "x_ptr": "*i32",
            "out_ptr": "*i32"
        }),
        target=GPUTarget("hip", "gfx950", 64),
    )
    assert "amdg.buffer_load" in compiled.asm["ttgir"]
