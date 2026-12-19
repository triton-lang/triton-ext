"""Offline coverage for AMD range identity and loop placement."""

import re

import pytest

import triton
import triton.language as tl
from conftest import is_hip_cdna4, tlx
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler.errors import CompilationError


@triton.jit
def _range_sites(out, n):
    first = tlx.rematerialized_range(0, 64, 7)
    same = tlx.rematerialized_range(0, 64, 7)
    separate = tlx.rematerialized_range(0, 64, 8)
    offsets = tl.arange(0, 64)
    tl.store(out + offsets, first)
    tl.store(out + 64 + offsets, same)
    tl.store(out + 128 + offsets, separate)
    for i in tl.range(0, n, loop_unroll_factor=1):
        loop_local = tlx.rematerialized_range(0, 64, 7, placement=i)
        tl.store(out + (i + 3) * 64 + offsets, loop_local)


@triton.jit
def _invalid_placement(out):
    offsets = tl.arange(0, 64)
    values = tlx.rematerialized_range(0, 64, 7, placement=offsets)
    tl.store(out + offsets, values)


def _compile(kernel, signature, arch="gfx950", num_warps=4):
    return triton.compile(ASTSource(kernel, signature=signature),
                          target=GPUTarget("hip", arch, 64),
                          options={"num_warps": num_warps})


@pytest.mark.parametrize("num_warps", [1, 4])
def test_rematerialized_range_identity_and_placement(num_warps):
    compiled = _compile(_range_sites, {
        "out": "*i32",
        "n": "i32"
    },
                        num_warps=num_warps)
    ttgir = compiled.asm["ttgir"]
    before_loop, in_loop = ttgir.split("scf.for", 1)
    assert re.findall(r"tlx\.rematerialized_range.*?identity (\d+)",
                      before_loop) == ["7", "8"]
    assert re.findall(r"tlx\.rematerialized_range.*?identity (\d+)",
                      in_loop) == ["7"]
    assert re.search(r"identity 7 at %\w+", in_loop)
    # LLVM may unroll the loop, duplicating the loop-local marker. The two
    # entry sites stay distinct, and at least one marked loop block remains.
    blocks = re.split(r"(?m)^(?=[.\w-]+:)", compiled.asm["llir"])
    marker = 'asm sideeffect "", "=v,0"'
    marked_blocks = [block for block in blocks if marker in block]
    assert marked_blocks[0].count(marker) == 2
    assert any(" phi " in block for block in marked_blocks[1:])


def test_rematerialized_range_requires_scalar_placement():
    with pytest.raises(CompilationError, match="placement must be a scalar"):
        _compile(_invalid_placement, {"out": "*i32"})


@triton.jit
def _wide_range(out):
    values = tlx.rematerialized_range(16, 528, 7)
    tl.store(out + tl.arange(0, 512), values)


def test_rematerialized_range_with_lane_warp_and_register_coordinates():
    compiled = _compile(_wide_range, {"out": "*i32"})
    assert "tlx.rematerialized_range 16 to 528" in compiled.asm["ttgir"]
    assert compiled.asm["llir"].count('asm sideeffect "", "=v,0"') == 2


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires AMD gfx950")
def test_rematerialized_range_values_on_gfx950():
    torch = pytest.importorskip("torch")
    iterations = 5
    out = torch.empty((3 + iterations, 64), device="cuda", dtype=torch.int32)
    _range_sites[(1, )](out, iterations)
    expected = torch.arange(64, device="cuda",
                            dtype=torch.int32).expand_as(out)
    torch.testing.assert_close(out, expected)
