"""Wide AMD buffer stores with compiler-laid-out offsets."""

import re

import pytest
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget

from conftest import is_hip_cdna4, tlx

TARGET = GPUTarget("hip", "gfx950", 64)
BLOCK = tl.constexpr(2048)
WIDE: tl.constexpr = tlx.layout(shape=((64, 4), (8, )),
                                stride=((8, 512), (1, )))
NARROW: tl.constexpr = tlx.layout(shape=((64, 4), (4, 2)),
                                  stride=((4, 256), (1, 1024)))


@triton.jit
def _store(out, active_groups, WIDTH: tl.constexpr, MODE: tl.constexpr):
    i = tl.arange(0, BLOCK)
    values = i + 1
    if MODE == "wide":
        values = tlx.require_layout(values, WIDE)
    elif MODE == "hint":
        values = tlx.require_layout(values, WIDE, pin=False)
    elif MODE == "narrow":
        values = tlx.require_layout(values, NARROW)
    # Swap adjacent groups of eight, hiding their contiguity from axis
    # analysis. Offsets and mask have no explicit layout.
    tlx.buffer_store(values,
                     out,
                     i ^ 32,
                     mask=i // 8 < active_groups,
                     contiguity=WIDTH)


def _compile(width, mode):
    src = triton.compiler.ASTSource(
        fn=_store,
        signature={
            "out": "*i32",
            "active_groups": "i32",
            "WIDTH": "constexpr",
            "MODE": "constexpr",
        },
        constexprs={
            "WIDTH": width,
            "MODE": mode
        },
    )
    return triton.compile(src, target=TARGET, options={"num_warps": 4})


def test_implicit_offsets_use_the_stored_value_pin():
    compiled = _compile(8, "wide")
    ttgir = compiled.asm["ttgir"]
    stores = [
        line for line in ttgir.splitlines() if "amdg.buffer_store " in line
    ]
    assert len(stores) == 1, ttgir
    pin = re.search(r"utlx\.buffer_layout = (#\w+)", stores[0])
    assert pin and f", {pin.group(1)}>" in stores[0], ttgir
    assert (f"{pin.group(1)} = #ttg.linear<{{register = [[1], [2], [4]], "
            "lane = [[8]," in ttgir), ttgir
    assert "contiguity = 4 : i32" in stores[0], ttgir
    insts = [
        line.strip() for line in compiled.asm["amdgcn"].splitlines()
        if line.strip().startswith("buffer_store_")
    ]
    assert len(insts) == 2 and all(
        line.startswith("buffer_store_dwordx4") for line in insts), insts


@pytest.mark.parametrize("mode", ["plain", "hint", "narrow"])
def test_implicit_offsets_reject_an_unproven_group(mode):
    with pytest.raises(triton.CompilationError,
                       match="requires a directly pinned stored value"):
        _compile(8, mode)


def test_width_one_does_not_require_a_pin():
    assert "amdg.buffer_store " in _compile(1, "plain").asm["ttgir"]


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950 hardware")
def test_implicit_offsets_masked_stores_on_gpu(device):
    import torch

    groups = BLOCK.value // 16 + 1
    out = torch.full((BLOCK.value, ), -1, dtype=torch.int32, device=device)
    _store[(1, )](out, groups, 8, "wide", num_warps=4)
    i = torch.arange(BLOCK.value, dtype=torch.int32, device=device) ^ 32
    torch.testing.assert_close(out, torch.where(i // 8 < groups, i + 1, -1))
