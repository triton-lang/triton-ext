"""TDM copy offset updates can preserve bounds without a separate builtin."""

import pytest

import triton
import triton.language as tl
from conftest import tlx
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def _copy_with_offsets(x, y, row, CLAMP: tl.constexpr):
    layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for(
        [(64, 8)], [32, 64], [1, 0])
    src = tlx.make_tensor_descriptor(None, x, [128, 64], [64, 1], [32, 64])
    dst = tlx.make_tensor_descriptor(None, y, [128, 64], [64, 1], [32, 64])
    buf = tlx.local_alloc((32, 64), tl.float16, 1, layout=layout)
    tile = tlx.local_view(buf, 0)
    if CLAMP is None:
        tlx.tdm_async_load(src, tile, offsets=[row, 0])
    else:
        tlx.tdm_async_load(src, tile, offsets=[row, 0], clamp_bounds=CLAMP)
    tlx.tdm_async_wait(0)
    if CLAMP is None:
        tlx.tdm_async_store(dst, tile, offsets=[row, 0])
    else:
        tlx.tdm_async_store(dst, tile, offsets=[row, 0], clamp_bounds=CLAMP)
    tlx.tdm_async_wait(0)


@pytest.mark.parametrize("clamp", [None, True, False],
                         ids=["default", "clamp", "position-only"])
def test_tdm_copy_offset_bounds_codegen(clamp):
    compiled = triton.compile(
        ASTSource(
            _copy_with_offsets,
            signature={
                "x": "*fp16",
                "y": "*fp16",
                "row": "i32",
                "CLAMP": "constexpr"
            },
            constexprs={"CLAMP": clamp},
        ),
        target=GPUTarget("hip", "gfx1250", 32),
        options={"num_warps": 4},
    )
    ttir = compiled.asm["ttir"]
    updates = [
        line for line in ttir.splitlines()
        if "amdg.update_tensor_descriptor" in line
    ]
    assert len(updates) == 2
    assert all(
        ("clamp_bounds" in line) == (clamp is not False) for line in updates)
    assert "amdg.async_tdm_copy_global_to_local" in ttir
    assert "amdg.async_tdm_copy_local_to_global" in ttir
    assert compiled.asm["hsaco"]
