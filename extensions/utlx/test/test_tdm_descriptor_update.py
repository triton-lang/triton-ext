"""Descriptor updates preserve the frontend type and global metadata."""

import pytest

import triton
import triton.language.core as tl
import utlx_plugin as tlx
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@tl.builtin
def _as_base_descriptor(desc, _semantic=None):
    return tl.tensor_descriptor_base(desc.handle, desc.block_type)


@tl.builtin
def _check_updated_descriptor(original, updated, _semantic=None):
    assert type(updated) is type(original)
    assert updated.block_type == original.block_type
    assert updated.type == original.type
    if isinstance(original, tl.tensor_descriptor):
        assert all(
            a is b
            for a, b in zip(original.shape.values, updated.shape.values))
        assert all(
            a is b
            for a, b in zip(original.strides.values, updated.strides.values))


@triton.jit
def _update_and_copy(x, y, row, BASE: tl.constexpr):
    desc = tlx.make_tensor_descriptor(None, x, [128, 64], [64, 1], [32, 64])
    if BASE:
        desc = _as_base_descriptor(desc)
    positioned = tlx.tdm_update_tensor_descriptor(desc, add_offsets=[row, 0])
    _check_updated_descriptor(desc, positioned)
    bounded = tlx.tdm_update_tensor_descriptor(positioned, set_bounds=[32, 64])
    _check_updated_descriptor(desc, bounded)
    predicated = tlx.tdm_update_tensor_descriptor(bounded, pred=row < 128)
    _check_updated_descriptor(desc, predicated)
    layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for(
        [(64, 8)], [32, 64], [1, 0])
    buf = tlx.local_alloc((32, 64), tl.float16, 1, layout=layout)
    tile = tlx.local_view(buf, 0)
    tlx.tdm_async_load(predicated, tile)
    tlx.tdm_async_wait(0)
    out = tlx.make_tensor_descriptor(None, y, [32, 64], [64, 1], [32, 64])
    tlx.tdm_async_store(out, tile)
    tlx.tdm_async_wait(0)


@pytest.mark.parametrize("base", [False, True], ids=["full", "base"])
def test_tdm_descriptor_update_codegen(base):
    compiled = triton.compile(
        ASTSource(
            _update_and_copy,
            signature={
                "x": "*fp16",
                "y": "*fp16",
                "row": "i32",
                "BASE": "constexpr"
            },
            constexprs={"BASE": base},
        ),
        target=GPUTarget("hip", "gfx1250", 32),
        options={"num_warps": 4},
    )
    ttir = compiled.asm["ttir"]
    assert ttir.count("amdg.update_tensor_descriptor") == 3
    assert "amdg.async_tdm_copy_global_to_local" in ttir
    assert "amdg.async_tdm_copy_local_to_global" in ttir
    assert compiled.asm["hsaco"]
