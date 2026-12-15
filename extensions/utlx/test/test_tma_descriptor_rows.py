"""Blackwell descriptor gathers and scatters through uTLX shared buffers."""

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler.errors import CompilationError

from conftest import DEVICE, is_blackwell, tlx


@triton.jit
def _roundtrip(x, y, gather_indices, scatter_indices, BLOCK_M: tl.constexpr,
               BLOCK_N: tl.constexpr, EXPLICIT: tl.constexpr):
    src = tl.make_tensor_descriptor(x, [128, BLOCK_N], [BLOCK_N, 1],
                                    [1, BLOCK_N])
    dst = tl.make_tensor_descriptor(y, [128, BLOCK_N], [BLOCK_N, 1],
                                    [1, BLOCK_N])
    buf = tlx.local_alloc((BLOCK_M, BLOCK_N), tl.float16, 1)[0]
    bar = tlx.alloc_barriers(1)[0]
    offsets = tl.arange(0, BLOCK_M)
    if EXPLICIT:
        # Broadcast each group's indices to all 32 lanes; 8 rows per warp.
        offsets = tlx.require_layout(
            offsets, tlx.layout(shape=((32, 4), (8, )),
                                stride=((0, 8), (1, ))))
    src_rows = tl.load(gather_indices + offsets)
    dst_rows = tl.load(scatter_indices + offsets)
    tlx.barrier_expect_bytes(bar, BLOCK_M * BLOCK_N * 2)
    tlx.async_descriptor_gather(src, buf, src_rows, 0, bar, multicast=True)
    tlx.barrier_wait(bar, phase=0)
    tlx.async_descriptor_scatter(dst, buf, dst_rows, 0)
    tlx.async_descriptor_store_wait(0, read_only=False)


def _compile(capability, index_type, explicit=False):
    return triton.compile(
        ASTSource(_roundtrip,
                  signature={
                      "x": "*fp16",
                      "y": "*fp16",
                      "gather_indices": "*" + index_type,
                      "scatter_indices": "*" + index_type,
                      "BLOCK_M": "constexpr",
                      "BLOCK_N": "constexpr",
                      "EXPLICIT": "constexpr",
                  },
                  constexprs={
                      "BLOCK_M": 32,
                      "BLOCK_N": 128,
                      "EXPLICIT": explicit
                  }),
        target=GPUTarget("cuda", capability, 32),
        options={"num_warps": 4},
    )


@pytest.mark.parametrize("capability,index_type,explicit", [
    (100, "i16", False),
    (103, "i32", True),
    (107, "i32", False),
])
def test_descriptor_row_codegen(capability, index_type, explicit):
    compiled = _compile(capability, index_type, explicit)
    ttgir, ptx = compiled.asm["ttgir"], compiled.asm["ptx"]
    assert ttgir.count("ttng.async_tma_gather") == 1
    assert ttgir.count("ttng.async_tma_scatter") == 1
    assert "multicast" not in ttgir  # One CTA: the request has no effect.
    assert f".target sm_{capability}a" in ptx
    # Qualifier order varies by Triton release; match instruction mode only.
    assert ptx.count("tile::gather4") == 4
    assert ptx.count("tile::scatter4") == 4


def test_descriptor_rows_reject_bad_index_dtype():
    with pytest.raises(CompilationError,
                       match="x_offsets must be a 1D int16 or int32 tensor"):
        _compile(100, "fp32")


@pytest.mark.skipif(not is_blackwell(),
                    reason="Requires an NVIDIA Blackwell GPU")
def test_descriptor_row_values():

    def allocate(size, alignment, stream):
        return torch.empty(size, dtype=torch.int8, device=DEVICE)

    triton.set_allocator(allocate)
    rows = torch.arange(32, device=DEVICE, dtype=torch.int32)
    gather = ((rows * 11 + 3) % 128).to(torch.int16)
    scatter = (rows * 13 + 7) % 128
    x = torch.arange(128 * 128, device=DEVICE,
                     dtype=torch.float16).reshape(128, 128)
    y = torch.full_like(x, -1)
    _roundtrip[(1, )](x, y, gather, scatter, 32, 128, False, num_warps=4)
    expected = torch.full_like(x, -1)
    expected[scatter.long()] = x[gather.long()]
    torch.testing.assert_close(y, expected, atol=0, rtol=0)
