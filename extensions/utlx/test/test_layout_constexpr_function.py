"""AMD register layouts built outside a jit body.

Fork TLX kernels build ``tlx.amd_mfma_layout`` / ``tlx.dot_operand_layout`` in
``@triton.constexpr_function`` helpers and in ``x: tl.constexpr = ...``
assignments, as uTLX already allows for ``tlx.slice_layout``. The compile-only
tests target gfx950 and need no GPU.
"""

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget

from conftest import DEVICE, is_hip, tlx

TARGET = GPUTarget("hip", "gfx950", 64)


@triton.constexpr_function
def _mma():
    return tlx.amd_mfma_layout(version=4,
                               instr_shape=[16, 16, 128],
                               transposed=True,
                               warps_per_cta=[1, 4])


@triton.jit
def _pinned_rhs_offsets(X, Y):
    # As tlx.ops.tpmoe_mxfp4's _b_offsets: offsets pinned to an MFMA operand.
    b_op: tl.constexpr = tlx.dot_operand_layout(1, _mma(), k_width=16)
    off = tl.arange(0, 128)[:, None] * 64 + tl.arange(0, 64)[None, :]
    v = tlx.require_layout(tl.load(X + off), b_op)
    tl.store(Y + off, v + 1)


@triton.jit
def _pinned_acc(X, Y):
    acc: tl.constexpr = _mma()
    off = tl.arange(0, 64)[:, None] * 64 + tl.arange(0, 64)[None, :]
    v = tlx.require_layout(tl.load(X + off), acc)
    tl.store(Y + off, v * 2)


def _compile(fn):
    src = triton.compiler.ASTSource(fn=fn,
                                    signature={
                                        "X": "*i32",
                                        "Y": "*i32"
                                    },
                                    constexprs={})
    return triton.compile(src, target=TARGET, options={"num_warps": 4})


def test_layouts_build_outside_jit():
    mma = tlx.amd_mfma_layout(4, [16, 16, 128], True, [1, 4])
    op = tlx.dot_operand_layout(1, mma, k_width=16)
    assert op.parent is mma and op.k_width == 16 and op.op_idx == 1


def test_default_warp_grid_needs_jit():
    with pytest.raises(ValueError, match="warps_per_cta"):
        tlx.amd_mfma_layout(4, [16, 16, 128])


def test_dot_operand_of_mfma_needs_k_width():
    mma = tlx.amd_mfma_layout(4, [16, 16, 128], True, [1, 4])
    with pytest.raises(ValueError, match="k_width"):
        tlx.dot_operand_layout(0, mma)


@pytest.mark.parametrize("kernel, encoding", [
    (_pinned_rhs_offsets, "#ttg.dot_op<{opIdx = 1"),
    (_pinned_acc, "#ttg.amd_mfma<{version = 4"),
])
def test_compiles(kernel, encoding):
    # The layout is required at TTIR; later passes may drop the conversion of
    # these elementwise kernels.
    compiled = _compile(kernel)
    assert encoding in compiled.asm["ttir"]
    assert compiled.asm["amdgcn"]


@pytest.mark.skipif(not is_hip(), reason="Requires an AMD GPU")
@pytest.mark.parametrize("kernel, rows, fn", [
    (_pinned_rhs_offsets, 128, lambda x: x + 1),
    (_pinned_acc, 64, lambda x: x * 2),
])
def test_values(kernel, rows, fn):
    x = torch.randint(-1000,
                      1000, (rows, 64),
                      device=DEVICE,
                      dtype=torch.int32)
    y = torch.empty_like(x)
    kernel[(1, )](x, y, num_warps=4)
    torch.testing.assert_close(y, fn(x), rtol=0, atol=0)
