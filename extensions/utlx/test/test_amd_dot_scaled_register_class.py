"""Offline gfx950 codegen coverage for the scaled-dot register class hint."""

import re

import pytest
import triton
import triton.language as tl
import utlx_plugin as tlx
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler.errors import CompilationError


@triton.jit
def _scaled_dot(a_ptr, a_scale_ptr, b_ptr, b_scale_ptr, out_ptr,
                A_FORMAT: tl.constexpr, REGISTER_CLASS: tl.constexpr):
    rows = tl.arange(0, 64)
    cols = tl.arange(0, 64)
    k = tl.arange(0, 128)
    groups = tl.arange(0, 4)
    a = tl.load(a_ptr + rows[:, None] * 128 + k[None, :])
    b = tl.load(b_ptr + k[:, None] * 64 + cols[None, :])
    if A_FORMAT == "bf16":
        a_scale = None
    else:
        a_scale = tl.load(a_scale_ptr + rows[:, None] * 4 + groups[None, :])
    b_scale = tl.load(b_scale_ptr + cols[:, None] * 4 + groups[None, :])
    acc = tl.full((64, 64), 0, tl.float32)
    for _ in range(2):
        acc = tlx.dot_scaled(a,
                             a_scale,
                             A_FORMAT,
                             b,
                             b_scale,
                             "e4m3",
                             acc,
                             register_class=REGISTER_CLASS)
    tl.store(out_ptr + rows[:, None] * 64 + cols[None, :], acc)


def _compile(a_format, register_class, target=GPUTarget("hip", "gfx950", 64)):
    source = ASTSource(
        _scaled_dot,
        signature={
            "a_ptr": "*bf16" if a_format == "bf16" else "*u8",
            "a_scale_ptr": "*u8",
            "b_ptr": "*u8",
            "b_scale_ptr": "*u8",
            "out_ptr": "*fp32",
            "A_FORMAT": "constexpr",
            "REGISTER_CLASS": "constexpr",
        },
        constexprs={
            "A_FORMAT": a_format,
            "REGISTER_CLASS": register_class
        },
    )
    return triton.compile(source, target=target)


@pytest.mark.parametrize("a_format", ["e4m3", "bf16"])
@pytest.mark.parametrize("register_class,expected", [("agpr", "a"),
                                                     ("vgpr", "v")])
def test_scaled_dot_pin_survives_amd_matmul(a_format, register_class,
                                            expected):
    # FP8 x FP8 uses native scaled MFMA; BF16 x FP8 decomposes to a BF16 dot.
    asm = _compile(a_format, register_class).asm
    opcode = "tt.dot" if a_format == "bf16" else "tt.dot_scaled"
    assert re.search(
        rf'{re.escape(opcode)}\s.*amdg\.cd_regclass = "{expected}"',
        asm["ttgir"])
    mfma = "v_mfma_f32_" if a_format == "bf16" else "v_mfma_scale_f32_"
    destinations = re.findall(rf"^\s*{mfma}\S+\s+([av])\[", asm["amdgcn"],
                              re.M)
    assert destinations and set(destinations) == {expected}


def test_scaled_dot_default_does_not_pin():
    asm = _compile("e4m3", None).asm
    assert "v_mfma_scale_f32_" in asm["amdgcn"]
    assert "amdg.cd_regclass" not in asm["ttgir"]


def test_scaled_dot_rejects_unknown_register_class():
    with pytest.raises(CompilationError, match="register_class must be"):
        _compile("e4m3", "sgpr")


def test_scaled_dot_rejects_register_class_on_nvidia():
    with pytest.raises(CompilationError, match="only supported on AMD"):
        _compile("e4m3", "agpr", GPUTarget("cuda", 100, 32))
