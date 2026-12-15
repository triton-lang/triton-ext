"""AMD buffer loads called through JIT helpers with mixed offset layouts."""

import re

import pytest
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

import utlx_plugin  # noqa: F401  registers the TLX builtins
import triton.language.extra.tlx as tlx

ROWS, COLS = 128, 16
TILE_SIZE = tl.constexpr(ROWS * COLS)
PACKED_LAYOUT: tl.constexpr = tlx.layout(
    shape=((2, ) * 8, (2, ) * 3),
    stride=((4, 8, 16, 32, 64, 128, 256, 512), (1, 2, 1024)),
)
OTHER_LAYOUT: tl.constexpr = tlx.layout(
    shape=((2, ) * 8, (2, ) * 3),
    stride=((4, 8, 16, 32, 64, 128, 256, 1024), (1, 2, 512)),
)
TARGET = GPUTarget("hip", "gfx950", 64)


@triton.jit
def _copy_tile(x_ptr, y_ptr, offsets, shift, SHIFT: tl.constexpr):
    if SHIFT:
        offsets = offsets + shift
    values = tlx.buffer_load(x_ptr, offsets, contiguity=4)
    tl.store(y_ptr + offsets, values)


@triton.jit
def _packed_offsets_helper(x_ptr, y_ptr, shift, SHIFT: tl.constexpr):
    # In the pinned layout, the first two register bits span the last two
    # tensor dimensions and give each thread a contiguous run of four bytes.
    offsets = (tl.arange(0, 128)[:, None, None, None] * 16 +
               tl.arange(0, 4)[None, :, None, None] * 4 +
               tl.arange(0, 2)[None, None, :, None] * 2 +
               tl.arange(0, 2)[None, None, None, :])
    _copy_tile(x_ptr, y_ptr,
               tlx.require_layout(offsets, PACKED_LAYOUT, pin=True), shift,
               SHIFT)


@triton.jit
def _mixed_layout_helper(x_ptr, y_ptr, shift, SHIFT: tl.constexpr,
                         PLAIN_FIRST: tl.constexpr):
    offsets = tl.arange(0, 128)[:, None] * 16 + tl.arange(0, 16)[None, :]
    if PLAIN_FIRST:
        _copy_tile(x_ptr, y_ptr, offsets, shift, SHIFT)
    _copy_tile(x_ptr + TILE_SIZE, y_ptr + TILE_SIZE,
               tlx.require_layout(offsets, PACKED_LAYOUT, pin=True), shift,
               SHIFT)
    if not PLAIN_FIRST:
        _copy_tile(x_ptr, y_ptr, offsets, shift, SHIFT)


@triton.jit
def _two_explicit_layouts_helper(x_ptr, y_ptr, shift):
    offsets = tl.arange(0, 128)[:, None] * 16 + tl.arange(0, 16)[None, :]
    _copy_tile(x_ptr, y_ptr, tlx.require_layout(offsets, PACKED_LAYOUT), shift,
               True)
    _copy_tile(x_ptr + TILE_SIZE, y_ptr + TILE_SIZE,
               tlx.require_layout(offsets, OTHER_LAYOUT), shift, True)


def _compile(fn, **constexprs):
    src = ASTSource(fn, {
        "x_ptr": "*u8",
        "y_ptr": "*u8",
        "shift": "i32"
    }, constexprs)
    return triton.compile(src, target=TARGET, options={"num_warps": 4})


def _buffer_loads(compiled):
    return [
        line for line in compiled.asm["ttgir"].splitlines()
        if "amdg.buffer_load " in line
    ]


@pytest.mark.parametrize("shift", [False, True])
def test_packed_offset_register_group(shift):
    compiled = _compile(_packed_offsets_helper, SHIFT=shift)
    loads = _buffer_loads(compiled)
    assert len(loads) == 1, loads
    assert "utlx.buffer_layout" in loads[0] and "contiguity = 4" in loads[0]
    assert re.search(r"\bbuffer_load_dword\b", compiled.asm["amdgcn"])


@pytest.mark.parametrize("shift", [False, True])
@pytest.mark.parametrize("plain_first", [False, True])
def test_one_helper_called_with_explicit_and_plain_offsets(shift, plain_first):
    compiled = _compile(_mixed_layout_helper,
                        SHIFT=shift,
                        PLAIN_FIRST=plain_first)
    loads = _buffer_loads(compiled)
    assert len(loads) == 2, loads
    pinned = [line for line in loads if "utlx.buffer_layout" in line]
    assert len(pinned) == 1 and "contiguity = 4" in pinned[0], loads
    assert re.search(r"\bbuffer_load_dword\b", compiled.asm["amdgcn"])


def test_one_helper_called_with_two_explicit_layouts():
    loads = _buffer_loads(_compile(_two_explicit_layouts_helper))
    assert len(loads) == 2, loads
    assert all("contiguity = 4" in line for line in loads), loads
    encodings = [
        re.search(r"utlx\.buffer_layout = (#\w+)", line) for line in loads
    ]
    assert all(encodings), loads
    assert len({match.group(1) for match in encodings}) == 2, loads


@pytest.mark.parametrize("shift", [0, 4])
def test_mixed_helper_results_on_gfx950(shift):
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires an AMD GPU")
    if triton.runtime.driver.active.get_current_target().arch != "gfx950":
        pytest.skip("requires gfx950")
    n = 2 * TILE_SIZE.value + shift
    x = torch.randint(0, 256, (n, ), device="cuda", dtype=torch.uint8)
    y = torch.zeros_like(x)
    _mixed_layout_helper[(1, )](x, y, shift, bool(shift), True, num_warps=4)
    torch.testing.assert_close(y[shift:], x[shift:])
    assert torch.count_nonzero(y[:shift]).item() == 0
