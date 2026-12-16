"""The AMD async-copy diagnostic is exercised without a GPU."""

import pytest

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler.errors import CompilationError


@triton.jit
def _copy(x, y, VOLATILE: tl.constexpr):
    i = tl.arange(0, 256)
    buf = tlx.local_alloc((256, ), tl.float32, 1)
    tile = tlx.local_view(buf, 0)
    token = tlx.async_load(x + i, tile, is_volatile=VOLATILE)
    group = tlx.async_load_commit_group([token])
    wait = tlx.async_load_wait_group(0, [group])
    tl.store(y + i, tlx.local_load(tile, token=wait))


def _compile(volatile):
    return triton.compile(
        ASTSource(_copy,
                  signature={
                      "x": "*fp32",
                      "y": "*fp32",
                      "VOLATILE": "constexpr"
                  },
                  constexprs={"VOLATILE": volatile}),
        target=GPUTarget("hip", "gfx950", 64),
    )


def test_amd_async_copy_rejects_volatile():
    with pytest.raises(
            CompilationError,
            match=(
                "volatile async copy to local is not supported on AMD targets"
            )):
        _compile(True)


def test_amd_async_copy_accepts_nonvolatile():
    assert _compile(False).asm["hsaco"]
