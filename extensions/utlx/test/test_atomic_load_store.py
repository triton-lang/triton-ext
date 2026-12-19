"""tl.atomic_load / tl.atomic_poll / tl.atomic_store under uTLX (Triton 3.9+).

uTLX converts TTIR to TTGIR with its own copy of ConvertTritonToTritonGPU, so
each Triton op needs a conversion pattern there; and its semantic drops an
explicit register layout from the operands of a memory op, which the
dedicated atomics check in ``_atomic_typechecking_impl``. Compile-only, for
gfx950, so it needs no GPU.
"""

import re

import pytest
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget

from conftest import tlx

pytestmark = pytest.mark.skipif(
    not hasattr(tl, "atomic_store"),
    reason="Needs Triton with tl.atomic_load / atomic_store (3.9+)")

TARGET = GPUTarget("hip", "gfx950", 64)
N = tl.constexpr(512)

# [512] over 4 waves of 64 lanes, 2 consecutive elements per thread.
PAIRS: tl.constexpr = tlx.layout(
    shape=((2, ) * 8, (2, )),
    stride=((2, 4, 8, 16, 32, 64, 128, 256), (1, )),
)


def _compile(fn, signature, num_warps=4):
    src = triton.compiler.ASTSource(fn=fn, signature=signature, constexprs={})
    return triton.compile(src, target=TARGET, options={"num_warps": num_warps})


def _insts(compiled, prefix):
    return [
        line.split(";")[0].strip()
        for line in compiled.asm["amdgcn"].splitlines()
        if line.strip().startswith(prefix)
    ]


@triton.jit
def _store_kernel(y, v):
    i = tl.arange(0, N)
    tl.atomic_store(y + i, tl.load(v + i), sem="relaxed", scope="gpu")


@triton.jit
def _load_kernel(x, y):
    i = tl.arange(0, N)
    tl.store(y + i, tl.atomic_load(x + i, sem="acquire", scope="gpu"))


@triton.jit
def _poll_kernel(flag, y):
    # One flag per lane of a wave: a tensor of pointers, so the op needs a
    # TTGIR encoding (a scalar poll converts without one).
    tl.atomic_poll(flag + tl.arange(0, 64), 1, sem="acquire", scope="gpu")
    i = tl.arange(0, N)
    tl.store(y + i, i)


@pytest.mark.parametrize("kernel, signature, op", [
    (_store_kernel, {
        "y": "*i64",
        "v": "*i64"
    }, "tt.atomic_store"),
    (_load_kernel, {
        "x": "*i32",
        "y": "*i32"
    }, "tt.atomic_load"),
    (_poll_kernel, {
        "flag": "*i32",
        "y": "*i32"
    }, "tt.atomic_poll"),
])
def test_atomic_ops_convert(kernel, signature, op):
    """Each dedicated atomic reaches TTGIR with an encoding and lowers."""
    compiled = _compile(kernel, signature)
    ttgir = compiled.asm["ttgir"]
    assert re.search(rf"{op} .*#", ttgir), ttgir
    assert compiled.asm["amdgcn"]


def test_atomic_store_scope_bits():
    """A relaxed agent-scope store is a plain global store with sc1."""
    stores = _insts(_compile(_store_kernel, {
        "y": "*i64",
        "v": "*i64"
    }), "global_store")
    assert stores and all("sc1" in s for s in stores), stores


@triton.jit
def _pinned_store_kernel(y, v):
    i = tl.arange(0, N)
    at = tlx.require_layout(i, PAIRS)  # an encoded pointer, a plain value
    tl.atomic_store(y + at,
                    tl.load(v + i).to(tl.int64),
                    sem="relaxed",
                    scope="gpu")


@triton.jit
def _pinned_load_kernel(x, y):
    i = tl.arange(0, N)
    at = tlx.require_layout(i, PAIRS)
    tl.store(y + i,
             tl.atomic_load(x + at, mask=at < N, sem="relaxed", scope="gpu"))


@triton.jit
def _pinned_add_kernel(x, v):
    i = tl.arange(0, N)
    at = tlx.require_layout(i, PAIRS)
    tl.atomic_add(x + at, tl.load(v + i), sem="relaxed", scope="gpu")


@pytest.mark.parametrize("kernel, signature", [
    (_pinned_store_kernel, {
        "y": "*i64",
        "v": "*i32"
    }),
    (_pinned_load_kernel, {
        "x": "*i32",
        "y": "*i32"
    }),
    (_pinned_add_kernel, {
        "x": "*i32",
        "v": "*i32"
    }),
])
def test_pinned_layout_atomics(kernel, signature):
    """An atomic whose pointer carries an explicit layout and whose value or
    mask does not still passes the op verifier (value type matches ptr type)."""
    assert _compile(kernel, signature).asm["amdgcn"]


@triton.jit
def _replicated_store_kernel(y, src):
    m = tl.load(src + tl.arange(0, 64)[:, None] * 64 +
                tl.arange(0, 64)[None, :])
    w = tl.sum(m, axis=0)  # a slice layout: every wave holds all 64 values
    pair = (w.to(tl.int64) << 32) | 7
    tl.atomic_store(y + tl.arange(0, 64), pair, sem="relaxed", scope="gpu")


def test_atomic_store_skips_replicated_copies():
    """A store of a value held by every wave stores each element once: one
    64-bit store per thread of one wave (not one per copy)."""
    compiled = _compile(_replicated_store_kernel, {
        "y": "*i64",
        "src": "*i32"
    },
                        num_warps=8)
    stores = _insts(compiled, "global_store")
    assert len(stores) == 1 and "dwordx2" in stores[0], stores
