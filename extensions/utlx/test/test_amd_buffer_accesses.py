"""tlx.buffer_load / buffer_store that do not create the amdg ops themselves.

With offsets that have no explicit layout, or for a cached store without a
trusted explicit layout, the frontend emits a tt.load / tt.store of
``base + offsets``. The stock ConvertToBufferOps leaves some of those global:
offsets it cannot bound, a pointer behind a layout conversion, or a store
OptimizeEpilogue rebuilt. With
``.cv`` / ``.wt`` such an access is volatile, and the backend waits for each
one (``s_waitcnt vmcnt(0)``). utlx-lower-buffer-accesses makes them buffer
ops. Compile-only, for gfx950, so it needs no GPU.
"""

import re

import pytest
import triton
import triton.language as tl
from triton._C.libtriton import amd, ir, passes
from triton.backends.compiler import GPUTarget

from conftest import is_hip_cdna4, tlx

TARGET = GPUTarget("hip", "gfx950", 64)
BLOCK = tl.constexpr(256)


def _compile(fn, signature, num_warps=4):
    src = triton.compiler.ASTSource(fn=fn, signature=signature, constexprs={})
    return triton.compile(src, target=TARGET, options={"num_warps": num_warps})


def _count(text, op):
    return sum(f"{op} " in line for line in text.splitlines())


def _memory_insts(compiled):
    """The kernel's global_* and buffer_* loads and stores."""
    return [
        line.split(";")[0].strip()
        for line in compiled.asm["amdgcn"].splitlines()
        if line.strip().startswith(("global_load", "global_store",
                                    "buffer_load", "buffer_store"))
    ]


# Words of a scratch region at a runtime stride, as a mailbox reads and writes
# them: ConvertToBufferOps cannot bound `i * stride`.
SIGNATURE = {"scratch": "*i32", "region": "i32", "stride": "i32", "n": "i32"}


@triton.jit
def _strided_words(scratch, region, stride, n):
    words = scratch + region
    i = tl.arange(0, BLOCK)
    w = tlx.buffer_load(words, i * stride, mask=i < n, other=0, cache=".cv")
    tlx.buffer_store(w + 1, words, i * stride + 1, cache=".wt")


@triton.jit
def _strided_words_plain(scratch, region, stride, n):
    words = scratch + region
    i = tl.arange(0, BLOCK)
    w = tl.load(words + i * stride, mask=i < n, other=0, cache_modifier=".cv")
    tl.store(words + i * stride + 1, w + 1, cache_modifier=".wt")


def test_unbounded_offsets():
    """Buffer ops, none of them volatile, still bypassing the caches."""
    compiled = _compile(_strided_words, SIGNATURE)
    ttgir = compiled.asm["ttgir"]
    assert _count(ttgir, "amdg.buffer_load") == 1, ttgir
    assert _count(ttgir, "amdg.buffer_store") == 1, ttgir
    assert _count(ttgir, "tt.load") == 0 and _count(ttgir, "tt.store") == 0
    assert "volatile" not in compiled.asm["llir"]
    insts = _memory_insts(compiled)
    assert insts and all(s.startswith("buffer_") for s in insts), insts
    assert all("sc0 sc1" in s for s in insts), insts


def test_plain_ops_untouched():
    """tl.load / tl.store on the same pointers stay global (and volatile)."""
    compiled = _compile(_strided_words_plain, SIGNATURE)
    assert _count(compiled.asm["ttgir"], "amdg.buffer_load") == 0
    assert _count(compiled.asm["ttgir"], "amdg.buffer_store") == 0
    assert "volatile" in compiled.asm["llir"]


def _run_buffer_passes(tmp_path, text):
    """The stretch of uTLX's AMD pipeline around ConvertToBufferOps."""
    path = tmp_path / "input.mlir"
    path.write_text(text)
    ctx = ir.context()
    ir.load_dialects(ctx)
    amd.load_dialects(ctx)
    mod = ir.parse_mlir_module(str(path), ctx)
    pm = ir.pass_manager(ctx)
    passes.plugin.utlx_mark_buffer_accesses(pm, [])
    amd.passes.ttgpuir.add_optimize_epilogue(pm)
    passes.plugin.utlx_mark_buffer_accesses(pm, [])
    amd.passes.ttgpuir.add_convert_to_buffer_ops(pm, "gfx950", False, False)
    passes.plugin.utlx_lower_buffer_accesses(pm, [])
    pm.run(mod, "utlx_buffer_accesses")
    out = mod.str_nodebug()
    assert "utlx.buffer_" not in out  # the marks are spent
    return out


def _alias(out, definition):
    """The name the printer gave the layout starting with ``definition``."""
    return re.search(rf"^(#\w+) = {re.escape(definition)}", out,
                     re.MULTILINE).group(1)


# The base's tt.pointer_range bounds the offsets, but a layout conversion sits
# between the addptr and the store (RemoveLayoutConversions leaves one when the
# stored value comes from another layout). Two accesses to leave alone: an
# unmarked store (a plain tl.store) and a marked load whose pointer is not
# `splat(base) + offsets`.
CONVERTED_POINTER = """
#b1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
#b4 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @f(%base: !tt.ptr<i32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}, %v: tensor<256xi32, #b4>, %ptrs: tensor<256x!tt.ptr<i32>, #b1>) -> tensor<256xi32, #b1> {
    %r = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #b1>
    %s = tt.splat %base : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>, #b1>
    %p = tt.addptr %s, %r {utlx.buffer_ptr} : tensor<256x!tt.ptr<i32>, #b1>, tensor<256xi32, #b1>
    %pc = ttg.convert_layout %p : tensor<256x!tt.ptr<i32>, #b1> -> tensor<256x!tt.ptr<i32>, #b4>
    tt.store %pc, %v {cachePolicy = #tt.cache_policy<cache_modifier = wt, eviction_policy = evict_normal>} : tensor<256x!tt.ptr<i32>, #b4>
    %u = tt.addptr %s, %r : tensor<256x!tt.ptr<i32>, #b1>, tensor<256xi32, #b1>
    %uc = ttg.convert_layout %u : tensor<256x!tt.ptr<i32>, #b1> -> tensor<256x!tt.ptr<i32>, #b4>
    tt.store %uc, %v {cachePolicy = #tt.cache_policy<cache_modifier = wt, eviction_policy = evict_normal>} : tensor<256x!tt.ptr<i32>, #b4>
    %q = tt.addptr %ptrs, %r {utlx.buffer_ptr} : tensor<256x!tt.ptr<i32>, #b1>, tensor<256xi32, #b1>
    %x = tt.load %q {cachePolicy = #tt.cache_policy<cache_modifier = cv, eviction_policy = evict_normal>} : tensor<256x!tt.ptr<i32>, #b1>
    tt.return %x : tensor<256xi32, #b1>
  }
}
"""


def test_pointer_behind_conversion(tmp_path):
    """Only the marked store becomes a buffer op, its offsets converted to
    its layout, with the contiguity ConvertToBufferOps would give it."""
    out = _run_buffer_passes(tmp_path, CONVERTED_POINTER)
    b4 = _alias(out, "#ttg.blocked<{sizePerThread = [4]")
    stores = [s for s in out.splitlines() if "amdg.buffer_store " in s]
    assert len(stores) == 1, out
    assert "cache_modifier = wt" in stores[0], out
    assert "contiguity = 4 : i32" in stores[0], out
    assert stores[0].endswith(f"tensor<256xi32, {b4}>"), out
    assert f"-> tensor<256xi32, {b4}>" in out  # the offsets, converted
    assert _count(out, "tt.store") == 1 and _count(out, "tt.load") == 1, out


# An MFMA result stored through a blocked layout. OptimizeEpilogue drops the
# round trip and rebuilds the store, without its attributes, on a converted
# pointer (on gfx950 in a permlane-swap linear layout).
EPILOGUE = """
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 4], warpsPerCTA = [4, 1], order = [0, 1]}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [4, 1], instrShape = [32, 32, 16], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @f(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}, %acc: tensor<32x32xf32, #mma>, %off: tensor<32x32xi32, #blocked>) {
    %c = ttg.convert_layout %acc : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked>
    %h = arith.truncf %c : tensor<32x32xf32, #blocked> to tensor<32x32xf16, #blocked>
    %s = tt.splat %base : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %p = tt.addptr %s, %off {utlx.buffer_ptr} : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    tt.store %p, %h {cachePolicy = #tt.cache_policy<cache_modifier = wt, eviction_policy = evict_normal>} : tensor<32x32x!tt.ptr<f16>, #blocked>
    tt.return
  }
}
"""


def test_epilogue_store(tmp_path):
    """The rebuilt store is found again and becomes a buffer op."""
    out = _run_buffer_passes(tmp_path, EPILOGUE)
    stores = [s for s in out.splitlines() if "amdg.buffer_store " in s]
    assert len(stores) == 1, out
    assert "cache_modifier = wt" in stores[0], out
    assert "#blocked" not in stores[0], out  # the store's own layout
    assert _count(out, "tt.store") == 0, out


<<<<<<< HEAD
@triton.jit
def _copy_contiguous_rows(src, dst, stride, COLS: tl.constexpr,
                          WIDTH: tl.constexpr):
    row = tl.program_id(0) * 8 + tl.arange(0, 8)
    col = tl.arange(0, COLS)
    offsets = row[:, None] * stride + col[None, :]
    vals = tlx.buffer_load(src, offsets, contiguity=WIDTH)
    tl.store(dst + row[:, None] * COLS + col[None, :], vals)


def _compile_contiguous_rows(cols, width):
    src = triton.compiler.ASTSource(fn=_copy_contiguous_rows,
                                    signature={
                                        "src": "*fp32",
                                        "dst": "*fp32",
                                        "stride": "i32"
                                    },
                                    constexprs={
                                        "COLS": cols,
                                        "WIDTH": width
                                    })
    return triton.compile(src, target=TARGET, options={"num_warps": 4})


def test_implicit_layout_establishes_full_contiguity():
    compiled = _compile_contiguous_rows(512, 8)
    ttgir = compiled.asm["ttgir"]
    layout = _alias(ttgir, "#ttg.blocked<{sizePerThread = [1, 8]")
    loads = [
        line for line in ttgir.splitlines() if "amdg.buffer_load " in line
    ]
    assert len(loads) == 1 and f", {layout}>" in loads[0], ttgir
    assert "contiguity = 4 : i32" in loads[0], ttgir
    assert "buffer_load_dwordx4" in compiled.asm["amdgcn"]


def test_implicit_layout_rejects_unavailable_contiguity(capfd):
    # 8 x 32 over 4 wave64 warps leaves only one element per thread in the
    # compiler's blocked layout policy.
    with pytest.raises(RuntimeError):
        _compile_contiguous_rows(32, 8)
    assert "buffer_load contiguity 8 cannot be established" in capfd.readouterr(
    ).err


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950 hardware")
@pytest.mark.parametrize("width", [2, 8])
def test_implicit_contiguity_strided_rows(device, width):
    import torch

    stride, cols = 1894, 512
    src = torch.arange(16 * stride, device=device,
                       dtype=torch.float32).reshape(16, stride)
    dst = torch.empty((16, cols), device=device, dtype=src.dtype)
    _copy_contiguous_rows[(2, )](src, dst, stride, cols, width, num_warps=4)
    torch.testing.assert_close(dst, src[:, :cols], atol=0, rtol=0)
=======
# Eight adjacent registers per thread, 256 threads. XOR swaps whole groups
# rather than elements within a group, and keeps destinations disjoint.
STORE_RUNS = tl.constexpr(
    tlx.layout(
        shape=((2, ) * 8, (2, ) * 3),
        stride=((8, 16, 32, 64, 128, 256, 512, 1024), (1, 2, 4)),
    ))


@triton.jit
def _cached_store(dst, active_groups, width: tl.constexpr,
                  masked: tl.constexpr):
    i = tl.arange(0, 2048)
    offsets = tlx.require_layout(i ^ 8, STORE_RUNS)
    values = tlx.require_layout(i, STORE_RUNS)
    if masked:
        tlx.buffer_store(values,
                         dst,
                         offsets,
                         mask=i // 8 < active_groups,
                         cache=".wt",
                         contiguity=width)
    else:
        tlx.buffer_store(values, dst, offsets, cache=".wt", contiguity=width)


def _compile_cached_store(width, masked):
    src = triton.compiler.ASTSource(
        fn=_cached_store,
        signature={
            "dst": "*i32",
            "active_groups": "i32",
            "width": "constexpr",
            "masked": "constexpr"
        },
        constexprs={
            "width": width,
            "masked": masked
        },
    )
    return triton.compile(src, target=TARGET, options={"num_warps": 4})


@pytest.mark.parametrize("width,masked", [(4, False), (8, True)])
def test_cached_store_keeps_register_groups(width, masked):
    compiled = _compile_cached_store(width, masked)
    ttgir = compiled.asm["ttgir"]
    stores = [
        line for line in ttgir.splitlines() if "amdg.buffer_store " in line
    ]
    assert len(stores) == 1, stores
    store = stores[0]
    layout = re.search(r"-> tensor<2048xi32, (#\w+)>", store)
    assert layout, store
    # Check actual register ownership, not the marker or instruction width:
    # the old blocked layout also emitted dwordx4, but only held groups of four.
    assert (
        f"{layout[1]} = #ttg.linear<{{register = [[1], [2], [4]], lane = [[8],"
        in ttgir), ttgir
    assert "cache_modifier = wt" in store, store
    assert "contiguity = 4 : i32" in store, store
    insts = _memory_insts(compiled)
    assert len(insts) == 2 and all(
        s.startswith("buffer_store_dwordx4") and "sc0 sc1" in s
        for s in insts), insts


def test_cached_store_rejects_group_larger_than_layout(capfd):
    with pytest.raises(RuntimeError, match="PassManager::run failed"):
        _compile_cached_store(16, False)
    assert "contiguity 16 must divide the explicit layout's 8 elements" in (
        capfd.readouterr().err)


def test_cached_store_masked_values():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or (
            triton.runtime.driver.active.get_current_target().arch
            != "gfx950"):
        pytest.skip("Requires gfx950")
    dst = torch.full((2048, ), -1, dtype=torch.int32, device="cuda")
    i = torch.arange(2048, dtype=torch.int32, device=dst.device)
    _cached_store[(1, )](dst, 127, 8, True, num_warps=4)
    src = i ^ 8
    torch.testing.assert_close(dst, torch.where(src // 8 < 127, src, -1))
>>>>>>> 07340da ([uTLX][AMD] Preserve the register groups of cached buffer stores)
