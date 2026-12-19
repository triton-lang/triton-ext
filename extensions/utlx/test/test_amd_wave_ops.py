"""AMD wave-level control and scheduling hints: tlx.warp_any / warp_all (tlx.wave_vote), warp_predicate as a branch
a wavefront skips, amd_sched_barrier / amd_sched_group_barrier / amd_iglp_opt, assume_uniform.

The codegen tests need no GPU; the semantic tests run on a gfx9 GPU (wave64)."""

import re

import pytest
import torch

import triton
import triton.language as tl
from conftest import is_hip, tlx
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

BLOCK, NUM_WARPS = 1024, 4


@triton.jit
def _vote_kernel(X, OUT_ANY, OUT_ALL, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(X + offs)
    a = tlx.warp_any(x > 0)
    b = tlx.warp_all(x > 0)
    tl.store(OUT_ANY + offs, tl.zeros([BLOCK], tl.int32) + a.to(tl.int32))
    tl.store(OUT_ALL + offs, tl.zeros([BLOCK], tl.int32) + b.to(tl.int32))


@triton.jit
def _lazy_kernel(X, Y, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(X + offs)
    y = x
    if tlx.warp_any(x > 100.0):
        y = x * 2.0
    tl.store(Y + offs, y)


@triton.jit
def _double(v):
    return v * 2.0


@triton.jit
def _predicate_kernel(X, Y, Z, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(X + offs)
    y = tlx.warp_predicate(x > 0, x, _double)
    z = tlx.warp_predicate(tlx.warp_any(x > 0), x, _double, wave_uniform=True)
    tl.store(Y + offs, y)
    tl.store(Z + offs, z)


@triton.jit
def _hints_kernel(IDX, X, Y, BLOCK: tl.constexpr):
    i = tlx.assume_uniform(tl.load(IDX))
    p = tlx.assume_uniform(X + i)
    tlx.amd_sched_barrier(0)
    offs = tl.arange(0, BLOCK)
    v = tl.load(p + offs)
    tlx.amd_sched_group_barrier(0x8 | 0x100, 2, 0)
    tlx.amd_iglp_opt(2)
    tl.store(Y + offs, v)


def _compile(fn, signature, constexprs):
    return triton.compile(
        ASTSource(fn, signature=signature, constexprs=constexprs),
        target=GPUTarget("hip", "gfx950", 64),
        options={"num_warps": NUM_WARPS},
    )


def test_wave_vote_lowers_to_ballot_without_shared_memory():
    k = _compile(_vote_kernel, {
        "X": "*fp32",
        "OUT_ANY": "*i32",
        "OUT_ALL": "*i32",
        "BLOCK": "constexpr"
    }, {"BLOCK": BLOCK})
    ttgir = k.asm["ttgir"]
    assert re.search(r'tlx\.wave_vote "any"', ttgir) and re.search(
        r'tlx\.wave_vote "all"', ttgir)
    # The vote reads its predicate in the producer's layout: no conversion (and no barrier) is spent on it.
    assert "ttg.convert_layout" not in ttgir
    assert "llvm.amdgcn.ballot" in k.asm["llir"]
    assert "s_barrier" not in k.asm["amdgcn"]


def test_warp_predicate_is_a_branch():
    k = _compile(_predicate_kernel, {
        "X": "*fp32",
        "Y": "*fp32",
        "Z": "*fp32",
        "BLOCK": "constexpr"
    }, {"BLOCK": BLOCK})
    assert k.asm["ttgir"].count("scf.if") >= 2
    assert k.asm["ttgir"].count("tlx.wave_vote") >= 2


def test_scheduling_hints_and_assume_uniform_emit_rocdl():
    k = _compile(_hints_kernel, {
        "IDX": "*i32",
        "X": "*fp32",
        "Y": "*fp32",
        "BLOCK": "constexpr"
    }, {"BLOCK": BLOCK})
    ttgir, llir = k.asm["ttgir"], k.asm["llir"]
    assert "rocdl.sched.barrier none" in ttgir
    assert re.search(r"rocdl\.sched\.group\.barrier mfma_wmma\|ds_read, 2, 0",
                     ttgir)
    assert "rocdl.iglp.opt 2" in ttgir
    assert ttgir.count("rocdl.readfirstlane") == 2
    for intrinsic in ("sched.barrier", "sched.group.barrier", "iglp.opt",
                      "readfirstlane"):
        assert f"llvm.amdgcn.{intrinsic}" in llir


gpu = pytest.mark.skipif(not is_hip(), reason="needs an AMD GPU")


@gpu
@pytest.mark.parametrize("k", [0, 300, 1023])
def test_wave_vote_is_per_wave(k):
    x = -torch.ones(BLOCK, device="cuda")
    x[k] = 1.0
    out_any = torch.empty(BLOCK, dtype=torch.int32, device="cuda")
    out_all = torch.empty_like(out_any)
    _vote_kernel[(1, )](x, out_any, out_all, BLOCK=BLOCK, num_warps=NUM_WARPS)
    # The predicate's layout gives each wave a contiguous quarter of the block.
    wave = k // (BLOCK // NUM_WARPS)
    expect = torch.zeros(BLOCK, dtype=torch.int32, device="cuda")
    expect[wave * BLOCK // NUM_WARPS:(wave + 1) * BLOCK // NUM_WARPS] = 1
    torch.testing.assert_close(out_any, expect)
    assert out_all.sum() == 0
    x[BLOCK // NUM_WARPS:2 * BLOCK // NUM_WARPS] = 1.0
    _vote_kernel[(1, )](x, out_any, out_all, BLOCK=BLOCK, num_warps=NUM_WARPS)
    assert out_all.sum() == BLOCK // NUM_WARPS


@gpu
def test_lazy_branch_only_runs_in_the_voting_wave():
    x = torch.rand(BLOCK, device="cuda")
    x[700] = 500.0
    y = torch.empty_like(x)
    _lazy_kernel[(1, )](x, y, BLOCK=BLOCK, num_warps=NUM_WARPS)
    expect = x.clone()
    expect[512:768] *= 2
    torch.testing.assert_close(y, expect)


@gpu
def test_warp_predicate_values():
    x = -torch.rand(BLOCK, device="cuda")
    x[5] = 1.0
    y = torch.empty_like(x)
    z = torch.empty_like(x)
    _predicate_kernel[(1, )](x, y, z, BLOCK=BLOCK, num_warps=NUM_WARPS)
    torch.testing.assert_close(y, torch.where(x > 0, 2 * x, x))
    expect = x.clone()
    expect[:BLOCK // NUM_WARPS] *= 2
    torch.testing.assert_close(z, expect)


@gpu
def test_assume_uniform_values():
    idx = torch.tensor([17], dtype=torch.int32, device="cuda")
    x = torch.randn(BLOCK + 64, device="cuda")
    y = torch.empty(BLOCK, device="cuda")
    _hints_kernel[(1, )](idx, x, y, BLOCK=BLOCK, num_warps=NUM_WARPS)
    torch.testing.assert_close(y, x[17:17 + BLOCK])
