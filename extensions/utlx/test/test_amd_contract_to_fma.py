"""Float multiply-adds are fused as on the fork, whatever LLVM's vectorizer does."""

import pytest
import torch
import triton
import triton.language as tl

from conftest import DEVICE, is_hip

pytestmark = pytest.mark.skipif(not is_hip(), reason="Requires AMD")

N = 1024


@triton.jit
def _multiply_adds(x_ptr, y_ptr, z_ptr, w_ptr, out_ptr, FUSED: tl.constexpr,
                   N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    z = tl.load(z_ptr + offs)
    w = tl.load(w_ptr + offs)
    if FUSED:
        tl.store(out_ptr + offs, tl.fma(x, y, z * w))
        tl.store(out_ptr + N + offs, tl.fma(-w, x, z))
        tl.store(out_ptr + 2 * N + offs, tl.fma(y, z, -w))
    else:
        tl.store(out_ptr + offs, x * y + z * w)
        # Products of other pairs: CSE would merge equal ones into one product
        # with several users, which is not contracted.
        tl.store(out_ptr + N + offs, z - w * x)
        tl.store(out_ptr + 2 * N + offs, y * z - w)


def _run(fused, **options):
    gen = torch.Generator().manual_seed(0)
    x, y, z, w = (torch.randn(N, generator=gen).to(DEVICE) for _ in range(4))
    out = torch.empty(3 * N, device=DEVICE)
    compiled = _multiply_adds[(1, )](x, y, z, w, out, fused, N, **options)
    return out, compiled.asm["ttgir"]


def test_first_product_is_fused():
    """`x * y + z * w` is fma(x, y, z * w), and a subtract's product is fused
    with the negation the fork's LLVM uses."""
    plain, ttgir = _run(False)
    explicit, _ = _run(True)
    assert torch.equal(plain.view(torch.int32), explicit.view(torch.int32))
    assert ttgir.count("math.fma") == 3, ttgir


def test_nothing_is_fused_without_fp_fusion():
    _, ttgir = _run(False, enable_fp_fusion=False)
    assert "math.fma" not in ttgir, ttgir
