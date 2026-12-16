"""Small Hopper and Blackwell TMA-to-MMA tests on stock Triton with uTLX."""

from contextvars import copy_context

import pytest

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from conftest import tlx


@triton.jit
def _tma_matmul(a, b, out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                BLACKWELL: tl.constexpr):
    a_desc = tl.make_tensor_descriptor(a, [M, K], [K, 1], [M, K])
    b_desc = tl.make_tensor_descriptor(b, [K, N], [N, 1], [K, N])
    a_tile = tlx.local_alloc((M, K), tl.float16, 1)
    b_tile = tlx.local_alloc((K, N), tl.float16, 1)

    ready = tlx.alloc_barriers(num_barriers=1, arrive_count=1)
    tlx.barrier_expect_bytes(ready[0], (M * K + K * N) * 2)
    tlx.async_descriptor_load(a_desc, a_tile[0], [0, 0], ready[0])
    tlx.async_descriptor_load(b_desc, b_tile[0], [0, 0], ready[0])
    tlx.barrier_wait(ready[0], 0)

    if BLACKWELL:
        acc = tlx.local_alloc((M, N), tl.float32, 1, tlx.storage_kind.tmem)
        done = tlx.alloc_barriers(num_barriers=1, arrive_count=1)
        tlx.async_dot(a_tile[0],
                      b_tile[0],
                      acc[0],
                      use_acc=False,
                      mBarriers=[done[0]])
        tlx.barrier_wait(done[0], 0)
        result = tlx.local_load(acc[0])
    else:
        result = tlx.async_dot(a_tile[0], b_tile[0])
        result = tlx.async_dot_wait(0, result)

    offsets = tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]
    tl.store(out + offsets, result)


@pytest.mark.parametrize("arch, blackwell, mma", [
    (90, False, "wgmma.mma_async"),
    (100, True, "tcgen05.mma"),
])
def test_tma_matmul_codegen(arch, blackwell, mma):
    source = ASTSource(
        fn=_tma_matmul,
        signature={
            "a": "*fp16",
            "b": "*fp16",
            "out": "*fp32",
            "M": "constexpr",
            "N": "constexpr",
            "K": "constexpr",
            "BLACKWELL": "constexpr"
        },
        constexprs={
            "M": 128,
            "N": 64,
            "K": 32,
            "BLACKWELL": blackwell
        },
    )
    compiled = triton.compile(source,
                              target=GPUTarget("cuda", arch, 32),
                              options={"num_warps": 4})
    ttgir = compiled.asm["ttgir"]
    assert ttgir.count("ttng.async_tma_copy_global_to_local") == 2, ttgir
    assert mma in compiled.asm["ptx"]


def test_tma_matmul_matches_torch():
    torch = pytest.importorskip("torch")
    if torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires NVIDIA CUDA")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) not in ((9, 0), (10, 0), (10, 3)):
        pytest.skip("requires Hopper or datacenter Blackwell")

    m, n, k = 128, 64, 32
    device = torch.device("cuda")
    a = ((torch.arange(m * k, device=device) % 7) - 3).to(torch.float16)
    b = ((torch.arange(k * n, device=device) % 11) - 5).to(torch.float16)
    a, b = a.reshape(m, k), b.reshape(k, n)
    out = torch.full((m, n), float("nan"), device=device, dtype=torch.float32)

    def launch():
        triton.set_allocator(lambda size, alignment, stream: torch.empty(
            size, device=device, dtype=torch.int8))
        _tma_matmul[(1, )](a,
                           b,
                           out,
                           M=m,
                           N=n,
                           K=k,
                           BLACKWELL=(major == 10),
                           num_warps=4)

    # The device-side descriptors need scratch; leave the caller's allocator alone.
    copy_context().run(launch)
    torch.testing.assert_close(out, (a @ b).float(), rtol=0, atol=0)
