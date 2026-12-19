"""
Two-dimensional Elementwise
===========================

In this tutorial, you will write a kernel that adds two matrices tile by tile.

In doing so, you will learn about:

* Indexing a 2D tile with `tl.arange` and `None`.

* Launching a 2D kernel over a grid of tiles.

"""

# %%
# Compute Kernel
# --------------

import torch

import triton
import triton.language as tl

DEVICE = triton.runtime.driver.active.get_active_torch_device()


@triton.jit
def add_2d_kernel(x_ptr, y_ptr, output_ptr, M, N, BLOCK_M: tl.constexpr,
                  BLOCK_N: tl.constexpr):
    # Axis 0 of the grid advances fastest. Moving along a row first keeps
    # consecutive programs close in memory.
    offs_m = tl.program_id(axis=1) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(axis=0) * BLOCK_N + tl.arange(0, BLOCK_N)
    # Broadcast the row and column offsets to a BLOCK_M x BLOCK_N tile.
    offsets = offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(output_ptr + offsets, x + y, mask=mask)


def add_2d(x: torch.Tensor, y: torch.Tensor):
    output = torch.empty_like(x)
    M, N = x.shape

    def grid(meta):
        return (triton.cdiv(N,
                            meta['BLOCK_N']), triton.cdiv(M, meta['BLOCK_M']))

    add_2d_kernel[grid](x, y, output, M, N, BLOCK_M=64, BLOCK_N=64)
    return output


# %%
# The mask handles matrices whose size is not a multiple of the tile size.

torch.manual_seed(0)
x = torch.rand((500, 700), device=DEVICE)
y = torch.rand((500, 700), device=DEVICE)
output_torch = x + y
output_triton = add_2d(x, y)
print(output_torch)
print(output_triton)
print(f'The maximum difference between torch and triton is '
      f'{torch.max(torch.abs(output_torch - output_triton))}')

# %%
# Benchmark
# ---------


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['size'],
        x_vals=[2**i for i in range(7, 14, 1)],
        x_log=True,
        line_arg='provider',
        line_vals=['triton', 'torch'],
        line_names=['Triton', 'Torch'],
        styles=[('blue', '-'), ('green', '-')],
        ylabel='GB/s',
        plot_name='elementwise-2d-performance',
        args={},
    ))
def benchmark(size, provider):
    x = torch.rand((size, size), device=DEVICE, dtype=torch.float32)
    y = torch.rand((size, size), device=DEVICE, dtype=torch.float32)
    quantiles = [0.5, 0.2, 0.8]
    if provider == 'torch':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: x + y,
                                                     quantiles=quantiles)
    if provider == 'triton':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: add_2d(x, y),
                                                     quantiles=quantiles)

    def gbps(ms):
        return 3 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)

    return gbps(ms), gbps(max_ms), gbps(min_ms)


# %%
# Pass `print_data=True` to see the numbers, `show_plots=True` to plot them,
# and/or `save_path='/path/to/results/'` to save them along with raw CSV data:
benchmark.run(print_data=True, show_plots=True)
