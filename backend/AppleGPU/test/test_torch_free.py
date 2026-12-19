"""The backend must import and dispatch without torch installed. Torch is
hidden from a subprocess with a meta-path finder that refuses it, which is
what a real torch-less install looks like to Triton (no `torch` key in
sys.modules)."""

import importlib.util
import subprocess
import sys
import textwrap

import pytest

_NO_TORCH_PRELUDE = textwrap.dedent("""
    import sys, importlib.abc

    class _NoTorch(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname == 'torch' or fullname.startswith('torch.'):
                raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
            return None

    sys.meta_path.insert(0, _NoTorch())
""")


def _run_without_torch(body):
    got = subprocess.run(
        [sys.executable, "-c", _NO_TORCH_PRELUDE + textwrap.dedent(body)],
        capture_output=True,
        text=True,
        timeout=600)
    assert got.returncode == 0, got.stdout + got.stderr
    return got.stdout


def test_import_triton_without_torch():
    out = _run_without_torch("""
        import triton
        import triton_apple_backend.driver as d
        assert 'torch' not in sys.modules
        print('apple' in triton.backends.backends)
    """)
    assert out.strip() == "True"


@pytest.mark.skipif(sys.platform != "darwin", reason="needs Metal")
@pytest.mark.skipif(
    importlib.util.find_spec("triton_apple_backend.metal_native") is None,
    reason="metal_native is not built")
def test_dispatch_without_torch():
    out = _run_without_torch("""
        import numpy as np
        import triton
        import triton.language as tl
        from triton.runtime import driver
        from triton_apple_backend import metal_native
        from triton_apple_backend.driver import _NativeRuntime, _runtime

        assert type(driver.active).__name__ == 'MetalDriver'
        assert isinstance(_runtime(), _NativeRuntime)

        @triton.jit
        def add(x_ptr, y_ptr, out_ptr, n, scale, BLOCK: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            x = tl.load(x_ptr + offs, mask=mask)
            y = tl.load(y_ptr + offs, mask=mask)
            tl.store(out_ptr + offs, (x + y) * scale, mask=mask)

        @triton.jit
        def show(x_ptr):
            tl.device_print("v", tl.load(x_ptr + tl.program_id(0)))

        n = 1000
        x = np.random.rand(n).astype(np.float32)
        y = np.random.rand(n).astype(np.float32)
        out = np.zeros(n, dtype=np.float32)
        grid = (triton.cdiv(n, 256),)

        add[grid](metal_native.wrap(x), metal_native.wrap(y), metal_native.wrap(out), n, 2.0, BLOCK=256)
        metal_native.synchronize()
        assert np.allclose(out, (x + y) * 2.0)

        ob = metal_native.alloc(n * 4, np.dtype('float32'))
        add[grid](metal_native.wrap(x), metal_native.wrap(y), ob, n, 0.5, BLOCK=256)
        assert np.allclose(np.frombuffer(ob, dtype=np.float32), (x + y) * 0.5)

        show[(2,)](metal_native.wrap(np.array([1.5, 2.5], dtype=np.float32)))
        metal_native.synchronize()
        assert 'torch' not in sys.modules
    """)
    assert "v:1.5" in out and "v:2.5" in out


@pytest.mark.skipif(sys.platform != "darwin", reason="needs Metal")
@pytest.mark.skipif(
    importlib.util.find_spec("triton_apple_backend.metal_native") is None,
    reason="metal_native is not built")
def test_address_table_without_torch():
    out = _run_without_torch("""
        import numpy as np
        import triton
        import triton.language as tl
        from triton_apple_backend import metal_native
        from triton_apple_backend.address import address_table, gpu_address

        @triton.jit
        def through(tab, out, n, BLOCK: tl.constexpr):
            e = tl.program_id(0)
            offs = tl.arange(0, BLOCK)
            mask = offs < n
            src = tl.load(tab + e).to(tl.pointer_type(tl.float32))
            tl.store(out + e * n + offs,
                     tl.load(src + offs, mask=mask, other=0.), mask=mask)

        n, experts = 256, 4
        data = [np.arange(i * n, (i + 1) * n, dtype=np.float32)
                for i in range(experts)]
        bufs = []
        for d in data:
            b = metal_native.alloc(n * 4, np.dtype('float32'))
            np.frombuffer(b, dtype=np.float32)[:] = d
            bufs.append(b)

        ob = metal_native.alloc(experts * n * 4, np.dtype('float32'))
        through[(experts,)](address_table(bufs), ob, n, BLOCK=n)
        metal_native.synchronize()
        assert np.array_equal(np.frombuffer(ob, dtype=np.float32),
                              np.concatenate(data))

        assert gpu_address(bufs[0]) != bufs[0].data_ptr()

        assert 'torch' not in sys.modules
        print('ok')
    """)
    assert out.strip() == "ok"


# A host that brings its own memory reaches it through wraps: their addresses
# are read and written through tables like alloc()'d ones, bound or not.
@pytest.mark.skipif(sys.platform != "darwin", reason="needs Metal")
@pytest.mark.skipif(
    importlib.util.find_spec("triton_apple_backend.metal_native") is None,
    reason="metal_native is not built")
def test_wrapped_buffers_behind_addresses_without_torch():
    out = _run_without_torch("""
        import mmap
        import numpy as np
        import triton
        import triton.language as tl
        from triton_apple_backend import metal_native
        from triton_apple_backend.address import address_table

        @triton.jit
        def copy_through_tables(src_tab, dst_tab, bound, n, BLOCK: tl.constexpr):
            e = tl.program_id(0)
            src = tl.load(src_tab + e).to(tl.pointer_type(tl.float32))
            dst = tl.load(dst_tab + e).to(tl.pointer_type(tl.float32))
            for i in range(0, n, BLOCK):
                offs = i + tl.arange(0, BLOCK)
                tl.store(dst + offs, tl.load(src + offs))

        count, n = 2, 2 << 20

        def host(fill):
            m = mmap.mmap(-1, n * 4)
            a = np.frombuffer(m, dtype=np.float32)
            a[:] = fill
            return m, a

        for bind in (False, True):
            src_host = [host(i + 1) for i in range(count)]
            dst_host = [host(0) for _ in range(count)]
            src = [metal_native.wrap(a) for _, a in src_host]
            dst = [metal_native.wrap(a) for _, a in dst_host]
            dummy = metal_native.alloc(4, np.dtype('float32'))
            copy_through_tables[(count,)](address_table(src), address_table(dst),
                                          src[0] if bind else dummy, n, BLOCK=1024)
            metal_native.synchronize()
            for i, (_, a) in enumerate(dst_host):
                assert np.all(a == i + 1), (bind, i)

        assert 'torch' not in sys.modules
        print('ok')
    """)
    assert out.strip() == "ok"


# Buffers reached only through tables, bound to no argument, read and written
# from a later command buffer; the launch keeps them alive until it completes,
# so dropping them right after it is safe.
@pytest.mark.skipif(sys.platform != "darwin", reason="needs Metal")
@pytest.mark.skipif(
    importlib.util.find_spec("triton_apple_backend.metal_native") is None,
    reason="metal_native is not built")
def test_buffers_behind_addresses_without_torch():
    out = _run_without_torch("""
        import numpy as np
        import triton
        import triton.language as tl
        from triton_apple_backend import metal_native
        from triton_apple_backend.address import address_table

        @triton.jit
        def copy_through_tables(src_tab, dst_tab, n, BLOCK: tl.constexpr):
            e = tl.program_id(0)
            src = tl.load(src_tab + e).to(tl.pointer_type(tl.float32))
            dst = tl.load(dst_tab + e).to(tl.pointer_type(tl.float32))
            for i in range(0, n, BLOCK):
                offs = i + tl.arange(0, BLOCK)
                tl.store(dst + offs, tl.load(src + offs))

        count, n = 4, 2 << 20
        for rep in range(3):
            src, dst = [], []
            for i in range(count):
                s = metal_native.alloc(n * 4, np.dtype('float32'))
                np.frombuffer(s, dtype=np.float32)[:] = i + 1 + 10 * rep
                src.append(s)
                dst.append(metal_native.alloc(n * 4, np.dtype('float32')))
            tables = address_table(src), address_table(dst)
            metal_native.synchronize()
            copy_through_tables[(count,)](*tables, n, BLOCK=1024)
            del src
            metal_native.synchronize()
            for i, d in enumerate(dst):
                assert np.all(np.frombuffer(d, dtype=np.float32)
                              == i + 1 + 10 * rep), (rep, i)

        assert 'torch' not in sys.modules
        print('ok')
    """)
    assert out.strip() == "ok"


@pytest.mark.skipif(sys.platform != "darwin", reason="needs Metal")
@pytest.mark.skipif(
    importlib.util.find_spec("triton_apple_backend.metal_native") is None,
    reason="metal_native is not built")
def test_cross_batch_ordering_and_offset_views_without_torch():
    """Issue #192: back-to-back launches across coalesced command-buffer
    boundaries must execute in strict order (via MTLEvent), and MetalBuffer.view
    must bind sub-buffers at byte offsets without copying."""
    out = _run_without_torch("""
        import numpy as np
        import triton
        import triton.language as tl
        from triton_apple_backend import metal_native

        @triton.jit
        def step_affine(x_ptr, y_ptr, n, add_val, BLOCK: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            v = tl.load(x_ptr + offs, mask=mask)
            tl.store(y_ptr + offs, ((v * 3) + add_val) & 0x3fffffff, mask=mask)

        # 40 chained launches cross two 16-dispatch CB boundaries (16->17, 32->33).
        # Non-commutative recurrence catches any overlap or reordering across batches.
        n = 65536
        slab = metal_native.alloc(2 * n * 4, np.dtype('int32'))
        a = slab.view(0, n * 4, np.dtype('int32'))
        b = slab.view(n * 4, n * 4, np.dtype('int32'))
        assert a.offset == 0 and b.offset == n * 4
        assert b.data_ptr() == a.data_ptr() + n * 4
        assert b.gpu_address() == a.gpu_address() + n * 4

        np.frombuffer(a, dtype=np.int32)[:] = 1
        np.frombuffer(b, dtype=np.int32)[:] = 0

        grid = (triton.cdiv(n, 256),)
        expected = 1
        src, dst = a, b
        for step in range(40):
            add_val = (step % 7) + 1
            step_affine[grid](src, dst, n, add_val, BLOCK=256)
            expected = ((expected * 3) + add_val) & 0x3fffffff
            src, dst = dst, src

        got = np.frombuffer(src, dtype=np.int32)
        assert np.all(got == expected), (got[:4], expected)
        assert 'torch' not in sys.modules
        print('ok')
    """)
    assert out.strip() == "ok"
