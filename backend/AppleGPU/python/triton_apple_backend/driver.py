"""Apple GPU Triton backend driver. Dispatch pipeline:
  metallib bytes -> metal_torch.load_metallib(bytes) -> MetalLibrary.get_function(name)
  -> MetalKernel (PSO) -> kernel(*tensors, threads=, group_size=)
"""

import functools as _functools
import importlib.util as _importlib_util
import math as _math
import os as _os
import re as _re
import struct as _struct
import subprocess as _subprocess
import time as _time
import warnings as _warnings
from triton.backends import driver as _tt_driver
from triton.backends.driver import DriverBase, decompose_descriptor, expand_signature
from triton.runtime.errors import OutOfResources
from triton.tools.tensor_descriptor import TensorDescriptor
from triton_apple_backend.device_assert import check_landed as _check_landed
from triton_apple_backend.device_assert import check_pending as _check_pending
from triton_apple_backend.device_assert import defer as _defer_asserts
from triton_apple_backend.device_assert import parse_assert_layout
from triton_apple_backend.device_print import format_records, parse_print_layout
from triton_apple_backend.hw_constants import TARGET as _TARGET
from triton_apple_backend.hw_constants import TG_BUDGET_BYTES as _TG_BUDGET_BYTES
from triton_apple_backend.hw_constants import WARP_SIZE as _WARP_SIZE
from triton_apple_backend.tables import SCALAR_PACK_INFO as _SCALAR_PACK_INFO
from triton_apple_backend.tables import TY_TO_CPP as _TY_TO_CPP

_TENSOR_WRAPPER_CLS = None


def _tensor_wrapper_cls():
    global _TENSOR_WRAPPER_CLS
    if _TENSOR_WRAPPER_CLS is None:
        from triton.runtime.jit import TensorWrapper
        _TENSOR_WRAPPER_CLS = TensorWrapper
    return _TENSOR_WRAPPER_CLS


class _TorchDeviceInterface:
    """torch.mps with the `current_device` Triton asks for; MPS has one."""

    def __init__(self, mps):
        self._mps = mps

    def __getattr__(self, name):
        return getattr(self._mps, name)

    def current_device(self):
        return 0


@_functools.lru_cache(maxsize=1)
def _query_gpu_core_count():
    """Query Apple GPU core count via IOKit (`ioreg`), falling back to 10."""
    try:
        out = _subprocess.check_output(
            ["ioreg", "-r", "-d", "1", "-c", "AGXAccelerator"],
            text=True,
            stderr=_subprocess.DEVNULL,
            timeout=2.0,
        )
        m = _re.search(r'"gpu-core-count"\s*=\s*(\d+)', out)
        if m:
            n = int(m.group(1))
            if n > 0:
                return n
    except Exception:
        pass
    return 10


class _TorchRuntime:
    """Zero-copy dispatch of MPS tensors on torch's own MPS stream, through
    metal_torch (linked against libtorch)."""

    def __init__(self):
        import torch
        from triton_apple_backend import metal_torch
        self.torch = torch
        self.metal = metal_torch
        self._device_interface = _TorchDeviceInterface(torch.mps)

    def is_available(self):
        return self.torch.backends.mps.is_available()

    def core_count(self):
        fn = getattr(self.torch._C, '_mps_get_core_count', None)
        if fn is not None:
            try:
                n = int(fn())
                if n > 0:
                    return n
            except Exception:
                pass
        return _query_gpu_core_count()

    def current_stream_id(self):
        cur = getattr(self.torch.mps, 'current_stream', None)
        return int(cur().stream_id) if cur is not None else 0

    def synchronize(self):
        self.torch.mps.synchronize()

    def zeros_i32(self, n):
        return self.torch.zeros(n, dtype=self.torch.int32, device='mps')

    def as_u32(self, buf):
        return buf.cpu().numpy().view('uint32')

    def assert_buffer(self, n):
        return self.metal.alloc_shared(4 * n)

    def peek_u32(self, buf):
        """Host view of a shared buffer, without synchronizing."""
        import numpy as np
        return np.frombuffer(buf, dtype=np.uint32)

    def device_interface(self):
        return self._device_interface

    def active_device(self):
        return self.torch.device("mps", 0)

    def empty_cache(self):
        return self.torch.empty(64 * 1024 * 1024 // 4,
                                dtype=self.torch.int32,
                                device='mps')

    def clear_cache(self, cache):
        cache.zero_()


class _NativeDeviceInterface:

    def __init__(self, metal):
        self._metal = metal

    def synchronize(self):
        self._metal.synchronize()
        _check_pending(_runtime())

    def current_device(self):
        return 0


class _NativeRuntime:
    """Dispatch without torch, through metal_native: its own command queue,
    and pointer arguments are metal_native.MetalBuffer objects (alloc, or
    wrap over numpy / buffer-protocol memory)."""

    def __init__(self):
        from triton_apple_backend import metal_native
        self.metal = metal_native

    def is_available(self):
        return self.metal.is_available()

    def core_count(self):
        return _query_gpu_core_count()

    def current_stream_id(self):
        return 0

    def synchronize(self):
        self.metal.synchronize()

    def zeros_i32(self, n):
        import numpy as np
        return self.metal.alloc(n * 4, np.dtype('int32'))

    def as_u32(self, buf):
        import numpy as np
        return np.frombuffer(buf, dtype=np.uint32)

    def assert_buffer(self, n):
        return self.zeros_i32(n)

    def peek_u32(self, buf):
        return None

    def device_interface(self):
        return _NativeDeviceInterface(self.metal)

    def active_device(self):
        raise RuntimeError("no torch device: torch is not installed")

    def empty_cache(self):
        import numpy as np
        return self.metal.alloc(32 * 1024 * 1024, np.dtype('int32'))

    def clear_cache(self, cache):
        import numpy as np
        np.frombuffer(cache, dtype=np.int32)[:] = 0


_RUNTIME = None


def _importable(name):
    try:
        return _importlib_util.find_spec(name) is not None
    except Exception:
        return False


def _runtime():
    """Use torch when both it and metal_torch are installed, else
    metal_native."""
    global _RUNTIME
    if _RUNTIME is None:
        torch = _importable("torch")
        bridge = _importable("triton_apple_backend.metal_torch")
        if torch and not bridge:
            _warnings.warn(
                "torch is installed but triton_apple_backend was built without "
                "metal_torch: MPS tensors are not accepted, only MetalBuffer. "
                "Rebuild the backend with torch available.",
                RuntimeWarning,
                stacklevel=2)
        _RUNTIME = (_TorchRuntime if torch and bridge else _NativeRuntime)()
        if isinstance(_RUNTIME, _TorchRuntime):
            _check_asserts_on_torch_sync(_RUNTIME)
    return _RUNTIME


def _check_asserts_on_torch_sync(rt):
    mps = rt.torch.mps
    sync = mps.synchronize

    def synchronize(*args, **kwargs):
        sync(*args, **kwargs)
        _check_pending(rt)

    synchronize.__wrapped__ = sync
    mps.synchronize = synchronize


def ty_to_cpp(ty):
    if ty[0] == '*':
        return "void*"
    try:
        return _TY_TO_CPP[ty]
    except KeyError:
        raise KeyError(
            f"ty_to_cpp has no entry for {ty!r}. Scalar kernel-argument types "
            "must appear in BOTH TY_TO_CPP and SCALAR_PACK_INFO in tables.py; "
            f"SCALAR_PACK_INFO {'has' if ty in _SCALAR_PACK_INFO else 'also lacks'} it."
        ) from None


_SETBYTES_LIMIT = 4096


def _is_pointer_type(ty):
    return isinstance(ty, str) and ty.startswith('*')


def _expand_decomposed(signature):
    """expand_signature with every descriptor decomposed. A Triton without
    TensorDescABI takes the TMA metadata and descriptor type instead."""
    abi = getattr(_tt_driver, "TensorDescABI", None)
    if abi is None:
        return expand_signature(signature, None, None)
    return expand_signature(signature, abi.DECOMPOSED)


def _compute_scalar_layout(scalar_types):
    """Returns (total_size, field_offsets), field_offsets[i] the byte offset
    for scalar i in the packed buffer."""
    offsets = []
    current = 0
    for ty in scalar_types:
        info = _SCALAR_PACK_INFO.get(ty)
        if info is None:
            raise ValueError(f"Unknown scalar type for packing: {ty}")
        _, size, align = info
        padding = (align - (current % align)) % align
        current += padding
        offsets.append(current)
        current += size
    return current, offsets


def _f32_to_bf16(val):
    """Round to nearest even, as torch and CUDA do."""
    f = float(val)
    try:
        packed = _struct.pack('<f', f)
    except OverflowError:
        packed = _struct.pack('<f', _math.copysign(_math.inf, f))
    bits = _struct.unpack('<I', packed)[0]
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        return (bits >> 16) | 0x0040
    return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16


def _build_scalar_struct(scalar_types, offsets, total_size):
    """Precompile a single struct.Struct for the common scalar packing path."""
    parts = ['<']
    pos = 0
    for ty, offset in zip(scalar_types, offsets):
        if ty == 'bf16':
            return None
        fmt, size, _ = _SCALAR_PACK_INFO[ty]
        if offset > pos:
            parts.append(f'{offset - pos}x')
        parts.append(fmt)
        pos = offset + size
    if total_size > pos:
        parts.append(f'{total_size - pos}x')
    return _struct.Struct(''.join(parts))


def _pack_scalars(scalar_types,
                  scalar_values,
                  total_size,
                  offsets,
                  fast_struct=None):
    if fast_struct is not None:
        try:
            return fast_struct.pack(*scalar_values)
        except (OverflowError, _struct.error, TypeError):
            pass
    buf = bytearray(total_size)
    for ty, val, offset in zip(scalar_types, scalar_values, offsets):
        fmt, size, _ = _SCALAR_PACK_INFO[ty]
        if ty in ("i1", "u1"):
            _struct.pack_into("<" + fmt, buf, offset, 1 if val else 0)
        elif ty == "bf16":
            _struct.pack_into("<H", buf, offset, _f32_to_bf16(val))
        elif ty in ("fp16", "fp32", "fp64"):
            f = float(val)
            try:
                _struct.pack_into("<" + fmt, buf, offset, f)
            except OverflowError:
                _struct.pack_into("<" + fmt, buf, offset,
                                  _math.copysign(_math.inf, f))
        else:
            # Mask bit patterns to target width so unsigned-range bitmasks
            # (e.g. 0xFFFFFFFF passed to i32) pack cleanly without OverflowError.
            bits = size * 8
            masked = int(val) & ((1 << bits) - 1)
            if ty.startswith("i") and masked >= (1 << (bits - 1)):
                masked -= 1 << bits
            _struct.pack_into("<" + fmt, buf, offset, masked)
    return bytes(buf)


def _flatten_arg(a, out, tw_cls):
    """Recursively flatten an arg value, expanding tuples to leaves."""
    if isinstance(a, tw_cls):
        out.append(a.base)
    elif isinstance(a, TensorDescriptor):
        for elem in decompose_descriptor(a):
            _flatten_arg(elem, out, tw_cls)
    elif isinstance(a, tuple):
        for elem in a:
            _flatten_arg(elem, out, tw_cls)
    else:
        # A tensor stays whole: unwrapping to `a._base` drops
        # storage_offset, which the launcher applies separately via
        # setBuffer:offset:.
        out.append(a)


class _NoCompileFunction:
    """Stands in for a PSO under TRITON_MSL_NO_COMPILE. Thread budget is large
    enough for the launcher's shape checks to pass."""

    max_total_threads_per_threadgroup = 1024

    def __init__(self, name):
        self.name = name


class MetalUtils:
    """Metal GPU utils dispatching via the compiled metal_torch or
    metal_native extension."""

    def __init__(self):
        self._rt = _runtime()
        self._metal = self._rt.metal

    def load_binary(self, name, metallib_bytes, shared_mem, device):
        """Returns (module, function, n_regs, n_spills, n_max_threads)."""
        # Returns a handle, so a dump-only run reaches every kernel. Refusal
        # moves to launch.
        if _os.environ.get('TRITON_MSL_NO_COMPILE') == '1':
            return (None, _NoCompileFunction(name), 0, 0, 1024)
        try:
            module = self._metal.load_metallib(bytes(metallib_bytes))
            function = module.get_function(name)
            # Report the PSO's real maxTotalThreadsPerThreadgroup so triton
            # drops configs needing more threads. A cross-warp-smem kernel
            # launched with fewer leaves smem slots unwritten.
            max_threads = getattr(function,
                                  'max_total_threads_per_threadgroup', 1024)
            return module, function, 0, 0, max_threads
        except RuntimeError as e:
            msg = str(e)
            m = _re.search(
                r'Threadgroup (?:memory )?size \((\d+)\) exceeds the maximum .+ \((\d+)\)',
                msg)
            if m:
                raise OutOfResources(int(m.group(1)), int(m.group(2)),
                                     "Metal PSO") from e
            if 'exceeds available stack space' in msg:
                raise OutOfResources(0, 0, "Metal PSO stack space") from e
            raise

    def unload_module(self, module):
        del module

    def get_device_properties(self, device):
        return {
            "warpSize": _WARP_SIZE,
            "max_shared_mem": _TG_BUDGET_BYTES,
            "multiprocessorCount": self._rt.core_count(),
        }

    def get_current_device(self):
        return 0

    def set_current_device(self, device):
        pass

    def get_current_stream(self, device):
        return self._rt.current_stream_id()


class MetalLauncher:
    """Called by Triton's JIT runtime to dispatch a compiled kernel.
    `function` = the MetalKernel returned by load_binary."""

    def __init__(self, src, metadata):
        self.signature = dict(src.signature)
        self.constants = getattr(src, "constants", {})

        # Constexpr args appear in Python *args but not the compiled IR;
        # strip them so Metal buffer slots match IR arg positions.
        # When `fn.arg_names` is available, derive slots in parameter order so
        # constexpr params omitted from `signature` are stripped at their true
        # position rather than assumed to sit at the end.
        fn = getattr(src, 'fn', None)
        arg_names = tuple(getattr(fn, 'arg_names', ()) or ())
        if arg_names and all(k in arg_names for k in self.signature):
            self.constexpr_py_slots = frozenset(
                i for i, name in enumerate(arg_names)
                if name not in self.signature
                or self.signature[name] == 'constexpr')
            non_constexpr_sig = [
                self.signature[name] for name in arg_names if
                name in self.signature and self.signature[name] != 'constexpr'
            ]
            n_undeclared = 0
        else:
            self.constexpr_py_slots = frozenset(
                i for i, (k, ty) in enumerate(self.signature.items())
                if ty == 'constexpr')
            non_constexpr_sig = [
                ty for ty in self.signature.values() if ty != 'constexpr'
            ]
            declared = set(self.signature.keys())
            n_undeclared = sum(1 for name in arg_names if name not in declared)

        # Apple GPUs have no hardware TMA, so tensordesc_meta is always None.
        # Descriptors decompose to (ptr, *shape, *strides, padding, tf32,
        # *shape, *strides).
        expanded = _expand_decomposed(non_constexpr_sig)

        # Scalars pack into one device buffer, so IR param order is
        # [pointers, packed_scalar_buf, system_values]. Tuple args flatten
        # recursively; _flat_arg_keep[i] says whether flat_arg[i] is
        # forwarded (constexpr-in-tuple values are not).
        self.ptr_indices = []  # indices into the kept slice of flat_args
        self.scalar_indices = []  # indices into the kept slice of flat_args
        self.scalar_types = []  # type strings for scalars (for packing)

        def _flatten_types_with_mask(types):
            """Recursively flatten tuple types; return (all_types, keep_mask).

            all_types: leaf type for every position (including constexpr)
            keep_mask: True where the leaf is a real GPU arg (not constexpr)
            """
            all_tys, keep = [], []
            for ty in types:
                if isinstance(ty, tuple):
                    sub_tys, sub_keep = _flatten_types_with_mask(ty)
                    all_tys.extend(sub_tys)
                    keep.extend(sub_keep)
                else:
                    all_tys.append(ty)
                    keep.append(ty != 'constexpr')
            return all_tys, keep

        all_types, keep_mask = _flatten_types_with_mask(expanded)
        if n_undeclared:
            keep_mask = keep_mask + [False] * n_undeclared
        self._flat_arg_keep = keep_mask
        self._all_keep = all(keep_mask)

        kept_slot = 0
        for ty, keep in zip(all_types, keep_mask):
            if not keep:
                continue
            if _is_pointer_type(ty):
                self.ptr_indices.append(kept_slot)
            else:
                self.scalar_indices.append(kept_slot)
                self.scalar_types.append(ty)
            kept_slot += 1

        if self.scalar_types:
            self.total_size, self.field_offsets = _compute_scalar_layout(
                self.scalar_types)
            if self.total_size > _SETBYTES_LIMIT:
                raise RuntimeError(
                    f"packed scalar args are {self.total_size} bytes, over "
                    f"Metal's {_SETBYTES_LIMIT}-byte setBytes limit")
            self._scalar_struct = _build_scalar_struct(self.scalar_types,
                                                       self.field_offsets,
                                                       self.total_size)
        else:
            self.total_size = 0
            self.field_offsets = []
            self._scalar_struct = None

        self._requested_threads = getattr(metadata, "num_warps",
                                          4) * _WARP_SIZE
        # All AppleGPU threadgroup memory is statically declared inside MSL
        # (`threadgroup char pool[N]`); metadata.shared reports that size for
        # inspection and must not be re-allocated as dynamic threadgroup_mem.
        self._shared = int(getattr(metadata, "shared", 0) or 0)
        self._cross_tg_barrier = bool(
            getattr(metadata, "cross_tg_barrier", False))
        self._exposes_addresses = bool(
            getattr(metadata, "exposes_addresses", False))
        self._reads_addresses = bool(
            getattr(metadata, "reads_addresses", False))
        # None when the kernel does not print/assert, which also says not to
        # bind a buffer.
        self._print_layout = parse_print_layout(
            getattr(metadata, "print_layout", None))
        self._assert_layout = parse_assert_layout(
            getattr(metadata, "assert_layout", None))
        self._assert_buffer = None
        self._tw_cls = _tensor_wrapper_cls()
        self._non_flat_types = (self._tw_cls, TensorDescriptor, tuple)
        self.lx = self._requested_threads
        self.ly = 1
        self.lz = 1
        self._group_size = (self.lx, self.ly, self.lz)

    def __call__(self, gridX, gridY, gridZ, stream, function, kernel_metadata,
                 launch_metadata, launch_enter_hook, launch_exit_hook, *args):

        # Under TRITON_MSL_NO_COMPILE the dispatch is skipped, so outputs are
        # never written and the caller's own assertion fails afterwards.
        if isinstance(function, _NoCompileFunction):
            return None

        # load_binary already drops over-large configs, so a deficit here is
        # a bug.
        max_threads = getattr(function, 'max_total_threads_per_threadgroup',
                              1024)
        if self._requested_threads > max_threads:
            raise RuntimeError(
                f"kernel needs {self._requested_threads} threads/threadgroup "
                f"but PSO supports only {max_threads}; this config should have "
                f"been rejected at load_binary (OutOfResources)")

        # Grid-barrier kernels need every threadgroup co-resident. Metal has no
        # cooperative launch and does not preempt spinning threadgroups, so a
        # grid larger than what fits deadlocks or watchdog-aborts.
        if self._cross_tg_barrier:
            total_tgs = gridX * gridY * gridZ
            cores = _runtime().core_count()
            thread_res = max(1, max_threads // self._requested_threads)
            # Mirror `agpu::cost::residency`: cap per-core co-residency by both
            # register/thread slots and threadgroup memory budget (60 KiB/core).
            tg_core_budget = 61440
            tg_res = (max(1, tg_core_budget //
                          self._shared) if self._shared > 0 else thread_res)
            capacity = cores * min(thread_res, tg_res)
            if total_tgs > capacity:
                raise OutOfResources(
                    total_tgs, capacity,
                    "co-resident threadgroups (cross-threadgroup barrier)")

        if launch_enter_hook:
            launch_enter_hook(launch_metadata)

        # Strip constexpr args and decompose TensorDescriptors. Tuple args
        # flatten recursively to match _flat_arg_keep from __init__.
        constexpr_slots = self.constexpr_py_slots
        non_flat = self._non_flat_types
        if not constexpr_slots and all(not isinstance(a, non_flat)
                                       for a in args):
            all_flat_args = args
        else:
            all_flat_args = []
            tw_cls = self._tw_cls
            for i, a in enumerate(args):
                if i in constexpr_slots:
                    continue
                _flatten_arg(a, all_flat_args, tw_cls)

        # A mismatch would pass wrong buffers via zip() truncation.
        if len(all_flat_args) != len(self._flat_arg_keep):
            raise RuntimeError(
                f"flat arg count {len(all_flat_args)} does not match signature "
                f"keep-mask length {len(self._flat_arg_keep)}; kernel call "
                f"signature is out of sync with the compiled IR")
        flat_args = (all_flat_args if self._all_keep else [
            v for v, keep in zip(all_flat_args, self._flat_arg_keep) if keep
        ])

        # Emitted kernel signature is [ptr0, ptr1, ..., packed_scalar_buf].
        # See planKernelAbi in agpu/emit/KernelAbi.h.
        ptr_args = [flat_args[i] for i in self.ptr_indices]
        scalar_values = [flat_args[i] for i in self.scalar_indices]

        if scalar_values:
            # setBytes inline; staging through an MPS tensor would cost a
            # device alloc + H2D copy per launch.
            packed_bytes = _pack_scalars(self.scalar_types, scalar_values,
                                         self.total_size, self.field_offsets,
                                         self._scalar_struct)
            reordered_args = tuple(ptr_args) + (packed_bytes, )
        else:
            reordered_args = tuple(ptr_args)

        # Binds last, per planKernelAbi, so adding a print cannot renumber an
        # existing pointer binding. Must be zeroed: the head is a running
        # count the kernel bumps.
        rt = _runtime()
        _check_landed(rt)
        print_buffer = None
        if self._print_layout is not None:
            print_buffer = rt.zeros_i32(self._print_layout.nbytes // 4)
            reordered_args = reordered_args + (print_buffer, )

        # Print first, then assert: the order planKernelAbi fixed.
        # One buffer per launcher, zeroed once: the head only moves when an
        # assert fails, and the check that reports it re-zeroes it.
        assert_buffer = None
        if self._assert_layout is not None:
            if self._assert_buffer is None:
                self._assert_buffer = rt.assert_buffer(
                    self._assert_layout.nbytes // 4)
            assert_buffer = self._assert_buffer
            reordered_args = reordered_args + (assert_buffer, )

        if _os.environ.get('TRITON_MSL_DEBUG'):
            _threads = [gridX * self.lx, gridY * self.ly, gridZ * self.lz]
            _gs = [self.lx, self.ly, self.lz]
            print(
                f'[MSL] threads={_threads} group_size={_gs} grid=({gridX},{gridY},{gridZ})'
            )
            print(f'[MSL] reordered_args={reordered_args}')
            if scalar_values:
                print(
                    f'[MSL] scalar_types={self.scalar_types} scalar_values={scalar_values}'
                )
                print(
                    f'[MSL] packed_bytes={packed_bytes.hex()} total_size={self.total_size}'
                )
        function(
            *reordered_args,
            threads=(gridX * self.lx, gridY * self.ly, gridZ * self.lz),
            group_size=self._group_size,
            exposes_addresses=self._exposes_addresses,
            reads_addresses=self._reads_addresses,
        )

        # The copy to CPU synchronises; the records do not exist until the
        # kernel has run.
        if print_buffer is not None:
            words = rt.as_u32(print_buffer)
            for line in format_records(self._print_layout,
                                       words,
                                       grid=(gridX, gridY, gridZ)):
                print(line)

        if launch_exit_hook:
            launch_exit_hook(launch_metadata)

        if assert_buffer is not None:
            _defer_asserts(id(self), self._assert_layout, assert_buffer)


def _native_do_bench(fn,
                     warmup=25,
                     rep=100,
                     grad_to_none=None,
                     quantiles=None,
                     return_mode="mean",
                     **_ignored):
    import statistics
    import time

    rt = _runtime()
    fn()
    rt.synchronize()
    t0 = time.perf_counter()
    fn()
    rt.synchronize()
    per_ms = max((time.perf_counter() - t0) * 1000.0, 1e-3)
    for _ in range(max(1, int(warmup / per_ms))):
        fn()
    rt.synchronize()
    n_rep = max(1, int(rep / per_ms))
    times = []
    for _ in range(n_rep):
        if grad_to_none is not None:
            for x in grad_to_none:
                x.grad = None
        t0 = time.perf_counter()
        fn()
        rt.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    if quantiles is not None:
        return [
            times[min(len(times) - 1, int(q * (len(times) - 1)))]
            for q in quantiles
        ]
    if return_mode == "min":
        return times[0]
    if return_mode == "max":
        return times[-1]
    if return_mode == "median":
        return statistics.median(times)
    return statistics.fmean(times)


def _mps_do_bench(fn,
                  warmup=25,
                  rep=100,
                  grad_to_none=None,
                  quantiles=None,
                  return_mode="mean"):
    """`triton.testing.do_bench`, with the cache flush kept out of the window.

    An MPS event pair times the whole command buffer the events sit in, so a
    flush encoded before `start.record()` is charged to the measurement: a
    256MB fill reads as about 1.5ms on every kernel. Synchronizing after the
    flush closes that buffer, and again after `end.record()` resolves the
    timestamps.
    """
    import torch
    from triton.testing import _summarize_statistics

    cache = _runtime().empty_cache()
    start = torch.mps.Event(enable_timing=True)
    end = torch.mps.Event(enable_timing=True)

    def timed_once():
        if grad_to_none is not None:
            for x in grad_to_none:
                x.grad = None
        cache.zero_()
        torch.mps.synchronize()
        start.record()
        fn()
        end.record()
        torch.mps.synchronize()
        return start.elapsed_time(end)

    fn()
    torch.mps.synchronize()

    # Estimate kernel time separately from flush+sync overhead so fast kernels
    # still receive adequate warmup, while rep count bounds total wall time.
    t0 = _time.perf_counter()
    kernel_ms = max(timed_once(), 1e-3)
    per_rep_ms = max((_time.perf_counter() - t0) * 1e3, 1e-3)
    n_warmup = min(max(5, int(warmup / kernel_ms)), 200)
    for _ in range(n_warmup):
        fn()
    torch.mps.synchronize()

    n_rep = max(1, int(rep / per_rep_ms))
    times = [timed_once() for _ in range(n_rep)]
    return _summarize_statistics(times, quantiles, return_mode)


class MetalDriver(DriverBase):

    def __init__(self):
        super().__init__()
        self.utils = MetalUtils()
        self.launcher_cls = MetalLauncher

    @staticmethod
    def is_active():
        try:
            return _runtime().is_available()
        except Exception:
            return False

    def map_python_to_cpp_type(self, ty: str) -> str:
        return ty_to_cpp(ty)

    def get_device_interface(self):
        return _runtime().device_interface()

    def get_current_target(self):
        from triton.backends.compiler import GPUTarget
        return GPUTarget(_TARGET, "apple_m", _WARP_SIZE)

    def get_active_torch_device(self):
        return _runtime().active_device()

    def get_current_device(self):
        return 0

    def get_current_stream(self, device):
        return _runtime().current_stream_id()

    def get_benchmarker(self):
        if isinstance(_runtime(), _NativeRuntime):
            return _native_do_bench
        return _mps_do_bench

    def get_empty_cache_for_benchmark(self):
        return _runtime().empty_cache()

    def clear_cache(self, cache):
        _runtime().clear_cache(cache)
