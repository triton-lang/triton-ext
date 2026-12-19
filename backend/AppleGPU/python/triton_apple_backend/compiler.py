"""Apple GPU Triton backend. Compiles Triton kernels through
TTIR -> TTGIR -> MSL -> metallib, then dispatches via
MTLComputeCommandEncoder.
"""

from dataclasses import dataclass, field, fields
from functools import lru_cache
import hashlib
import os
import re
import subprocess
import tempfile

from triton import knobs
from triton.backends.compiler import BaseBackend, GPUTarget, Language
from triton._C.libtriton import ir, passes
from triton_apple_backend.device_assert import extract_assert_layout_text
from triton_apple_backend.device_print import extract_print_layout_text
from triton_apple_backend.hw_constants import SG_FRAG_DIM as _SG_FRAG_DIM
from triton_apple_backend.hw_constants import TARGET as _TARGET
from triton_apple_backend.hw_constants import target_arch as _target_arch
from triton_apple_backend import PLUGIN_LIBRARY
from triton_apple_backend.hw_constants import WARP_SIZE as _WARP_SIZE
from triton_apple_backend.hw_constants import MAX_PIPELINE_STAGES as _MAX_PIPELINE_STAGES

_plugin = passes.plugin

# Set by the emit-msl pass; also spelled in agpu/plan/LaunchPlan.h.
_GRID_RESIDENCY_ATTR = 'applegpu.grid_coresident'
_EXPOSES_ADDRESSES_ATTR = 'applegpu.exposes_addresses'
_READS_ADDRESSES_ATTR = 'applegpu.reads_addresses'

# Also spelled in agpu/plan/PoolPlan.h.
_POOL_NEEDED_ATTR = 'applegpu.pool_needed_bytes'
_POOL_LIMIT_ATTR = 'applegpu.pool_limit_bytes'
_POOL_BYTES_ATTR = 'applegpu.pool_bytes'
_FP_FUSION_ATTR = 'applegpu.enable_fp_fusion'
_REFLECT_FTZ_ATTR = 'applegpu.reflect_ftz'
_FAST_MATH_ATTR = 'applegpu.fast_math'
_GPU_FAMILY_ATTR = 'applegpu.gpu_family'


@lru_cache(maxsize=1)
def apple_gpu_family():
    """Return Apple GPU family (7=M1, 8=M2, 9=M3/M4, 10=M5). Overrideable via
    TRITON_APPLE_GPU_FAMILY for cross-family testing."""
    env = os.environ.get('TRITON_APPLE_GPU_FAMILY')
    if env:
        try:
            return int(env)
        except ValueError:
            pass
    for mod_name in ('metal_torch', 'metal_native'):
        try:
            mod = __import__(f'triton_apple_backend.{mod_name}',
                             fromlist=['gpu_family'])
            fn = getattr(mod, 'gpu_family', None)
            if fn is not None:
                fam = int(fn())
                if fam > 0:
                    return fam
        except Exception:
            continue
    return 7


def metal_language_version():
    """Metal language standard for `metal` CLI compilation. Defaults to
    metal3.2; TRITON_APPLE_METAL_VERSION=metal4.0 enables Metal 4 on Apple9+."""
    req = os.environ.get('TRITON_APPLE_METAL_VERSION', '').strip()
    if req:
        if req == 'metal4.0' and apple_gpu_family() < 9:
            return 'metal3.2'
        return req
    return 'metal3.2'


@lru_cache(maxsize=1)
def _metal_compiler_version():
    try:
        res = subprocess.run(
            ['xcrun', '-sdk', 'macosx', 'metal', '--version'],
            capture_output=True,
            text=True,
            check=False,
        )
        return (res.stdout + res.stderr).strip()
    except OSError:
        return ''


def _pmaybe_enable_debug(pm):
    if os.environ.get('TRITON_MSL_DEBUG'):
        pm.enable_debug()


def _fp_fusion_enabled(requested):
    """Triton's resolution of enable_fp_fusion. A Triton without the
    force-disable knob has only the default to fall back on."""
    language = knobs.language
    if hasattr(language, "fp_fusion_enabled"):
        return language.fp_fusion_enabled(requested)
    return language.default_fp_fusion if requested is None else requested


@lru_cache(maxsize=1)
def _metal_compiler_cmd():
    """Resolve the `metal` binary once per process to avoid repeated xcrun overhead."""
    try:
        got = subprocess.run(['xcrun', '-sdk', 'macosx', '-f', 'metal'],
                             capture_output=True,
                             text=True)
        path = got.stdout.strip()
        if got.returncode == 0 and path and os.path.isfile(path):
            return [path]
    except OSError:
        pass
    return ['xcrun', '-sdk', 'macosx', 'metal']


def _metallib_from_source(msl):
    with tempfile.TemporaryDirectory() as d:
        lib = os.path.join(d, 'k.metallib')
        # Pipe MSL directly into a single `metal` invocation (no .metal or .air
        # temp files).
        cmd = [
            *_metal_compiler_cmd(),
            f'-std={metal_language_version()}',
            '-fmetal-math-mode=safe',
            '-fmetal-math-fp32-functions=fast',
            '-x',
            'metal',
            '-',
            '-o',
            lib,
        ]
        got = subprocess.run(cmd, input=msl, capture_output=True, text=True)
        if got.returncode != 0:
            raise RuntimeError(f"metal failed: {got.stderr.strip()}")
        with open(lib, 'rb') as f:
            return f.read()


def _inert(default):
    """An option this backend accepts but never reads. Stays out of the cache
    key."""
    return field(default=default, metadata={"codegen": False})


@dataclass(frozen=True)
class MetalOptions:
    num_warps: int = 4
    num_stages: int = 1
    num_ctas: int = 1
    arch: str = "apple_m"
    backend_name: str = _TARGET
    # SIMD width is 32 on every Apple GPU family; the emitter hardcodes it.
    warp_size: int = _inert(_WARP_SIZE)

    # Must equal kSgFragDim in agpu/core/Units.h.
    simdgroup_m: int = _inert(_SG_FRAG_DIM)
    simdgroup_n: int = _inert(_SG_FRAG_DIM)
    simdgroup_k: int = _inert(_SG_FRAG_DIM)

    debug: bool = False
    enable_fp_fusion: bool = False
    enable_reflect_ftz: bool = True
    apple_fast_math: bool = field(default_factory=lambda: os.environ.get(
        'TRITON_APPLE_FAST_MATH') == '1')
    launch_cooperative_grid: bool = _inert(False)
    instrumentation_mode: str = "none"
    fpsan_homomorphic_casts: bool = _inert(False)
    # Not inert: `semantic.binary_op_sanitize_overflow_impl` reads it and
    # changes the IR, so it has to key the cache.
    sanitize_overflow: bool = False
    allowed_dot_input_precisions: tuple = ("ieee", )
    default_dot_input_precision: str = "ieee"
    supported_fp8_dtypes: tuple = ("fp8e4nv", "fp8e5", "fp8e4b8", "fp8e5b16")
    # Read by semantic.dot for any fp8e4b8/fp8e5b16 operand. Empty: both bias
    # variants are implemented directly.
    deprecated_fp8_dot_operand_dtypes: tuple = ()
    # Hopper-only imprecise fp8 accumulation; 0 means never, as on AMD.
    max_num_imprecise_acc_default: int = 0
    extern_libs: tuple = _inert(())

    def __post_init__(self):
        assert self.num_warps > 0 and (self.num_warps & (self.num_warps - 1)) == 0, \
               "num_warps must be a power of 2"
        assert self.warp_size == _WARP_SIZE, \
               f"warp_size is fixed at {_WARP_SIZE} by the hardware"
        for name in ("simdgroup_m", "simdgroup_n", "simdgroup_k"):
            assert getattr(self, name) == _SG_FRAG_DIM, \
                   f"{name} is fixed at {_SG_FRAG_DIM} by the hardware"

    def hash(self):
        keyed = {
            f.name: getattr(self, f.name)
            for f in fields(self) if f.metadata.get("codegen", True)
        }
        return hashlib.md5(str(keyed).encode()).hexdigest()


class MetalBackend(BaseBackend):

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == _TARGET

    def __init__(self, target: GPUTarget):
        super().__init__(target)
        self.target = target
        self.binary_ext = "metallib"

    def parse_options(self, opts) -> MetalOptions:
        args = {
            k: opts[k]
            for k in MetalOptions.__dataclass_fields__ if k in opts
        }
        # A deeper request compiles to the capped kernel, so it shares that
        # kernel's cache entry instead of compiling it again.
        if "num_stages" in args:
            args["num_stages"] = min(args["num_stages"], _MAX_PIPELINE_STAGES)
        args["enable_fp_fusion"] = _fp_fusion_enabled(
            args.get("enable_fp_fusion"))
        return MetalOptions(**args)

    def pack_metadata(self, metadata):
        return metadata

    def get_codegen_implementation(self, options):

        # M and N pad up to whole 8x8 fragments; K is walked in fragment
        # steps and is not padded.
        def min_dot_size(lhs_type, rhs_type):
            return (1, 1, 8)

        return {"min_dot_size": min_dot_size}

    def get_module_map(self):
        from triton_apple_backend import libdevice_stubs
        return {"triton.language.extra.libdevice": libdevice_stubs}

    def get_target_name(self, options) -> str:
        return _target_arch(options.arch)

    def load_dialects(self, ctx):
        ir.load_dialects(ctx)

    # Environment gates that change emitted code/binaries and so must enter
    # the cache key. `agpu/test/test_gates.cpp` reads this tuple as text and
    # fails if any diagnostic gate in `core/Gates.h` appears here.
    CODEGEN_ENV = ('TRITON_MSL_NO_COMPILE', )

    def hash(self):
        h = hashlib.sha256()
        for name in self.CODEGEN_ENV:
            # Gates are read with `getenv(...) != nullptr`, so `NAME=` (set,
            # empty) must hash differently from unset.
            present = name in os.environ
            h.update(f"{name}={present}:{os.environ.get(name, '')}".encode())
        h.update(_metal_compiler_version().encode())
        h.update(f"gpu_family={apple_gpu_family()}:"
                 f"metal_ver={metal_language_version()}".encode())
        if PLUGIN_LIBRARY is not None:
            st = PLUGIN_LIBRARY.stat()
            h.update(
                f"{PLUGIN_LIBRARY}:{st.st_size}:{st.st_mtime_ns}".encode())
        # The whole package, since a libdevice stub is inlined into the kernel
        # and a cached entry would otherwise outlive the source it came from.
        for name in sorted(os.listdir(os.path.dirname(__file__))):
            if not name.endswith('.py'):
                continue
            path = os.path.join(os.path.dirname(__file__), name)
            h.update(name.encode())
            try:
                h.update(str(os.stat(path).st_mtime_ns).encode())
            except OSError:
                pass
        return f"msl-v0.1-{h.hexdigest()[:16]}"

    @staticmethod
    def _stamp_module_attrs(mod, options):
        b = ir.builder(mod.context)
        mod.set_attr(_GPU_FAMILY_ATTR, b.get_int32_attr(apple_gpu_family()))
        if options.enable_reflect_ftz:
            mod.set_attr(_REFLECT_FTZ_ATTR, b.get_unit_attr())
        if options.apple_fast_math:
            mod.set_attr(_FAST_MATH_ATTR, b.get_unit_attr())
        mod.set_attr(_FP_FUSION_ATTR,
                     b.get_int32_attr(1 if options.enable_fp_fusion else 0))

    def make_ttir(self, mod, metadata, options):
        self._stamp_module_attrs(mod, options)
        pm = ir.pass_manager(mod.context)
        _pmaybe_enable_debug(pm)
        passes.common.add_inliner(pm)
        passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_combine(pm)
        passes.ttir.add_reorder_broadcast(pm)
        passes.common.add_cse(pm)
        passes.common.add_licm(pm)
        passes.common.add_symbol_dce(pm)
        passes.ttir.add_loop_unroll(pm)
        _plugin.add_mask_select_arm_loads(pm)
        passes.common.add_cse(pm)
        pm.run(mod, 'make_ttir')
        self._stamp_module_attrs(mod, options)
        return mod

    def make_ttgir(self, mod, metadata, options):
        self._stamp_module_attrs(mod, options)
        pm = ir.pass_manager(mod.context)
        _pmaybe_enable_debug(pm)

        _plugin.add_roll_batch_axis(pm, [str(options.num_warps)])
        passes.ttir.add_convert_to_ttgpuir(pm, _target_arch(options.arch),
                                           options.num_warps,
                                           options.warp_size, options.num_ctas)

        passes.ttgpuir.add_coalesce(pm)
        _plugin.add_atomic_lane_layout(pm)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        passes.ttgpuir.add_optimize_thread_locality(pm)
        _plugin.add_accelerate_matmul(pm)

        passes.ttgpuir.add_remove_layout_conversions(pm)
        passes.ttgpuir.add_optimize_dot_operands(pm, True)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)

        # Must run after the final remove_layout_conversions or it gets
        # reverted.
        _plugin.add_store_shuffle_layout(pm)
        _plugin.add_reduce_through_layout_change(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)

        passes.ttgpuir.add_fuse_nested_loops(pm)
        passes.common.add_canonicalizer(pm)

        # Upstream's pipeliner needs an asynchronous copy, which Metal has not;
        # this one runs loads ahead into registers instead.
        _plugin.add_prefetch_loads(pm, [str(options.num_stages)])
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        pm.run(mod, 'make_ttgir')
        metadata["shared"] = mod.get_int_attr("ttg.shared") or 0
        return mod

    def make_msl(self, mod, metadata, options):
        dump = os.environ.get('TRITON_MSL_DUMP')

        # The TTGIR written alongside the MSL below. Captured here because the
        # pass rewrites `mod` in place. `#loc`s are dropped: they quote the
        # cache directory and differ run to run.
        _ttgir_for_dump = ''
        if dump:
            _ttgir_for_dump = '\n'.join(line for line in str(mod).splitlines()
                                        if not line.startswith('#loc'))
        with tempfile.NamedTemporaryFile(suffix='.metal', delete=False) as f:
            msl_path = f.name
        mod.set_attr(
            _GPU_FAMILY_ATTR,
            ir.builder(mod.context).get_int32_attr(apple_gpu_family()))
        pm = ir.pass_manager(mod.context)
        _pmaybe_enable_debug(pm)
        _plugin.add_emit_msl(pm, [msl_path])
        try:
            try:
                pm.run(mod, 'make_msl')
            except Exception as e:
                # The autotuner catches OutOfResources to prune a config that
                # wants more threadgroup memory than the hardware has.
                needed = mod.get_int_attr(_POOL_NEEDED_ATTR)
                limit = mod.get_int_attr(_POOL_LIMIT_ATTR)
                if needed and limit:
                    from triton.runtime.errors import OutOfResources
                    raise OutOfResources(needed, limit,
                                         "MSL threadgroup memory") from e
                raise
            with open(msl_path, 'r') as f:
                msl = f.read()
        finally:
            try:
                os.unlink(msl_path)
            except OSError:
                pass
        if os.environ.get('TRITON_MSL_DEBUG'):
            print("=== emitted MSL ===")
            print(msl)
        entry = mod.get_entry_func_name()
        if entry:
            # Matches agpu::kernelSymbol in agpu/core/Names.h.
            kernel_name = entry if entry.startswith(
                'triton_') else f'triton_{entry}'
        else:
            m = re.search(r'kernel void (\w+)\(', msl)
            if not m:
                raise RuntimeError(
                    "no 'kernel void' entry found in emitted MSL")
            kernel_name = m.group(1)
        if dump:
            if os.path.isdir(dump):
                # Keyed on the input (ttgir + options) for deterministic dump names.
                key = hashlib.sha1((str(_ttgir_for_dump) +
                                    options.hash()).encode()).hexdigest()[:8]
                dump = os.path.join(dump, f'{kernel_name}.{key}')
            else:
                dump = os.path.splitext(dump)[0]
            for suffix, text in (('.metal', msl), ('.ttgir', _ttgir_for_dump)):
                with open(dump + suffix, 'w') as df:
                    df.write(text)
        metadata["name"] = kernel_name
        metadata["shared"] = int(mod.get_int_attr(_POOL_BYTES_ATTR) or 0)
        # Metal has no cooperative launch and does not preempt a spinning
        # threadgroup, so a grid wider than the co-resident capacity never
        # completes. The launcher rejects such a grid using this.
        metadata["cross_tg_barrier"] = bool(
            mod.get_int_attr(_GRID_RESIDENCY_ATTR))
        # A buffer reached through an address is bound to no argument, so the
        # launcher records the ones handed out and names them to Metal.
        metadata["exposes_addresses"] = bool(
            mod.get_int_attr(_EXPOSES_ADDRESSES_ATTR))
        metadata["reads_addresses"] = bool(
            mod.get_int_attr(_READS_ADDRESSES_ATTR))
        # Text: metadata round-trips through JSON into the compile cache.
        # None when the kernel does not print/assert, which
        # also tells the launcher not to bind a buffer.
        metadata["print_layout"] = extract_print_layout_text(msl)
        metadata["assert_layout"] = extract_assert_layout_text(msl)
        return msl

    def make_msl_metallib(self, msl, metadata, options):
        # Emit MSL but never hand it to Metal, for kernels whose Metal compile
        # crashes the compiler service.
        if os.environ.get('TRITON_MSL_NO_COMPILE') == '1':
            return b''

        # Metal fast-math assumes no NaN/Inf and reassociates FP, so it
        # miscompiles kernels over Inf/NaN or relying on RTNE.
        fail_dir = os.environ.get('METAL_PSO_FAIL_DIR')
        if not fail_dir:
            return _metallib_from_source(msl)
        try:
            return _metallib_from_source(msl)
        except Exception:
            os.makedirs(fail_dir, exist_ok=True)
            key = hashlib.sha1(msl.encode()).hexdigest()[:12]
            with open(os.path.join(fail_dir, key + '.metal'), 'w') as f:
                f.write(msl)
            raise

    def gluon_to_ttgir(self, src, metadata, options):
        mod = src
        mod.set_attr(
            _GPU_FAMILY_ATTR,
            ir.builder(mod.context).get_int32_attr(apple_gpu_family()))
        pm = ir.pass_manager(mod.context)
        _pmaybe_enable_debug(pm)

        passes.gluon.add_inliner(pm)
        passes.gluon.add_infer_coalesced_encodings(pm)
        passes.gluon.add_resolve_auto_encodings(pm)
        passes.gluon.add_canonicalizer(pm)
        passes.common.add_sccp(pm)
        passes.ttir.add_loop_aware_cse(pm)
        passes.gluon.add_canonicalizer(pm)
        passes.ttgpuir.add_combine_tensor_select_and_if(pm)

        pm.run(mod, 'gluon_to_ttgir')
        self._stamp_module_attrs(mod, options)
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    def add_stages(self, stages, options, language):
        if language == Language.GLUON:
            # `compile` indexes the stage list by the source's own extension,
            # so a Gluon module needs a stage under its name before the one
            # that lowers it.
            stages["glir"] = lambda src, meta: src
            stages["ttgir"] = lambda src, meta: self.gluon_to_ttgir(
                src, meta, options)
        else:
            stages["ttir"] = lambda src, meta: self.make_ttir(
                src, meta, options)
            stages["ttgir"] = lambda src, meta: self.make_ttgir(
                src, meta, options)
        stages["msl"] = lambda src, meta: self.make_msl(src, meta, options)
        stages["metallib"] = lambda src, meta: self.make_msl_metallib(
            src, meta, options)
