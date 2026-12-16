"""uTLX custom compilation stages.

Hooks into triton's compilation pipeline to inject uTLX passes.
"""

from triton._C.libtriton import ir, passes, amd
from triton import knobs
from triton.backends.compiler import Language
import hashlib
import pathlib


def is_async_copy_enabled(arch):
    return (arch in [
        "gfx950", "gfx1250"
    ]) if knobs.amd.use_async_copy is None else knobs.amd.use_async_copy


def is_pingpong_schedule_enabled(arch, use_async_copy):
    return (arch == "gfx942" or (arch == "gfx950" and use_async_copy is True)) \
        if knobs.amd.use_block_pingpong is None else knobs.amd.use_block_pingpong


def is_in_thread_transpose_enabled(arch):
    return (
        arch == "gfx942"
    ) if knobs.amd.use_in_thread_transpose is None else knobs.amd.use_in_thread_transpose


# TTIR ops only TLX introduces. Fork TLX's tlx-fixup tags modules containing
# them with `triton.skip_generic_pipeline`, and its software pipeliners return
# early on that tag.
_TLX_TTIR_OPS = frozenset({
    "ttg.local_load",
    "ttg.local_store",
    "ttg.warp_specialize",
    "ttg.warp_yield",
    "ttg.warp_return",
    "ttng.async_tma_copy_global_to_local",
    "ttng.async_tma_copy_local_to_global",
    "ttng.tmem_alloc",
    "ttng.tmem_load",
    "ttng.tmem_store",
    "ttng.tc_gen5_mma",
})


def is_tlx_module(mod):
    """Whether `mod` (TTIR) is a TLX kernel, by the same test as fork TLX."""
    found = False

    def visit(op):
        nonlocal found
        name = op.get_name()
        is_hand_pipelined_tlx = (name.startswith("tlx.")
                                 and name != "tlx.rematerialized_range")
        if is_hand_pipelined_tlx or name in _TLX_TTIR_OPS:
            found = True

    mod.walk(visit)
    return found


_cached_key = None
_cached_hash = None


def get_key():
    """The backend cache key: these stages plus the native plugin.

    libutlx.so lowers ops (tlx.wave_vote, buffer ops, ...) after TTIR, so a
    rebuilt plugin can change a kernel's binary without changing its TTIR or
    these stages. Hash it in, so Triton's cache never serves a kernel built by
    another plugin build.
    """
    global _cached_key
    if _cached_key is None:
        here = pathlib.Path(__file__)
        plugin = here.parent / "libutlx.so"
        digest = hashlib.sha256(
            plugin.read_bytes()).hexdigest() if plugin.exists() else ""
        _cached_key = here.read_text() + "\nlibutlx.so sha256 " + digest
    return _cached_key


def get_hash():
    global _cached_hash
    if _cached_hash is None:
        _cached_hash = hashlib.sha256(get_key().encode('utf-8')).hexdigest()
    return _cached_hash


def lower_warp_barrier_arrives_after_to_llvmir():
    """Run utlx_lower_warp_barrier_arrive right after NVIDIA's add_to_llvmir.

    tlx.warp_barrier_arrive (fbtriton's perThread ttng.arrive_barrier) can
    only be lowered once its barrier operand is a shared-memory pointer, i.e.
    after TritonGPU-to-LLVM conversion, and make_llir runs that conversion and
    everything after it in one pass manager. Wrap the pass adder so the
    lowering lands directly behind the conversion. The wrapper stays installed
    for the life of the process, so concurrent compiles never miss it; the
    pass does nothing in modules without warp barrier arrives.
    """
    from triton._C.libtriton import nvidia

    ttgpuir = nvidia.passes.ttgpuir
    add_to_llvmir = ttgpuir.add_to_llvmir
    if getattr(add_to_llvmir, "_utlx", False):
        return

    def add_to_llvmir_then_lower_warp_barrier_arrives(pm, *args, **kwargs):
        add_to_llvmir(pm, *args, **kwargs)
        passes.plugin.utlx_lower_warp_barrier_arrive(pm, [])

    add_to_llvmir_then_lower_warp_barrier_arrives._utlx = True
    ttgpuir.add_to_llvmir = add_to_llvmir_then_lower_warp_barrier_arrives


def wrap_amd_to_llvmir():
    """Validate layouts and lower ranges before conversion; lower votes after.

    Contiguity needs the final distributed encodings. Ranges lower to the
    stock lane/warp ID operations, which the conversion can then consume.
    Wave votes need the register values produced by the conversion.
    """
    ttgpuir = amd.passes.ttgpuir
    add_to_llvmir = ttgpuir.add_to_llvmir
    if getattr(add_to_llvmir, "_utlx", False):
        return

    def add_to_llvmir_with_utlx(pm, *args, **kwargs):
        passes.plugin.utlx_validate_amd_contiguity(pm, [])
        passes.plugin.utlx_lower_rematerialized_range(pm, [])
        add_to_llvmir(pm, *args, **kwargs)
        passes.plugin.utlx_lower_wave_vote(pm, [])
        # uTLX: the fork marks float ops contractable before the LLVM
        # optimizer when FP fusion is on (make_amd_llir_wrapper tags those
        # modules).
        passes.plugin.utlx_contract_float_ops(pm, [])

    add_to_llvmir_with_utlx._utlx = True
    ttgpuir.add_to_llvmir = add_to_llvmir_with_utlx


def optimize_descriptor_encoding_for_tma_copies():
    """Run utlx_optimize_descriptor_encoding in place of NVIDIA's pass.

    Upstream assigns descriptor layouts from tt.descriptor_load/store only, so
    a descriptor that tlx.async_descriptor_load/store copies through an
    explicit NVMMA view would be reset to the default layout and the copy
    would no longer verify. The uTLX pass runs upstream's assignment and then
    keeps the layout those copies need. Like the wrapper above, it stays
    installed for the life of the process.
    """
    from triton._C.libtriton import nvidia

    ttnvgpuir = nvidia.passes.ttnvgpuir
    if getattr(ttnvgpuir.add_optimize_descriptor_encoding, "_utlx", False):
        return

    def add_optimize_descriptor_encoding(pm, *args, **kwargs):
        passes.plugin.utlx_optimize_descriptor_encoding(pm, [])

    add_optimize_descriptor_encoding._utlx = True
    ttnvgpuir.add_optimize_descriptor_encoding = add_optimize_descriptor_encoding


def inspect_stages_hook(self=None,
                        stages=None,
                        options=None,
                        language=None,
                        capability=None):
    if all(arg is None for arg in (stages, options, language, capability)):
        return get_key(), get_hash()

    # Gluon kernels have their own ttgir stage (gluon_to_ttgir) and are already
    # in TTGIR; the uTLX TTIR->TTGIR conversion marks their amdg ops illegal.
    if language is not None and language != Language.TRITON:
        return get_key(), get_hash()

    backend_name = getattr(self, 'name', '') if self else ''
    target = getattr(options, 'arch', '') if options else ''

    if backend_name == 'amd' or (hasattr(options, 'arch')
                                 and str(target).startswith('gfx')):
        warp_size = getattr(options, 'warp_size', 64)

        def make_ttgir_wrapper(mod, metadata):
            # TLX kernels place their own async copies, waits and stage
            # borders. Stock Pipeline lowers and merges waits regardless, e.g.
            # once a one-trip main loop folds away it merges the prologue and
            # loop waits; WarpPipeline then pulls a buffer's local_loads into
            # a stage that races the other warp group's copy into it.
            hand_pipelined = is_tlx_module(mod)

            # Phase 1: Plugin ConvertTritonToTritonGPU
            pm = ir.pass_manager(mod.context)
            pm.enable_debug()
            # uTLX: while tlx.require_layout still marks the pinned values,
            # record the layout each reduction or scan of one was written in
            # (utlx_keep_pinned_layouts puts it back after the layout passes).
            passes.plugin.utlx_record_pinned_layouts(pm, [])
            passes.plugin.utlx_convert_triton_to_tritongpu(
                pm, [
                    f"hip:{target}",
                    str(options.num_warps),
                    str(warp_size),
                    str(options.num_ctas)
                ])
            # uTLX: find the tt.load / tt.store of tlx.buffer_load /
            # buffer_store (see utlx_lower_buffer_accesses below).
            passes.plugin.utlx_mark_buffer_accesses(pm, [])
            pm.run(mod, 'make_ttgir_early')

            # Phase 2: AMD TTGIR pipeline with uTLX layout pass
            pm = ir.pass_manager(mod.context)
            pm.enable_debug()
            emuTF32 = False
            passes.ttgpuir.add_coalesce(pm)
            # uTLX: gfx942/gfx950 vector loads need no base alignment; let
            # Coalesce's load layouts use the full proven contiguity.
            passes.plugin.utlx_widen_unaligned_loads(pm, [])
            passes.plugin.utlx_keep_load_layout(pm, [])
            passes.ttgpuir.add_f32_dot_tc(pm, emuTF32)
            passes.ttgpuir.add_remove_layout_conversions(pm)
            passes.ttgpuir.add_optimize_thread_locality(pm)

            passes.plugin.utlx_scaled_dot_register_class(pm, ["record"])
            amd.passes.ttgpuir.add_accelerate_matmul(
                pm, options.arch, options.matrix_instr_nonkdim, options.kpack)
            passes.plugin.utlx_scaled_dot_register_class(pm, ["restore"])
            # uTLX: fix MemDesc encodings to match DotOp operand requirements
            passes.plugin.utlx_insert_and_propagate_layout(pm, [])
            # uTLX: lower tlx.require_layout / tlx.release_layout to
            # ttg.convert_layout. utlx_insert_and_propagate_layout only rewrites
            # MemDesc shared encodings, so without this any *register* layout
            # request (amd_mfma_layout, dot_operand_layout, ...) would survive to
            # the backend as an unhandled tlx op.
            passes.plugin.utlx_propagate_layout(pm, [])

            passes.ttgpuir.add_remove_layout_conversions(pm)
            # uTLX: stock RemoveLayoutConversions never moves a dot-operand
            # convert backwards, so a hand-pipelined loop-carried local_load
            # would be staged through extra shared memory per dot.
            passes.plugin.utlx_dot_operand_local_load(pm, [])
            # Likewise for index arithmetic, e.g. buffer_load offsets laid
            # out so the loaded tile lands in MFMA registers.
            passes.plugin.utlx_remat_dot_operand_slices(pm, [])
            amd.passes.ttgpuir.add_optimize_epilogue(pm)
            amd.passes.ttgpuir.add_optimize_dot_operands(pm, options.arch)
            amd.passes.ttgpuir.add_hoist_layout_conversions(pm)
            amd.passes.ttgpuir.add_sink_layout_conversions(pm)

            passes.ttgpuir.add_fuse_nested_loops(pm)
            passes.common.add_canonicalizer(pm)
            passes.ttir.add_triton_licm(pm)
            passes.common.add_canonicalizer(pm)

            use_async_copy = is_async_copy_enabled(options.arch)
            use_block_pingpong = is_pingpong_schedule_enabled(
                options.arch, use_async_copy)

            passes.plugin.utlx_optimize_amd_descriptor_encoding(pm, [])
            if not hand_pipelined:
                amd.passes.ttgpuir.add_schedule_loops(pm, options.num_stages)
                amd.passes.ttgpuir.add_pipeline(pm, use_async_copy,
                                                use_block_pingpong)
            if use_async_copy:
                amd.passes.ttgpuir.add_coalesce_async_copy(pm, options.arch)
                # uTLX: copies into a pinned shared layout that transposes the
                # global data cannot be direct-to-LDS; load them via registers.
                passes.plugin.utlx_fallback_async_copy(pm, [])
            amd.passes.ttgpuir.add_convert_to_tensor_ops(pm)
            passes.common.add_canonicalizer(pm)
            passes.ttgpuir.add_remove_layout_conversions(pm)
            passes.ttgpuir.add_reduce_data_duplication(pm)
            if is_in_thread_transpose_enabled(options.arch):
                amd.passes.ttgpuir.add_in_thread_transpose(pm)
                passes.ttgpuir.add_remove_layout_conversions(pm)
            amd.passes.ttgpuir.add_move_up_prologue_loads(pm)
            if use_block_pingpong and options.num_stages > 1:
                amd.passes.ttgpuir.add_block_pingpong(pm, options.num_stages)

            # uTLX: the layout passes are done; put tlx.buffer_* ops back in
            # the layout their contiguity was promised for, and reductions of
            # pinned values in the layout that fixes their order.
            passes.plugin.utlx_keep_buffer_op_layout(pm, [])
            passes.plugin.utlx_keep_pinned_layouts(pm, [])
            # uTLX: again, for the accesses a pass above rebuilt (e.g.
            # OptimizeEpilogue's stores).
            passes.plugin.utlx_mark_buffer_accesses(pm, [])
            if knobs.amd.use_buffer_ops:
                # uTLX: stock CanonicalizePointers cannot rewrite the buffer
                # ops tlx.buffer_load and friends create; keep their bases out
                # of its reach.
                passes.plugin.utlx_hide_buffer_op_bases(pm, [])
                amd.passes.ttgpuir.add_canonicalize_pointers(pm)
                passes.plugin.utlx_restore_buffer_op_bases(pm, [])
                passes.common.add_canonicalizer(pm)
                # uTLX: hide volatile loads (the stock pass would erase their
                # volatile semantics) and loads whose user-supplied width must
                # survive for the plugin to establish the full register group.
                passes.plugin.utlx_hide_volatile_loads(pm, [])
                amd.passes.ttgpuir.add_convert_to_buffer_ops(
                    pm,
                    options.arch,
                    knobs.amd.use_buffer_atomics,
                    knobs.amd.buffer_ops_analyze_small_tensor_range,
                )
                passes.plugin.utlx_restore_volatile_loads(pm, [])
                # uTLX: tlx.buffer_load / buffer_store accesses the stock pass
                # left (pointer behind a layout conversion, offsets it cannot
                # bound) become buffer ops too, as on the fork.
                passes.plugin.utlx_lower_buffer_accesses(pm, [])
                # uTLX: gfx942/gfx950 vector loads need no base alignment;
                # raise the vector width buffer_loads record.
                passes.plugin.utlx_widen_unaligned_buffer_loads(pm, [])
                amd.passes.ttgpuir.add_optimize_buffer_op_ptr(pm)
            else:
                passes.plugin.utlx_lower_buffer_accesses(pm, [])

            amd.passes.ttgpuir.add_fold_true_cmpi(pm)
            amd.passes.ttgpuir.add_prepare_if_combining(pm)
            passes.common.add_canonicalizer(pm)
            passes.common.add_cse(pm)
            passes.common.add_symbol_dce(pm)
            # uTLX: fold each thread's elements of a float sum in order, as
            # the fork does on AMD (stock reduces them as a tree of packed
            # adds: other bits). Last, so no pass above folds the renaming
            # reshapes it adds.
            passes.plugin.utlx_linear_reductions(pm, [])
            # uTLX: fuse multiply-adds as the fork's LLVM does (first product
            # of a sum of two), before the SLP vectorizer can pack both
            # products into one vector multiply and fuse neither.
            if options.enable_fp_fusion:
                passes.plugin.utlx_contract_to_fma(pm, [])
            # Consume tlx.warp_pipeline_stage border markers. Gluon runs this in
            # gluon_to_ttgir; make_llir already runs the conversion. Last, so
            # the cleanup passes above cannot strip the markers first.
            amd.passes.ttgpuir.add_warp_pipeline(pm)
            if getattr(options, 'instrumentation_mode', 'none') == "fpsan":
                amd.passes.ttgpuir.add_fp_sanitizer(pm)
                passes.ttgpuir.add_fp_sanitizer(pm)
            pm.run(mod, 'make_ttgir')
            metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
            return mod

        stages["ttgir"] = lambda src, metadata: make_ttgir_wrapper(
            src, metadata)

        wrap_amd_to_llvmir()

        # As on NVIDIA: make_llir's shared-memory alias analysis (via
        # ConvertWarpPipeline and AllocateAMDGPUSharedMemory) rejects
        # tlx.local_alias and StorageAliasLocalAllocOp.
        original_amd_llir = stages["llir"]

        def make_amd_llir_wrapper(mod, metadata):
            pm = ir.pass_manager(mod.context)
            pm.enable_debug()
            passes.plugin.utlx_storage_alias_lowering(pm, [])
            passes.plugin.utlx_rewrite_local_alias(pm, [])
            pm.run(mod, 'utlx_storage_alias')
            if options.enable_fp_fusion:
                mod.set_attr("utlx.contract_fp",
                             ir.builder(mod.context).get_unit_attr())
            return original_amd_llir(mod, metadata)

        stages["llir"] = make_amd_llir_wrapper
    else:
        # NVIDIA/CUDA: replace make_ttir to inject plugin pass after TTIR
        def make_ttir_wrapper(mod, metadata, opt, cap):
            mod = self.make_ttir(mod, metadata, opt, cap)
            pm = ir.pass_manager(mod.context)
            pm.enable_debug()
            passes.plugin.utlx_convert_triton_to_tritongpu(
                pm,
                [f"cuda:{cap}",
                 str(opt.num_warps), '32',
                 str(opt.num_ctas)])
            pm.run(mod, 'utlx_conversion')
            return mod

        stages["ttir"] = lambda src, metadata: make_ttir_wrapper(
            src, metadata, options, capability)

        lower_warp_barrier_arrives_after_to_llvmir()
        optimize_descriptor_encoding_for_tma_copies()

        # Wrap the llir stage to run storage alias lowering before
        # allocate-shared-memory-nv, which invokes the alias analysis
        # that does not recognize StorageAliasLocalAllocOp.
        original_llir = stages["llir"]

        def make_llir_wrapper(mod, metadata):
            pm = ir.pass_manager(mod.context)
            pm.enable_debug()
            passes.plugin.utlx_storage_alias_lowering(pm, [])
            passes.plugin.utlx_rewrite_local_alias(pm, [])
            pm.run(mod, 'utlx_storage_alias')
            return original_llir(mod, metadata)

        stages["llir"] = make_llir_wrapper

    return get_key(), get_hash()
