"""uTLX Plugin memory ops.

These ops call plugin custom ops registered by uTLXPlugin.cpp for
operations that require the TLX dialect, and standard triton builder
methods for operations that exist in upstream triton.
"""

from typing import Optional, Tuple, Union

import triton.language.core as tl
from triton._C.libtriton import ir

from . import types as tlx
from ._compat import checked_handle
from .types import storage_kind
from .utility import cuda_parse_arch

# Map triton dtype to builder method name for creating a type-carrier constant
_DTYPE_TO_BUILDER_METHOD = {
    tl.float16: "get_fp16",
    tl.bfloat16: "get_bf16",
    tl.float32: "get_fp32",
    tl.float64: "get_fp64",
    tl.int8: "get_int8",
    tl.int16: "get_int16",
    tl.int32: "get_int32",
    tl.int64: "get_int64",
    tl.uint8: "get_uint8",
    tl.uint16: "get_uint16",
    tl.uint32: "get_uint32",
    tl.uint64: "get_uint64",
}


def _make_type_carrier(builder, dtype):
    """Create a type-carrier scalar constant of the desired element type."""
    builder_method = _DTYPE_TO_BUILDER_METHOD.get(dtype)
    if builder_method is None and dtype.is_fp8():
        # The builder has no fp8 constant getters. Only the carrier's element
        # type is read, so an int8 zero reinterpreted as fp8 serves.
        return builder.create_bitcast(builder.get_int8(0),
                                      dtype.to_ir(builder))
    if builder_method is None:
        raise ValueError(f"Unsupported dtype: {dtype}")

    if builder_method.startswith("get_fp") or builder_method.startswith(
            "get_bf"):
        return getattr(builder, builder_method)(0.0)
    else:
        return getattr(builder, builder_method)(0)


def _detect_amd(builder):
    """Detect AMD target for SMEM encoding selection."""
    arch = getattr(getattr(builder, 'options', None), 'arch', '')
    return isinstance(arch, str) and arch.startswith('gfx')


def _assert_blackwell_for_tmem(arch):
    capability = int(cuda_parse_arch(arch))
    assert capability >= 100, "tmem is only available on Blackwell"


def _create_tmem_compatible_tensor_layout(builder,
                                          tensor: tlx.buffered_tensor):
    """A value whose tensor type carries a TMEM-compatible register layout.

    uTLX used to hand back a DummyRegisterLayout placeholder and let its own
    PropagateLayout pass resolve it. Upstream never gets that far: the first
    pass to ask the encoding for a linear layout hits
    `toLinearLayout: "unknown layout"` and aborts the process, because
    `#tlx.dummy_register_layout` implements no upstream layout interface. So
    the concrete layout has to be computed here.

    `compute_tmem_reg_layout` needs the warp count of the code that will run
    the access, which inside `with tlx.async_tasks(...)` is the enclosing
    task's, not the kernel's -- see `current_num_warps`.
    """
    from triton.experimental.gluon.language import distributed_type
    from triton.experimental.gluon.language._semantic import (
        _compute_tmem_reg_layout)
    from triton.experimental.gluon.language.nvidia.blackwell import (
        TensorMemoryLayout)

    from .compiler.code_generator import current_num_warps

    shape = [int(s) for s in tensor.shape]
    if len(shape) != 2:
        raise NotImplementedError(
            f"TMEM access needs a 2D tile, got shape {shape}")

    num_warps = current_num_warps(builder)
    # col_stride=1 matches tensor_memory_layout_encoding.make_default, i.e. the
    # packed layout uTLX allocates.
    tmem_layout = TensorMemoryLayout(block=(shape[0], shape[1]), col_stride=1)
    reg_layout = _compute_tmem_reg_layout(tensor.dtype, shape, shape,
                                          tmem_layout, num_warps, "32x32b")
    carrier_ty = distributed_type(tensor.dtype, shape, reg_layout)
    # Only the type matters; the value is never read.
    return builder.create_poison(carrier_ty.to_ir(builder))


def _get_remote_cta_rank_handle(remote_cta_rank, _semantic):
    if isinstance(remote_cta_rank, tl.constexpr) or isinstance(
            remote_cta_rank, int):
        return _semantic._convert_elem_to_ir_value(
            tl._unwrap_if_constexpr(remote_cta_rank), require_i64=False)
    else:
        assert isinstance(remote_cta_rank, tl.tensor), (
            f"`remote_cta_rank` must be tl.tensor or tl.constexpr, got {type(remote_cta_rank)}"
        )
        return remote_cta_rank.handle


@tl.builtin
def storage_alias_spec(
    storage: tlx.storage_kind = tlx.storage_kind.smem,
    buffer_size_bytes=None,
    _semantic=None,
) -> tlx.storage_alias_spec:
    """Create a storage alias specification for buffer sharing."""
    storage_val = 0 if storage == tlx.storage_kind.smem else 1
    storage_ir = _semantic.builder.get_int32(storage_val)

    size_val = -1
    if buffer_size_bytes is not None:
        size_val = tl._unwrap_if_constexpr(buffer_size_bytes)
    size_ir = _semantic.builder.get_int64(size_val)

    handle = _semantic.builder.utlx_storage_alias_spec([storage_ir, size_ir])

    return tlx.storage_alias_spec(
        handle,
        storage,
        buffer_size_bytes=size_val if size_val >= 0 else None,
    )


@tl.builtin
def local_alloc(
    shape: tuple,
    dtype: tl.dtype,
    num: tl.constexpr,
    storage: tlx.storage_kind = tlx.storage_kind.smem,
    layout=None,
    reuse: Optional[Union[tlx.buffered_tensor, tlx.storage_alias_spec]] = None,
    _semantic=None,
) -> tlx.buffered_tensor:
    """Allocate buffers in shared/tensor memory and return a buffered_tensor."""
    unwrapped_shape = [tl._unwrap_if_constexpr(dim) for dim in shape]
    unwrapped_num = tl._unwrap_if_constexpr(num)
    full_shape = [unwrapped_num] + unwrapped_shape
    dtype = tl._unwrap_if_constexpr(dtype)

    # If reuse is a storage_alias_spec, use storage_alias_local_alloc
    if reuse is not None and isinstance(reuse, tlx.storage_alias_spec):
        return _local_alloc_with_storage_alias(_semantic, reuse, dtype,
                                               full_shape, unwrapped_shape,
                                               unwrapped_num, storage)

    # If reuse is a buffered_tensor, use local_alias (share memory with existing buffer)
    if reuse is not None and isinstance(reuse, tlx.buffered_tensor):
        return _local_alloc_with_alias(_semantic, reuse, dtype, full_shape,
                                       unwrapped_shape, unwrapped_num, storage,
                                       tl._unwrap_if_constexpr(layout))

    if storage == tlx.storage_kind.tmem:
        return _local_alloc_tmem(_semantic, dtype, full_shape, unwrapped_shape,
                                 unwrapped_num)

    layout = tl._unwrap_if_constexpr(layout)
    if _is_pinned_shared_layout(layout):
        return _local_alloc_pinned(_semantic, dtype, full_shape,
                                   unwrapped_shape, unwrapped_num, layout)

    type_carrier = _make_type_carrier(_semantic.builder, dtype)
    shape_values = [
        _semantic.builder.get_int32(int(dim)) for dim in full_shape
    ]
    is_amd = _detect_amd(_semantic.builder)
    target_hint = _semantic.builder.get_int32(1 if is_amd else 0)

    args = [type_carrier] + shape_values + [target_hint]
    tensor_handle = _semantic.builder.utlx_local_alloc(args)

    if len(unwrapped_shape) == 1 or is_amd:
        py_layout = tlx.swizzled_shared_layout_encoding.make_default(
            rank=len(unwrapped_shape))
    else:
        py_layout = tlx.nv_mma_shared_layout_encoding.make_default(
            unwrapped_shape, dtype)

    return tlx.buffered_tensor(tensor_handle, dtype, unwrapped_shape,
                               unwrapped_num, storage, py_layout)


def _is_pinned_shared_layout(layout):
    """Whether ``layout=`` on an SMEM alloc is kept as given.

    Padded, shared-linear and swizzled-shared encodings describe a physical
    image the kernel was written against (an XOR swizzle chosen against bank
    conflicts, or a padding / linear image its async copies are sized for).
    Other values (e.g. NVMMA shared) are left to the layout pass.
    """
    return isinstance(
        layout,
        (tlx.padded_shared_layout_encoding, tlx.shared_linear_layout_encoding,
         tlx.swizzled_shared_layout_encoding))


# Marks an alloc whose encoding the kernel gave explicitly; the uTLX layout
# passes do not retag its memdesc chain (TLXInsertAndPropagateLayout).
_PINNED_ALLOC_ATTR = "utlx.pinned_layout"


def _local_alloc_pinned(semantic, dtype, full_shape, unwrapped_shape,
                        unwrapped_num, layout):
    """Allocate SMEM with an explicit padded/shared-linear/swizzled encoding.

    Other ``layout=`` values are ignored and the layout pass picks the
    encoding from the consumers. These describe a physical image the kernel
    was written against (a swizzle against bank conflicts, or an image the AMD
    async copies are sized for), so the encoding goes on the alloc as given and
    the layout pass leaves it alone. The encoding may cover only the
    per-buffer dims; the leading ``num`` dim is the multi-buffering dim
    upstream's verifier accepts.
    """
    builder = semantic.builder
    mem_desc_ty = builder.get_shared_mem_desc_ty(dtype.to_ir(builder),
                                                 full_shape,
                                                 layout.to_ir(builder),
                                                 full_shape)
    tensor_handle = builder.create_local_alloc(mem_desc_ty)
    tensor_handle.set_attr(_PINNED_ALLOC_ATTR, builder.get_unit_attr())
    return tlx.buffered_tensor(tensor_handle, dtype, unwrapped_shape,
                               unwrapped_num, tlx.storage_kind.smem, layout)


def _local_alloc_with_storage_alias(semantic, spec, dtype, full_shape,
                                    unwrapped_shape, unwrapped_num, storage):
    """Allocate via storage_alias_local_alloc custom op."""
    type_carrier = _make_type_carrier(semantic.builder, dtype)
    shape_values = [semantic.builder.get_int32(int(dim)) for dim in full_shape]
    is_tmem = storage == tlx.storage_kind.tmem
    storage_hint = semantic.builder.get_int32(1 if is_tmem else 0)

    args = [spec.handle, type_carrier] + shape_values + [storage_hint]
    tensor_handle = semantic.builder.utlx_storage_alias_local_alloc(args)

    if is_tmem:
        py_layout = tlx.tensor_memory_layout_encoding.make_default(
            unwrapped_shape)
    elif len(unwrapped_shape) == 1 or _detect_amd(semantic.builder):
        py_layout = tlx.swizzled_shared_layout_encoding.make_default(
            rank=len(unwrapped_shape))
    else:
        py_layout = tlx.nv_mma_shared_layout_encoding.make_default(
            unwrapped_shape, dtype)

    return tlx.buffered_tensor(tensor_handle, dtype, unwrapped_shape,
                               unwrapped_num, storage, py_layout)


def _local_alloc_tmem(semantic, dtype, full_shape, unwrapped_shape,
                      unwrapped_num):
    """Allocate standalone TMEM (without storage_alias_spec)."""
    type_carrier = _make_type_carrier(semantic.builder, dtype)
    shape_values = [semantic.builder.get_int32(int(dim)) for dim in full_shape]

    # Use DummyTMEMLayoutEncoding for sub-16-bit types (int8/uint8 for scales)
    use_dummy = dtype.primitive_bitwidth < 16
    if use_dummy and dtype not in (tl.uint8, tl.int8):
        raise NotImplementedError(
            f"TMEM layouts not supported for {dtype} yet")
    layout_hint = semantic.builder.get_int32(1 if use_dummy else 0)

    args = [type_carrier] + shape_values + [layout_hint]
    tensor_handle = semantic.builder.utlx_local_alloc_tmem(args)

    if use_dummy:
        py_layout = tlx.DummyTMEMLayoutEncoding()
    else:
        py_layout = tlx.tensor_memory_layout_encoding.make_default(
            unwrapped_shape)

    return tlx.buffered_tensor(tensor_handle, dtype, unwrapped_shape,
                               unwrapped_num, storage_kind.tmem, py_layout)


def _local_alloc_with_alias(semantic,
                            reuse_tensor,
                            dtype,
                            full_shape,
                            unwrapped_shape,
                            unwrapped_num,
                            storage,
                            layout=None):
    """Allocate via utlx_local_alias (share memory with existing buffered_tensor).

    The alias takes the encoding of ``reuse_tensor`` unless ``layout`` is a
    pinned encoding (see :func:`_local_alloc_pinned`). Those are tied to a
    shape, so the source's would not fit an alias of a different shape.
    """
    if reuse_tensor.type.storage != storage:
        raise ValueError(
            f"reuse tensor has storage {reuse_tensor.type.storage} but "
            f"allocation requests {storage}")
    if storage == storage_kind.smem and _is_pinned_shared_layout(layout):
        builder = semantic.builder
        mem_desc_ty = builder.get_shared_mem_desc_ty(dtype.to_ir(builder),
                                                     full_shape,
                                                     layout.to_ir(builder),
                                                     full_shape)
        carrier = builder.create_poison(mem_desc_ty)
        tensor_handle = builder.utlx_local_alias(
            [reuse_tensor.handle, carrier])
        return tlx.buffered_tensor(tensor_handle, dtype, unwrapped_shape,
                                   unwrapped_num, storage, layout)
    type_carrier = _make_type_carrier(semantic.builder, dtype)
    shape_values = [semantic.builder.get_int32(int(dim)) for dim in full_shape]
    is_tmem = storage == storage_kind.tmem
    storage_hint = semantic.builder.get_int32(1 if is_tmem else 0)

    args = [reuse_tensor.handle, type_carrier] + shape_values + [storage_hint]
    tensor_handle = semantic.builder.utlx_local_alias(args)

    if is_tmem:
        py_layout = tlx.tensor_memory_layout_encoding.make_default(
            unwrapped_shape)
    elif len(unwrapped_shape) == 1 or _detect_amd(semantic.builder):
        py_layout = tlx.swizzled_shared_layout_encoding.make_default(
            rank=len(unwrapped_shape))
    else:
        py_layout = tlx.nv_mma_shared_layout_encoding.make_default(
            unwrapped_shape, dtype)

    return tlx.buffered_tensor(tensor_handle, dtype, unwrapped_shape,
                               unwrapped_num, storage, py_layout)


@tl.builtin
def local_view(
    local_allocated_buffers,
    buffer_idx: int,
    _semantic=None,
):
    """Returns a subview of the buffer at the given index."""
    buffer_idx = _semantic._convert_elem_to_ir_value(buffer_idx,
                                                     require_i64=False)
    view_handle = _semantic.builder.utlx_local_view(
        [local_allocated_buffers.handle, buffer_idx])

    if isinstance(local_allocated_buffers, tlx.mbarrier):
        return tlx.mbarrier(
            view_handle,
            0,
            local_allocated_buffers.type.layout,
            is_warp_barrier=local_allocated_buffers.is_warp_barrier)
    elif isinstance(local_allocated_buffers, tlx.clc_response):
        return tlx.clc_response(view_handle, 0,
                                local_allocated_buffers.type.layout)
    else:
        original_shape = local_allocated_buffers.shape
        if local_allocated_buffers.type.num == 0:
            if len(original_shape) == 1:
                new_shape = [1]
            else:
                new_shape = original_shape[1:]
        else:
            new_shape = original_shape

        return tlx.buffered_tensor(
            view_handle,
            local_allocated_buffers.dtype,
            new_shape,
            0,
            local_allocated_buffers.type.storage,
            local_allocated_buffers.type.layout,
        )


@tl.builtin
def remote_view(
    local_allocated_buffer: tlx.mbarrier,
    remote_cta_rank,
    _semantic=None,
) -> tlx.mbarrier:
    """Returns a remote view of the buffer in another CTA."""
    assert isinstance(
        local_allocated_buffer,
        tlx.mbarrier), "remote_view only supports barrier for now"
    assert local_allocated_buffer.type.storage == storage_kind.smem, "remote_view requires local smem as input"
    # ttng.map_to_remote_buffer is fork-only; upstream has no op for
    # mapa.shared::cluster and no way to name another CTA's shared memory. The
    # plugin op therefore cannot build anything and used to leave its result
    # slot null, which surfaced far away as a null operand on whatever consumed
    # the "remote" barrier. Refuse here instead, where the reason is legible.
    #
    # Naming a peer CTA's memory in general does need a core Triton op. Arriving
    # at a peer's barrier -- which is all any kernel here uses remote_view for --
    # does not: ttng.ArriveBarrierOp takes a fromCTA mask of the CTA-ID bits to
    # preserve, so the arrival lands in CTA (my_cta_id & fromCTA), and fromCTA=0
    # routes every CTA to CTA 0. Rebuilding barrier_arrive(remote_cta_rank=0) on
    # create_mbarrier_arrive(..., from_cta=0) is the way to lift the NUM_CTAS=2
    # restriction; what stops it today is the paired-CTA accumulator convention,
    # not this op.
    raise NotImplementedError(
        "tlx.remote_view needs ttng.map_to_remote_buffer (mapa.shared::cluster),"
        " which upstream Triton does not have, so uTLX cannot address a peer"
        " CTA's shared memory and NUM_CTAS=2 kernels do not build. To arrive at"
        " a peer CTA's barrier, use create_mbarrier_arrive(..., from_cta=) --"
        " see the comment above this raise.")
    remote_cta_rank_handle = _get_remote_cta_rank_handle(
        remote_cta_rank, _semantic)
    remote_buf_handle = checked_handle(
        _semantic.builder.utlx_map_to_remote_buffer(
            [local_allocated_buffer.handle, remote_cta_rank_handle]),
        "remote_view")
    return tlx.mbarrier(remote_buf_handle, 0,
                        local_allocated_buffer.type.layout,
                        storage_kind.smemCluster)


@tl.builtin
def remote_shmem_store(
    dst: tlx.buffered_tensor,
    src: tl.tensor,
    remote_cta_rank,
    _semantic=None,
) -> tl.tensor:
    """Store a distributed tensor into remote shared memory."""
    assert dst.type.storage == tlx.storage_kind.smem
    assert remote_cta_rank is not None
    remote_cta_rank_handle = _get_remote_cta_rank_handle(
        remote_cta_rank, _semantic)
    _semantic.builder.utlx_remote_shmem_store(
        [src.handle, dst.handle, remote_cta_rank_handle])
    return tl.tensor(src.handle, tl.void)


@tl.builtin
def async_remote_shmem_store(
    dst: tlx.buffered_tensor,
    src: tl.tensor,
    remote_cta_rank,
    barrier: tlx.mbarrier,
    _semantic=None,
) -> tl.tensor:
    """Asynchronously store a tensor into remote shared memory."""
    assert dst.type.storage == tlx.storage_kind.smem
    assert remote_cta_rank is not None
    assert barrier is not None
    remote_cta_rank_handle = _get_remote_cta_rank_handle(
        remote_cta_rank, _semantic)
    _semantic.builder.utlx_async_remote_shmem_store(
        [src.handle, dst.handle, remote_cta_rank_handle, barrier.handle])
    return tl.tensor(src.handle, tl.void)


@tl.builtin
def subslice(
    local_allocated_buffer: tlx.buffered_tensor,
    offset: int,
    size: int,
    _semantic=None,
) -> tlx.buffered_tensor:
    """Returns a subslice of the buffer (in TMEM) along the innermost dimension."""
    assert local_allocated_buffer.type.storage == tlx.storage_kind.tmem, "subslice is only supported for tmem"
    subslice_shape = [dim for dim in local_allocated_buffer.type.shape[:-1]
                      ] + [size]
    return tlx.buffered_tensor(
        # utlx_tmem_subslice, not upstream's create_tmem_subslice: the
        # upstream binding wants a caller-computed result type, and deriving it
        # in the plugin preserves the source memdesc's encoding and alloc_shape.
        _semantic.builder.utlx_tmem_subslice([
            local_allocated_buffer.handle,
            _semantic.builder.get_int32(int(tl._unwrap_if_constexpr(offset))),
            _semantic.builder.get_int32(int(tl._unwrap_if_constexpr(size))),
        ]),
        local_allocated_buffer.type.element_ty,
        subslice_shape,
        local_allocated_buffer.type.num,
        local_allocated_buffer.type.storage,
        local_allocated_buffer.type.layout,
    )


@tl.builtin
def local_slice(
    buffer: tlx.buffered_tensor,
    offset: list,
    shape: list,
    _semantic=None,
) -> tlx.buffered_tensor:
    """Returns a slice of the buffer."""
    if buffer.type.storage == tlx.storage_kind.tmem:
        assert len(offset) == 2 and len(shape) == 2
        assert offset[0] == 0
        assert shape[0] == buffer.type.shape[0]
        return subslice(buffer, offset[1], shape[1], _semantic=_semantic)
    else:
        # See the note in subslice() on why this goes through the plugin op.
        slice_handle = _semantic.builder.utlx_memdesc_subslice(
            [buffer.handle] + [
                _semantic.builder.get_int32(int(tl._unwrap_if_constexpr(o)))
                for o in offset
            ] + [
                _semantic.builder.get_int32(int(tl._unwrap_if_constexpr(s)))
                for s in shape
            ])
        return tlx.buffered_tensor(
            slice_handle,
            buffer.type.scalar,
            shape,
            0,
            buffer.type.storage,
            buffer.type.layout,
        )


@tl.builtin
def local_trans(input: tlx.buffered_tensor,
                dims: Tuple[int, ...] = (1, 0),
                _semantic=None) -> tlx.buffered_tensor:
    """Permutes the dimensions of a buffered tensor."""
    if len(input.type.shape) != len(dims):
        raise ValueError(
            "permute dims must have the same length as input shape")
    if sorted(tl._unwrap_if_constexpr(d)
              for d in dims) != list(range(len(dims))):
        raise ValueError(
            f"permute dims must be a permutation of 0, 1, ..., n-1, but were {dims}"
        )

    permuted_handle = _semantic.builder.create_memdesc_trans(
        input.handle, dims)
    return input.make_permute(permuted_handle, dims)


@tl.builtin
def local_reinterpret(
    src: tlx.buffered_tensor,
    dtype: tl.dtype,
    shape=None,
    layout=None,
    pin=True,
    _semantic=None,
) -> tlx.buffered_tensor:
    """Reinterpret the dtype and shape of a buffered tensor.

    With ``layout`` the view also takes that explicit shared-memory layout, as
    in fork TLX. ``pin`` is accepted for compatibility: explicit shared layouts
    are always kept as given here. Without ``layout`` the source layout is
    preserved.
    """
    layout = tl._unwrap_if_constexpr(layout)
    pin = tl._unwrap_if_constexpr(pin)
    assert isinstance(
        pin, bool), (f"pin must be a constexpr bool, got {type(pin).__name__}")
    if shape is None:
        shape = src.type.shape
    else:
        assert isinstance(
            src, tlx.buffered_tensor
        ) and src.type.storage == tlx.storage_kind.smem, (
            "TLX local_reinterpret with reshaping only supports SMEM")
    shape = [int(tl._unwrap_if_constexpr(d)) for d in shape]

    b = _semantic.builder
    if layout is not None:
        assert (src.type.storage == tlx.storage_kind.smem
                and isinstance(layout, tlx.shared_layout_encoding)), (
                    "TLX local_reinterpret only supports explicit "
                    "shared-memory layouts")
        ty = b.get_shared_mem_desc_ty(dtype.to_ir(b), shape, layout.to_ir(b),
                                      shape)
        handle = b.create_memdesc_reinterpret(ty, src.handle)
    else:
        handle = b.utlx_memdesc_reinterpret(
            [src.handle, b.get_null_value(dtype.to_ir(b))] +
            [b.get_int32(d) for d in shape])
        layout = src.type.layout
    return tlx.buffered_tensor(handle, dtype, shape, src.type.num,
                               src.type.storage, layout)


@tl.builtin
def local_reshape(
    src: tlx.buffered_tensor,
    shape: list[tl.constexpr],
    _semantic=None,
) -> tlx.buffered_tensor:
    """Reshape a shared-memory descriptor without moving data."""
    assert isinstance(
        src,
        tlx.buffered_tensor) and src.type.storage == tlx.storage_kind.smem, (
            "TLX local_reshape only supports SMEM")
    shape = [int(tl._unwrap_if_constexpr(d)) for d in shape]
    b = _semantic.builder
    handle = checked_handle(
        b.utlx_memdesc_reshape([src.handle] + [b.get_int64(d) for d in shape]),
        "local_reshape")
    layout = tlx.swizzled_shared_layout_encoding.make_default(rank=len(shape))
    return tlx.buffered_tensor(handle, src.type.scalar, shape, src.type.num,
                               src.type.storage, layout)


@tl.builtin
def local_gather(
    src: tlx.buffered_tensor,
    indices: tl.tensor,
    axis: int,
    token: Optional[tlx.async_token] = None,
    _semantic=None,
) -> tl.tensor:
    """Gather elements from shared memory along ``axis`` at ``indices``.

    ``result[i...] = src[i... with i[axis] replaced by indices[i...]]``; the
    result has the shape of ``indices``. ``token`` is accepted for
    compatibility with fork TLX and not used.
    """
    assert src.type.storage == tlx.storage_kind.smem, "local_gather only supports shared memory!"
    axis = int(tl._unwrap_if_constexpr(axis))
    indices = _semantic._drop_layout(indices) if hasattr(
        _semantic, "_drop_layout") else indices
    b = _semantic.builder
    handle = checked_handle(
        b.utlx_local_gather([src.handle, indices.handle,
                             b.get_int32(axis)]), "local_gather")
    return tl.tensor(handle,
                     tl.block_type(src.type.element_ty, indices.type.shape))


@tl.builtin
def local_scatter(
    dst: tlx.buffered_tensor,
    src: tl.tensor,
    indices: tl.tensor,
    axis: int,
    token: Optional[tlx.async_token] = None,
    _semantic=None,
) -> tl.tensor:
    """Scatter ``src`` into shared memory along ``axis`` at ``indices``.

    ``dst[i... with i[axis] replaced by indices[i...]] = src[i...]``; ``src``
    and ``indices`` have the same shape. Where two elements hit the same
    location, which one lands is unspecified. ``token`` is accepted for
    compatibility with fork TLX and not used.
    """
    assert dst.type.storage == tlx.storage_kind.smem, "local_scatter only supports shared memory!"
    axis = int(tl._unwrap_if_constexpr(axis))
    if hasattr(_semantic, "_drop_layout"):
        src, indices = _semantic._drop_layout(src), _semantic._drop_layout(
            indices)
    b = _semantic.builder
    b.utlx_local_scatter(
        [dst.handle, src.handle, indices.handle,
         b.get_int32(axis)])
    return tl.tensor(src.handle, tl.void)


@tl.builtin
def async_load(
    src: tl.tensor,
    result: tlx.buffered_tensor,
    mask=None,
    other=None,
    cache_modifier: str = "",
    eviction_policy: str = "",
    is_volatile: bool = False,
    bulk: bool = False,
    bulk_size=None,
    barrier: Optional[tlx.mbarrier] = None,
    _semantic=None,
) -> tlx.async_token:
    """Loads buffer from global to local memory asynchronously.

    AMD targets do not support ``is_volatile=True`` for async copies.
    """
    # The portable async builder does not carry volatility. Reject it before
    # either AMD lowering path can silently compile a nonvolatile copy.
    if tl._unwrap_if_constexpr(is_volatile) and _detect_amd(_semantic.builder):
        raise ValueError(
            "volatile async copy to local is not supported on AMD targets")
    bulk = tl._unwrap_if_constexpr(bulk)

    if bulk:
        assert len(result.type.shape
                   ) == 1, "bulk async_load requires a 1D result buffer"
        assert barrier is not None, "bulk async_load requires a barrier"
        assert mask is None and other is None

        dest_bytes = result.type.shape[0] * (
            result.type.element_ty.primitive_bitwidth // 8)
        if bulk_size is None:
            bulk_size = dest_bytes

        const_bulk_size = None
        if isinstance(bulk_size, tl.constexpr):
            const_bulk_size = bulk_size.value
            bulk_size_handle = _semantic.builder.get_int32(bulk_size.value)
        elif isinstance(bulk_size, tl.tensor):
            bulk_size_handle = bulk_size.handle
        else:
            const_bulk_size = int(bulk_size)
            bulk_size_handle = _semantic.builder.get_int32(int(bulk_size))
        if const_bulk_size is not None:
            assert const_bulk_size <= dest_bytes, (
                f"bulk_size ({const_bulk_size}) exceeds destination buffer size ({dest_bytes} bytes)"
            )

        _semantic._str_to_load_cache_modifier(cache_modifier)
        _semantic._str_to_eviction_policy(eviction_policy)
        token = _semantic.builder.utlx_async_load([
            src.handle, result.handle, bulk_size_handle, barrier.handle,
            _semantic.builder.get_int32(1)
        ])  # useBulk=1
        return tlx.async_token(checked_handle(token, "async_load"))

    assert bulk_size is None, "bulk_size requires bulk=True"
    assert barrier is None, "barrier requires bulk=True"

    mask = tl._unwrap_if_constexpr(mask)
    other = tl._unwrap_if_constexpr(other)
    if mask is not None:
        mask = _semantic.to_tensor(mask)
    if other is not None:
        other = _semantic.to_tensor(other)

    if src.type.is_ptr() and src.type.element_ty.is_block():
        raise NotImplementedError(
            "async_load by block pointer is not supported yet")
    else:
        _, src, mask, other, _ = _semantic._prepare_legacy_load(
            src, mask, other, None, None)

    _semantic._str_to_load_cache_modifier(cache_modifier)
    _semantic._str_to_eviction_policy(eviction_policy)

    args = [src.handle, result.handle]
    if mask is not None:
        args.append(mask.handle)
    if other is not None:
        args.append(other.handle)
    args.append(_semantic.builder.get_int32(0))  # useBulk=0
    token = _semantic.builder.utlx_async_load(args)
    return tlx.async_token(checked_handle(token, "async_load"))


@tl.builtin
def async_load_commit_group(
    tokens=None,
    _semantic=None,
) -> tlx.async_token:
    """Commits all prior async_load ops into an async group."""
    if tokens is None:
        tokens = []
    handles = [
        t.handle for t in tokens if t is not None and t.handle is not None
    ]
    result = _semantic.builder.utlx_async_commit_group(handles)
    return tlx.async_token(result)


@tl.builtin
def async_load_wait_group(
    pendings: tl.constexpr,
    tokens=None,
    _semantic=None,
) -> tlx.async_token:
    """Wait for completion of prior asynchronous copy operations."""
    pendings = tl._unwrap_if_constexpr(pendings)
    if tokens is None:
        tokens = []
    handles = [
        t.handle for t in tokens if t is not None and t.handle is not None
    ]
    args = [_semantic.builder.get_int32(pendings)] + handles
    token = _semantic.builder.utlx_async_wait_group(args)
    return tlx.async_token(checked_handle(token, "async_load_wait_group"))


@tl.builtin
def local_load(
    src: tlx.buffered_tensor,
    token: Optional[tlx.async_token] = None,
    layout=None,
    relaxed=False,
    rematerialize_coordinates=False,
    rematerialize_coordinates_group=None,
    _semantic=None,
) -> tl.tensor:
    """Load from SMEM/TMEM buffer into a register tensor.

    ``layout`` optionally names the register layout the result should land in
    (a carrier from e.g. ``amd_mfma_layout`` / ``dot_operand_layout``), matching
    the ``layout=`` that ``local_alloc`` already accepts.

    ``relaxed`` and ``rematerialize_coordinates(_group)`` are Meta-fork AMD
    lowering hints (skip the redundant async-copy dependency/wait count after
    an explicit wait; recompute LDS addresses at the load). They are accepted
    and ignored: the load keeps upstream's conservative wait tracking and
    addressing, which yields the same values.
    """
    block_type = tl.block_type(src.type.element_ty, src.type.shape)
    storage = src.type.storage
    if storage == tlx.storage_kind.tmem:
        _assert_blackwell_for_tmem(_semantic.builder.options.arch)
        tmem_layout = _create_tmem_compatible_tensor_layout(
            _semantic.builder, src)
        # utlx_tmem_load, not upstream's create_tmem_load: the upstream
        # binding wants a concrete distributed result type, while uTLX defers
        # the register layout to PropagateLayout via the carrier below.
        load_args = [src.handle, tmem_layout]
        if token is not None and token.handle is not None:
            load_args.append(token.handle)
        load_handle = _semantic.builder.utlx_tmem_load(load_args)
        output = _semantic.builder.utlx_release_layout([load_handle])
        return tl.tensor(output, block_type)
    else:
        args = [src.handle]
        if token is not None and token.handle is not None:
            args.append(token.handle)
        output = _semantic.builder.utlx_local_load(args)
        result = tl.tensor(output, block_type)
        if layout is not None:
            from .layout_ops import _require
            result = _require(_semantic, result, layout, pin=True)
        return result


@tl.builtin
def local_store(
    dst: tlx.buffered_tensor,
    src: tl.tensor,
    _semantic=None,
) -> tl.tensor:
    """Store a register tensor into an SMEM/TMEM buffer."""
    storage = dst.type.storage
    if storage == tlx.storage_kind.tmem:
        _assert_blackwell_for_tmem(_semantic.builder.options.arch)
        tmem_layout = _create_tmem_compatible_tensor_layout(
            _semantic.builder, dst)
        src_handle = _semantic.builder.utlx_require_with_layout_carrier(
            [src.handle, tmem_layout])
        # See the note in local_load; the plugin op also supplies the
        # predicate operand that upstream's TMEMStoreOp requires.
        _semantic.builder.utlx_tmem_store([dst.handle, src_handle])
        return tl.tensor(src_handle, tl.void)

    _semantic.builder.utlx_local_store([dst.handle, src.handle])
    return tl.tensor(src.handle, tl.void)


@tl.builtin
def tmem_copy(
    src: tlx.buffered_tensor,
    dst: tlx.buffered_tensor,
    _semantic=None,
) -> None:
    """Asynchronous copy from shared memory to tensor memory (tcgen05.cp)."""
    assert isinstance(src,
                      tlx.buffered_tensor), "source must be a buffered tensor"
    assert isinstance(
        dst, tlx.buffered_tensor), "destination must be a buffered tensor"
    assert src.type.storage == tlx.storage_kind.smem, "source must be in shared memory"
    assert dst.type.storage == tlx.storage_kind.tmem, "destination must be in tensor memory"
    _assert_blackwell_for_tmem(_semantic.builder.options.arch)
    _semantic.builder.create_tmem_copy(src.handle, dst.handle)


@tl.builtin
def async_store(
    dst_global_ptr: tl.tensor,
    src_smem: tlx.buffered_tensor,
    size: tl.tensor,
    _semantic=None,
) -> None:
    """Asynchronously copy from shared memory to global memory."""
    if isinstance(size, tl.constexpr):
        size_handle = _semantic._convert_elem_to_ir_value(size.value,
                                                          require_i64=False)
    elif isinstance(size, tl.tensor):
        size_handle = size.handle
    else:
        size_handle = _semantic._convert_elem_to_ir_value(size,
                                                          require_i64=False)
    _semantic.builder.utlx_async_store(
        [src_smem.handle, dst_global_ptr.handle, size_handle])


@tl.builtin
def fence(scope: tl.constexpr, _semantic=None) -> None:
    """Memory fence with the specified scope."""
    scope = tl._unwrap_if_constexpr(scope)
    if scope == "async_shared":
        _semantic.builder.create_fence_async_shared(False)
    elif scope in ("gpu", "sys"):
        scope_val = 0 if scope == "gpu" else 1
        _semantic.builder.utlx_fence([_semantic.builder.get_int32(scope_val)])
    else:
        raise ValueError(
            f"fence scope must be 'gpu', 'sys', or 'async_shared', got '{scope}'"
        )


@tl.builtin
def fence_async_shared(_semantic=None) -> None:
    """Deprecated: use fence('async_shared') instead."""
    _semantic.builder.create_fence_async_shared(False)


@tl.builtin
def allocate_tensor_descriptor(
    num: tl.constexpr,
    _semantic=None,
) -> tlx.tensor_descriptor_ptr:
    """Allocate buffer in global memory for tensor descriptor storage."""
    if not isinstance(num, tl.constexpr):
        raise ValueError("`num` must be a constexpr")

    unwrapped_num = tl._unwrap_if_constexpr(num)
    descriptor_size = 128
    nbytes = descriptor_size * unwrapped_num
    alignment = 128

    tensor_handle = checked_handle(
        _semantic.builder.utlx_global_scratch_alloc([
            _semantic.builder.get_int32(nbytes),
            _semantic.builder.get_int32(alignment)
        ]), "allocate_tensor_descriptor")
    return tlx.tensor_descriptor_ptr(tensor_handle, unwrapped_num,
                                     descriptor_size)


@tl.builtin
def make_tensor_descriptor(
    desc_ptr,
    base: tl.tensor,
    shape: list,
    strides: list,
    block_shape: list,
    padding_option="zero",
    _semantic=None,
) -> tl.tensor_descriptor_base:
    """Create a TMA descriptor on device."""
    desc_ptr = tl._unwrap_if_constexpr(desc_ptr)
    if desc_ptr is not None and not isinstance(desc_ptr,
                                               tlx.tensor_descriptor_ptr):
        raise TypeError(
            f"desc_ptr must be None or tlx.tensor_descriptor_ptr, got {type(desc_ptr)}"
        )
    ndim = len(shape)
    if not (1 <= ndim <= 5):
        raise ValueError(f"Expected 1 <= ndim <= 5 but got {ndim} dimensions")
    if len(strides) != ndim:
        raise ValueError(f"Expected {ndim} strides but got {len(strides)}")
    if len(block_shape) != ndim:
        raise ValueError(
            f"Expected block_shape to have {ndim} dimensions but got {len(block_shape)}"
        )
    assert isinstance(base.dtype, tl.pointer_type)

    elem_size = base.dtype.element_ty.primitive_bitwidth // 8
    contig_dim_size = tl._unwrap_if_constexpr(block_shape[-1])
    if contig_dim_size * elem_size < 16:
        raise ValueError(
            f"Descriptor block shape must have at least 16 bytes in the last dimension, "
            f"but got {contig_dim_size} * {elem_size} = {contig_dim_size * elem_size} bytes"
        )
    last_stride = tl._unwrap_if_constexpr(strides[-1])
    if last_stride != 1:
        raise ValueError(
            f"Tensor descriptor last dim stride must be 1 but got {last_stride}"
        )

    shape = [_semantic.make_scalar(x, tl.int32) for x in shape]
    strides = [
        _semantic.make_scalar(tl._unwrap_if_constexpr(x), tl.int64)
        for x in strides
    ]
    block_shape = tl._unwrap_shape(block_shape)

    assert isinstance(base.type, tl.pointer_type)
    block_type = tl.block_type(base.type.element_ty, block_shape)
    base_handle = base.handle
    is_signed_int = base.type.element_ty.is_int_signed()
    padding = _semantic._str_to_padding_option(padding_option)

    if base.type.element_ty.is_int() and padding == ir.PADDING_OPTION.PAD_NAN:
        raise ValueError(
            "Padding option `nan` is not supported for integer blocks")

    desc_handle = desc_ptr.handle if desc_ptr is not None else None
    if desc_handle:
        handle = _semantic.builder.create_make_tensor_descriptor(
            base_handle, [s.handle for s in shape],
            [s.handle for s in strides], desc_handle, block_shape,
            is_signed_int, padding)
    else:
        handle = _semantic.builder.create_make_tensor_descriptor(
            base_handle, [s.handle for s in shape],
            [s.handle for s in strides], block_shape, is_signed_int, padding)
    return tl.tensor_descriptor(handle, shape, strides, block_type)


@tl.builtin
def reinterpret_tensor_descriptor(
    desc_ptr: tlx.tensor_descriptor_ptr,
    block_shape: list,
    dtype: tl.dtype,
    _semantic=None,
) -> tl.tensor_descriptor_base:
    """Reinterpret a tensor descriptor pointer as a TMA-backed tensor descriptor."""
    if not isinstance(desc_ptr, tlx.tensor_descriptor_ptr):
        raise TypeError(
            f"desc_ptr must be tlx.tensor_descriptor_ptr, got {type(desc_ptr)}"
        )

    ptr_type = tl.pointer_type(tl.int8)
    tensor_wrapper = tl.tensor(desc_ptr.handle, ptr_type)
    block_ty = tl.block_type(tl._unwrap_if_constexpr(dtype), block_shape)
    return _semantic.reinterpret_tensor_descriptor(tensor_wrapper, block_ty)


@tl.builtin
def async_descriptor_load(
    desc: tl.tensor_descriptor_base,
    result: tlx.buffered_tensor,
    offsets: list,
    barrier: tlx.mbarrier,
    pred: tl.tensor = None,
    cache_modifier: str = "",
    eviction_policy: str = "",
    multicast_targets: Optional[list] = None,
    two_ctas=False,
    _semantic=None,
) -> None:
    """Asynchronously load a tensor tile from global memory via TMA.

    `two_ctas` requests the 2-CTA multicast form. Upstream spells that as the
    copy's `multicast` flag and ands it with whether the destination actually
    has a CGA broadcast, so it degrades to a plain copy on one CTA.
    """
    from .mma_ops import require_nv_mma_shared_layout
    if multicast_targets is None:
        multicast_targets = []
    eviction_policy = tl._unwrap_if_constexpr(eviction_policy)
    assert eviction_policy in ("", "evict_first", "evict_last"), \
        f"eviction_policy must be '', 'evict_first', or 'evict_last', got '{eviction_policy}'"
    assert isinstance(desc, tl.tensor_descriptor_base)
    ndim = len(desc.block_shape)
    assert len(offsets) == ndim
    result_handle = require_nv_mma_shared_layout(result, True,
                                                 _semantic.builder)
    # An explicit NVMMA view (e.g. narrower-swizzled atoms) needs the
    # descriptor to carry its layout for the copy to verify.
    _semantic.builder.utlx_match_tensor_desc_layout(
        [desc.handle, result_handle])
    offsets = _semantic._convert_to_ir_values(offsets, require_i64=False)
    if pred is None:
        pred_handle = _semantic.builder.get_int1(True)
    else:
        pred_handle = pred.handle
    multicast = (len(multicast_targets) > 0
                 or bool(tl._unwrap_if_constexpr(two_ctas)))
    # Use gluon: create_async_tma_copy_global_to_local(desc, coord, barrier, result, pred, multicast, offsets)
    _semantic.builder.create_async_tma_copy_global_to_local(
        desc.handle, offsets, barrier.handle, result_handle, pred_handle,
        multicast, None)


def _descriptor_row_operands(desc, buffer, x_offsets, y_offset, semantic):
    from .mma_ops import require_nv_mma_shared_layout

    builder = semantic.builder
    arch = builder.options.arch
    if not isinstance(
            arch,
            str) or not arch.startswith("sm") or cuda_parse_arch(arch) < 100:
        raise NotImplementedError(
            "TMA gather and scatter require Blackwell or newer")
    if not isinstance(desc, tl.tensor_descriptor_base):
        raise TypeError("desc must be a tensor descriptor")
    if not isinstance(
            buffer,
            tlx.buffered_tensor) or buffer.type.storage != storage_kind.smem:
        raise TypeError("buffer must be a buffered tensor in SMEM")
    block_shape = [int(d) for d in desc.block_shape]
    if len(block_shape) != 2 or block_shape[0] != 1:
        raise ValueError("descriptor must have block shape [1, columns]")
    if (not isinstance(x_offsets, tl.tensor) or not x_offsets.type.is_block()
            or len(x_offsets.shape) != 1
            or x_offsets.dtype not in (tl.int16, tl.int32)):
        raise TypeError("x_offsets must be a 1D int16 or int32 tensor")
    rows = int(x_offsets.shape[0])
    if rows < 8 or rows % 4:
        raise ValueError(
            "x_offsets must have at least 8 rows and be a multiple of 4")
    if [int(d) for d in buffer.shape] != [rows, block_shape[1]
                                          ] or buffer.dtype != desc.dtype:
        raise ValueError(
            "buffer shape and dtype must match the row offsets and descriptor")
    if desc.dtype.primitive_bitwidth > 32:
        raise ValueError(
            "TMA gather and scatter require an element width of at most 32 bits"
        )
    if block_shape[1] < 32 // desc.dtype.primitive_bitwidth * 8:
        raise ValueError(
            "descriptor block is too narrow for TMA gather or scatter")

    y_offset = semantic.to_tensor(y_offset)
    if y_offset.type.is_block() or not y_offset.dtype.is_int():
        raise TypeError("y_offset must be a scalar integer")
    y_offset = semantic.cast(y_offset, tl.int32)
    x_offsets = semantic.cast(x_offsets, tl.int32)
    handle = require_nv_mma_shared_layout(buffer, True, builder)
    builder.utlx_match_tensor_desc_layout(
        [desc.handle, handle, builder.get_int1(True)])
    return handle, x_offsets.handle, y_offset.handle


@tl.builtin
def async_descriptor_gather(
    desc: tl.tensor_descriptor_base,
    result: tlx.buffered_tensor,
    x_offsets: tl.tensor,
    y_offset: tl.tensor,
    barrier: tlx.mbarrier,
    pred: tl.tensor = None,
    multicast: bool = False,
    _semantic=None,
) -> None:
    """Gather global rows into shared memory through a Blackwell TMA descriptor.

    Expect the transfer bytes on ``barrier`` before the gather, then wait on
    it before reading the result. ``y_offset`` selects the same column in
    each row.
    """
    if not isinstance(barrier, tlx.mbarrier):
        raise TypeError("barrier must be an mbarrier")
    multicast = tl._unwrap_if_constexpr(multicast)
    if not isinstance(multicast, bool):
        raise TypeError("multicast must be a constexpr bool")
    result_handle, x_handle, y_handle = _descriptor_row_operands(
        desc, result, x_offsets, y_offset, _semantic)
    pred = tl._unwrap_if_constexpr(pred)
    pred = _semantic.to_tensor(True if pred is None else pred)
    if pred.type.is_block():
        raise TypeError("pred must be scalar")
    pred = _semantic.cast(pred, tl.int1)
    _semantic.builder.create_async_tma_gather(desc.handle, x_handle, y_handle,
                                              barrier.handle, result_handle,
                                              pred.handle, multicast)


@tl.builtin
def async_descriptor_prefetch_tensor(
    desc: tl.tensor_descriptor_base,
    offsets: list,
    pred: tl.tensor = None,
    eviction_policy: str = "",
    _semantic=None,
) -> None:
    """Hint hardware to prefetch a tensor tile into L2 cache via TMA."""
    eviction_policy = tl._unwrap_if_constexpr(eviction_policy)
    assert eviction_policy in ("", "evict_first", "evict_last"), \
        f"eviction_policy must be '', 'evict_first', or 'evict_last', got '{eviction_policy}'"
    assert isinstance(desc, tl.tensor_descriptor_base)
    ndim = len(desc.block_shape)
    assert len(offsets) == ndim
    offsets = _semantic._convert_to_ir_values(offsets, require_i64=False)
    _semantic._str_to_eviction_policy(eviction_policy)
    if pred is None:
        pred_handle = _semantic.builder.get_int1(True)
    else:
        pred_handle = pred.handle
    _semantic.builder.utlx_async_tma_prefetch([desc.handle] + offsets +
                                              [pred_handle])


@tl.builtin
def prefetch(pointer, level="L2", mask=None, tensormap=False, _semantic=None):
    """Prefetch hint for a pointer tensor, or for a TMA descriptor object.

    The fork lowers this to ``ttng.prefetch`` / ``ttng.prefetch_tensormap``,
    neither of which stock Triton has. A prefetch only warms a cache, so here
    it checks its arguments as the fork does and emits nothing: kernels that
    use it compile and compute the same result, without the hint.
    """
    level = tl._unwrap_if_constexpr(level)
    if tl._unwrap_if_constexpr(tensormap):
        assert isinstance(pointer, tl.tensor_descriptor_base), \
            "prefetch(tensormap=True) takes a tensor descriptor"
        return
    assert level in ("L1", "L2"), f"level must be 'L1' or 'L2', got '{level}'"


@tl.builtin
def async_descriptor_store(
    desc: tl.tensor_descriptor_base,
    source: tlx.buffered_tensor,
    offsets: list,
    eviction_policy: str = "",
    store_reduce: str = "",
    _semantic=None,
) -> None:
    """Asynchronously store data from shared memory to global memory via TMA."""
    from .mma_ops import require_nv_mma_shared_layout
    assert isinstance(desc, tl.tensor_descriptor_base)
    eviction_policy = tl._unwrap_if_constexpr(eviction_policy)
    assert eviction_policy in ("", "evict_first", "evict_last"), \
        f"eviction_policy must be '', 'evict_first', or 'evict_last', got '{eviction_policy}'"
    store_reduce = tl._unwrap_if_constexpr(store_reduce)
    assert store_reduce in ("", "add", "min", "max", "and", "or", "xor"), \
        f"store_reduce must be one of '', 'add', 'min', 'max', 'and', 'or', 'xor', got '{store_reduce}'"

    ndim = len(desc.block_shape)
    assert len(offsets) == ndim
    source_handle = require_nv_mma_shared_layout(source, True,
                                                 _semantic.builder)
    _semantic.builder.utlx_match_tensor_desc_layout(
        [desc.handle, source_handle])
    offsets = _semantic._convert_to_ir_values(offsets, require_i64=False)

    if store_reduce == "":
        # Use gluon: create_async_tma_copy_local_to_global(desc, coord, src)
        _semantic.builder.create_async_tma_copy_local_to_global(
            desc.handle, offsets, source_handle)
    else:
        reduce_kind_map = {
            "add": ir.DESCRIPTOR_REDUCE_KIND.ADD,
            "min": ir.DESCRIPTOR_REDUCE_KIND.MIN,
            "max": ir.DESCRIPTOR_REDUCE_KIND.MAX,
            "and": ir.DESCRIPTOR_REDUCE_KIND.AND,
            "or": ir.DESCRIPTOR_REDUCE_KIND.OR,
            "xor": ir.DESCRIPTOR_REDUCE_KIND.XOR,
        }
        reduce_kind = reduce_kind_map[store_reduce]
        # Use gluon: create_async_tma_reduce(kind, desc, coord, src)
        _semantic.builder.create_async_tma_reduce(reduce_kind, desc.handle,
                                                  offsets, source_handle)


@tl.builtin
def async_descriptor_scatter(
    desc: tl.tensor_descriptor_base,
    source: tlx.buffered_tensor,
    x_offsets: tl.tensor,
    y_offset: tl.tensor,
    _semantic=None,
) -> None:
    """Scatter shared rows to global memory through a Blackwell TMA descriptor.

    Wait with ``async_descriptor_store_wait`` before reusing the source.
    """
    source_handle, x_handle, y_handle = _descriptor_row_operands(
        desc, source, x_offsets, y_offset, _semantic)
    _semantic.builder.create_async_tma_scatter(desc.handle, x_handle, y_handle,
                                               source_handle)


@tl.builtin
def async_descriptor_store_wait(
    pendings: tl.constexpr,
    read_only: tl.constexpr = True,
    _semantic=None,
) -> None:
    """Wait for completion of prior asynchronous TMA store operations.

    ``read_only`` waits only until the pending stores have released their
    shared-memory sources, which is what this op did before Triton made the
    stronger HBM-visibility wait available; it stays the default here too.
    """
    pendings = tl._unwrap_if_constexpr(pendings)
    read_only = tl._unwrap_if_constexpr(read_only)
    # Use gluon: create_async_tma_store_wait(pendings, read_only)
    _semantic.builder.create_async_tma_store_wait(pendings, read_only)


# ---------------------------------------------------------------------------
# AMD TDM ops (CDNA5 Tensor Data Mover)
# ---------------------------------------------------------------------------
# TLX spellings of upstream Triton's Gluon cdna5.tdm builtins
# (triton.experimental.gluon.language.amd.cdna5.tdm in triton-lang/triton).
# Each lowers through a portable plugin op (utlx_async_tdm_*, see
# ops/NewOps.cpp) that creates the amdg.* MLIR op by registered name, so the
# same kernel source builds on a Triton whose AMD dialect is absent -- the
# op then reports itself unavailable via checked_handle instead of failing
# to build. Descriptors come from make_tensor_descriptor above; destinations
# and sources are tlx.buffered_tensor shared-memory buffers, as with
# async_descriptor_load/store.

_TDM_CACHE_CODES = {
    "": -1,
    "none": 0,
    ".ca": 1,
    "ca": 1,
    ".cg": 2,
    "cg": 2,
    ".wb": 3,
    "wb": 3,
    ".cs": 4,
    "cs": 4,
    ".wt": 5,
    "wt": 5,
    ".cv": 6,
    "cv": 6,
}
_TDM_SCOPE_CODES = {"cta": 0, "gpu": 1, "sys": 2}
_TDM_POLICY_CODES = {
    "regular": 0,
    "none": 1,
    "high": 2,
    "last_use": 3,
}


def _tdm_code(table, value, what):
    value = tl._unwrap_if_constexpr(value)
    if value is None:
        return -1
    if value not in table:
        raise ValueError(
            f"tdm {what} must be one of {sorted(table)}, got '{value}'")
    return table[value]


def _tdm_attr_handles(_semantic, cache_modifier, scope, cache_policy,
                      with_cache):
    """Encode TDM op attributes as trailing i32 constants for the plugin."""
    builder = _semantic.builder
    handles = []
    if with_cache:
        handles.append(
            builder.get_int32(
                _tdm_code(_TDM_CACHE_CODES, cache_modifier, "cache_modifier")))
    handles.append(
        builder.get_int32(_tdm_code(_TDM_SCOPE_CODES, scope, "scope")))
    handles.append(
        builder.get_int32(
            _tdm_code(_TDM_POLICY_CODES, cache_policy, "cache_policy")))
    return handles


def _tdm_pred_handle(pred, _semantic):
    """Coerce a TDM descriptor predicate to the i32 the op carries."""
    pred = tl._unwrap_if_constexpr(pred)
    if isinstance(pred, bool):
        pred = int(pred)
    pred = _semantic.to_tensor(pred)
    if pred.type.is_int1():
        pred = _semantic.cast(pred, tl.int32)
    assert pred.type.is_int32(), (
        f"Expected pred to be an int32 or int1 value, but got {pred.type}")
    return pred.handle


@tl.builtin
def tdm_update_tensor_descriptor(
    desc: tl.tensor_descriptor_base,
    add_offsets=None,
    set_bounds=None,
    pred=None,
    clamp_bounds=False,
    _semantic=None,
) -> tl.tensor_descriptor_base:
    """Return a copy of a TDM descriptor with selected fields rewritten.

    Mirrors upstream ``tdm.update_tensor_descriptor``: ``add_offsets`` moves
    the tile position only (bounds are untouched), ``set_bounds`` rewrites
    the bounds outright, ``pred`` replaces the predicate, and
    ``clamp_bounds=True`` additionally shrinks the bounds by ``add_offsets``
    so the descriptor carries the out-of-bounds extent of the moved tile.
    """
    if add_offsets is None and set_bounds is None and pred is None:
        raise ValueError(
            "tdm_update_tensor_descriptor requires at least one of "
            "add_offsets, set_bounds, pred")
    clamp_bounds = tl._unwrap_if_constexpr(clamp_bounds)
    if clamp_bounds:
        if add_offsets is None:
            raise ValueError(
                "tdm_update_tensor_descriptor: clamp_bounds requires "
                "add_offsets")
        if set_bounds is not None:
            raise ValueError(
                "tdm_update_tensor_descriptor: clamp_bounds and set_bounds "
                "are mutually exclusive")
    rank = len(desc.block_shape)

    builder = _semantic.builder
    args = [desc.handle]
    add_handles = []
    if add_offsets is not None:
        if len(add_offsets) != rank:
            raise ValueError(
                f"add_offsets must have length {rank} (descriptor rank), "
                f"got {len(add_offsets)}")
        add_handles = _semantic._convert_to_ir_values(add_offsets,
                                                      require_i64=False)
    set_handles = []
    if set_bounds is not None:
        if len(set_bounds) != rank:
            raise ValueError(
                f"set_bounds must have length {rank} (descriptor rank), "
                f"got {len(set_bounds)}")
        set_handles = _semantic._convert_to_ir_values(set_bounds,
                                                      require_i64=False)
    args.append(builder.get_int32(len(add_handles)))
    args.extend(add_handles)
    args.append(builder.get_int32(len(set_handles)))
    args.extend(set_handles)
    if pred is not None:
        args.append(builder.get_int32(1))
        args.append(_tdm_pred_handle(pred, _semantic))
    else:
        args.append(builder.get_int32(0))
    args.append(builder.get_int32(1 if clamp_bounds else 0))

    handle = checked_handle(builder.utlx_update_tensor_descriptor(args),
                            "tdm_update_tensor_descriptor")
    if isinstance(desc, tl.tensor_descriptor):
        return tl.tensor_descriptor(handle, list(desc.shape.values),
                                    list(desc.strides.values), desc.block_type)
    return tl.tensor_descriptor_base(handle, desc.block_type)


@tl.builtin
def tdm_async_load(
    desc: tl.tensor_descriptor_base,
    dest: tlx.buffered_tensor,
    offsets=None,
    pred=None,
    mbarrier: Optional[tlx.mbarrier] = None,
    warp_used_hint=None,
    cache_modifier: str = "",
    scope=None,
    cache_policy=None,
    *,
    clamp_bounds: tl.constexpr = True,
    _semantic=None,
) -> tlx.async_token:
    """Asynchronously copy a descriptor tile from global to shared memory.

    TLX spelling of upstream ``tdm.async_load``. As upstream, the descriptor
    is expected to be positioned already (see tdm_update_tensor_descriptor);
    passing ``offsets`` (and optionally ``pred``) positions it immediately
    before the copy as a convenience. By default, this also shrinks the bounds
    by ``offsets``; set ``clamp_bounds=False`` to preserve the original bounds.
    """
    if offsets:
        eff_pred = True if pred is None else pred
        desc = tdm_update_tensor_descriptor(desc,
                                            add_offsets=offsets,
                                            pred=eff_pred,
                                            clamp_bounds=clamp_bounds,
                                            _semantic=_semantic)
    elif pred is not None:
        desc = tdm_update_tensor_descriptor(desc,
                                            pred=pred,
                                            _semantic=_semantic)

    builder = _semantic.builder
    args = [desc.handle, dest.handle]
    if mbarrier is not None:
        args.append(mbarrier.handle)
    args.extend(
        _tdm_attr_handles(_semantic,
                          cache_modifier,
                          scope,
                          cache_policy,
                          with_cache=True))
    hint = tl._unwrap_if_constexpr(warp_used_hint)
    args.append(builder.get_int32(-1 if hint is None else int(hint)))
    token = builder.utlx_async_tdm_copy_global_to_local(args)
    return tlx.async_token(checked_handle(token, "tdm_async_load"))


@tl.builtin
def tdm_async_load_fused(
    members,
    cache_modifier: str = "",
    scope=None,
    cache_policy=None,
    _semantic=None,
) -> tlx.async_token:
    """Issue one fused TDM load for 2-4 (desc, dest, warp_used_hint) members.

    TLX spelling of upstream ``tdm.async_load_fused``. Descriptors must
    already encode their tile offsets, predicates and bounds.
    """
    members = tl._unwrap_if_constexpr(members)
    if not 2 <= len(members) <= 4:
        raise ValueError(
            f"tdm_async_load_fused requires 2 to 4 members, got {len(members)}"
        )
    builder = _semantic.builder
    args = [builder.get_int32(len(members))]
    for desc, dest, hint in members:
        args.append(desc.handle)
    for desc, dest, hint in members:
        args.append(dest.handle)
    for desc, dest, hint in members:
        hint = tl._unwrap_if_constexpr(hint)
        if hint is None:
            raise ValueError(
                "tdm_async_load_fused members require a warp_used_hint")
        args.append(builder.get_int32(int(hint)))
    args.extend(
        _tdm_attr_handles(_semantic,
                          cache_modifier,
                          scope,
                          cache_policy,
                          with_cache=True))
    token = builder.utlx_async_tdm_fused_copy_global_to_local(args)
    return tlx.async_token(checked_handle(token, "tdm_async_load_fused"))


@tl.builtin
def tdm_async_store(
    desc: tl.tensor_descriptor_base,
    src: tlx.buffered_tensor,
    offsets=None,
    mbarrier: Optional[tlx.mbarrier] = None,
    cache_modifier: str = "",
    scope=None,
    cache_policy=None,
    *,
    clamp_bounds: tl.constexpr = True,
    _semantic=None,
) -> tlx.async_token:
    """Asynchronously copy a shared-memory buffer to a descriptor tile.

    TLX spelling of upstream ``tdm.async_store``; see tdm_async_load for how
    ``offsets`` and ``clamp_bounds`` position the descriptor. Stores take no
    ``pred``.
    """
    if offsets:
        desc = tdm_update_tensor_descriptor(desc,
                                            add_offsets=offsets,
                                            clamp_bounds=clamp_bounds,
                                            _semantic=_semantic)
    builder = _semantic.builder
    args = [desc.handle, src.handle]
    if mbarrier is not None:
        args.append(mbarrier.handle)
    args.extend(
        _tdm_attr_handles(_semantic,
                          cache_modifier,
                          scope,
                          cache_policy,
                          with_cache=True))
    token = builder.utlx_async_tdm_copy_local_to_global(args)
    return tlx.async_token(checked_handle(token, "tdm_async_store"))


@tl.builtin
def tdm_async_gather(
    desc: tl.tensor_descriptor_base,
    src_row_indices: tl.tensor,
    dst: tlx.buffered_tensor,
    mbarrier: Optional[tlx.mbarrier] = None,
    scope=None,
    cache_policy=None,
    _semantic=None,
) -> tlx.async_token:
    """Gather non-contiguous global rows into shared memory via TDM.

    TLX spelling of upstream ``tdm.async_gather`` (2D descriptors only; the
    column offset and predicate ride on the descriptor).
    """
    assert len(desc.block_shape) == 2, (
        f"TDM gather only supports 2D tensors, got {len(desc.block_shape)}D")
    builder = _semantic.builder
    args = [desc.handle, src_row_indices.handle, dst.handle]
    if mbarrier is not None:
        args.append(mbarrier.handle)
    args.extend(
        _tdm_attr_handles(_semantic, "", scope, cache_policy,
                          with_cache=False))
    token = builder.utlx_async_tdm_gather(args)
    return tlx.async_token(checked_handle(token, "tdm_async_gather"))


@tl.builtin
def tdm_async_scatter(
    desc: tl.tensor_descriptor_base,
    dst_row_indices: tl.tensor,
    src: tlx.buffered_tensor,
    mbarrier: Optional[tlx.mbarrier] = None,
    scope=None,
    cache_policy=None,
    _semantic=None,
) -> tlx.async_token:
    """Scatter shared memory to non-contiguous global rows via TDM.

    TLX spelling of upstream ``tdm.async_scatter`` (2D descriptors only; the
    column offset rides on the descriptor).
    """
    assert len(desc.block_shape) == 2, (
        f"TDM scatter only supports 2D tensors, got {len(desc.block_shape)}D")
    builder = _semantic.builder
    args = [desc.handle, dst_row_indices.handle, src.handle]
    if mbarrier is not None:
        args.append(mbarrier.handle)
    args.extend(
        _tdm_attr_handles(_semantic, "", scope, cache_policy,
                          with_cache=False))
    token = builder.utlx_async_tdm_scatter(args)
    return tlx.async_token(checked_handle(token, "tdm_async_scatter"))


@tl.builtin
def tdm_prefetch(
    desc: tl.tensor_descriptor_base,
    offsets: list,
    pred=True,
    speculative=False,
    _semantic=None,
) -> None:
    """Prefetch a descriptor tile from global memory into L2.

    TLX spelling of upstream ``tdm.prefetch``.
    """
    builder = _semantic.builder
    offset_handles = _semantic._convert_to_ir_values(offsets,
                                                     require_i64=False)
    pred_handle = _semantic.to_tensor(pred).handle
    speculative = tl._unwrap_if_constexpr(speculative)
    builder.utlx_tdm_prefetch(
        [desc.handle] + offset_handles +
        [pred_handle, builder.get_int32(1 if speculative else 0)])


@tl.builtin
def tdm_async_wait(
    num_outstanding: tl.constexpr = 0,
    tokens=None,
    _semantic=None,
) -> tlx.async_token:
    """Wait until at most ``num_outstanding`` TDM copies are outstanding.

    TLX spelling of upstream ``tdm.async_wait``.
    """
    num_outstanding = tl._unwrap_if_constexpr(num_outstanding)
    if tokens is None:
        tokens = []
    handles = [
        t.handle for t in tokens if t is not None and t.handle is not None
    ]
    args = [_semantic.builder.get_int32(int(num_outstanding))] + handles
    token = _semantic.builder.utlx_async_tdm_wait(args)
    return tlx.async_token(checked_handle(token, "tdm_async_wait"))


# Monkey-patch __getitem__ for indexing support
@tl.builtin
def _buffered_tensor_getitem(self, buffer_idx, _semantic=None):
    return local_view(self, buffer_idx, _semantic=_semantic)


@tl.builtin
def _tensor_descriptor_ptr_getitem(self, index, _semantic=None):
    descriptor_size = self.descriptor_size
    if isinstance(index, tl.tensor):
        index_handle = index.handle
    elif isinstance(index, int) or isinstance(index, tl.constexpr):
        index_val = tl._unwrap_if_constexpr(index)
        index_handle = _semantic.builder.get_int32(index_val)
    else:
        raise TypeError(
            f"Index must be int, constexpr, or tensor, got {type(index)}")

    size_handle = _semantic.builder.get_int32(descriptor_size)
    offset_handle = _semantic.builder.create_mul(index_handle, size_handle)
    indexed_handle = _semantic.builder.create_addptr(self.handle,
                                                     offset_handle)
    return tlx.tensor_descriptor_ptr(indexed_handle, self.num, descriptor_size)


tlx.buffered_tensor.__getitem__ = _buffered_tensor_getitem
tlx.mbarrier.__getitem__ = _buffered_tensor_getitem
tlx.clc_response.__getitem__ = _buffered_tensor_getitem
tlx.tensor_descriptor_ptr.__getitem__ = _tensor_descriptor_ptr_getitem
