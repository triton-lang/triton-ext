"""Meta-fork AMD TLX ops, expressed with upstream Triton.

Meta's fork adds a family of AMD-specific TLX builtins that its gfx9 op
kernels (mm, flash attention, HSTU) and inductor templates call. Most of them
lower to fork-only TTGIR ops whose purpose is scheduling or register
allocation control -- they do not change the values a kernel computes. This
module provides each one on upstream Triton with the same results:

* Value-preserving markers (``amd_register_resident``,
  ``amd_register_class_anchor``, ``amd_mfma_commit``, ``assert_same_layout``)
  validate their arguments as the fork does and return their inputs unchanged.
* The scheduling hints ``amd_sched_barrier``, ``amd_sched_group_barrier`` and
  ``amd_iglp_opt`` emit the same ``rocdl`` intrinsics the fork's builder does,
  and ``assume_uniform`` is ``rocdl.readfirstlane`` on a scalar.
* ``buffer_load_to_local`` is the fork's amdg.buffer_load_to_local, with its
  trusted ``contiguity``, as are ``tlx.buffer_load`` and ``buffer_store``
  (layout_ops); passes/amd/BufferOps.cpp carries them through the stock
  pipeline.
* ``rematerialized_range`` keeps its loop placement and distinct identities
  on AMD, and falls back to ``tl.arange`` elsewhere.
* ``amd_scheduled_mfma`` is ``tl.dot``, and ``buffer_atomic_add`` is
  ``tl.atomic_add`` on ``ptr + offsets``.
* ``extract_slice`` selects the slice with reshape/permute/split rather than
  ``amdg.extract_slice``, which needs encoded types TTIR does not have yet.
* On AMD, ``warp_any`` / ``warp_all`` are wave-local votes (``tlx.wave_vote``,
  lowered to ``llvm.amdgcn.ballot`` after TritonGPU-to-LLVM conversion), and
  ``warp_predicate`` runs ``body`` under a branch on that vote, so a wavefront
  with no active lane skips it, as on the fork. Lanes of a taking wavefront
  that are inactive keep ``inits`` through a select (none with
  ``wave_uniform=True``). Elsewhere both fall back to the conservative forms:
  ``warp_any`` reduces over the whole CTA, ``warp_predicate`` runs the body
  everywhere and selects.

Register-class placement and the fork's MFMA scheduling are still lost.
"""

import builtins

import triton.language as tlang
import triton.language.core as tl
from triton._C.libtriton import ir
from triton.runtime.jit import jit

from . import types as tlx
from .compiler.semantic import _promote
from .layout_ops import _carrier, _carrier_type, _require


def _uw(x):
    return tl._unwrap_if_constexpr(x)


def _is_pow2(n):
    return n > 0 and n & (n - 1) == 0


def _is_amd(semantic):
    """Whether the kernel is being compiled for an AMD (gfx) target."""
    arch = getattr(getattr(semantic.builder, "options", None), "arch", "")
    return isinstance(arch, str) and arch.startswith("gfx")


def _checked(handle, op):
    from ._compat import checked_handle
    return checked_handle(handle, op)


def _check_contiguity(contiguity):
    contiguity = _uw(contiguity)
    assert (isinstance(contiguity, int) and not isinstance(contiguity, bool)
            and _is_pow2(contiguity)), \
        f"contiguity must be a positive power of two, got {contiguity!r}"


def _verify_buffer_ops(ptr, offsets, mask=None, other=None):
    assert ptr.type.is_ptr(), "ptr must be a scalar pointer type"
    assert offsets.type.is_block(), "offsets must be a tensor type"
    assert offsets.dtype.is_int32() or offsets.dtype.is_uint32(), \
        "offsets element type must be int32 or uint32"
    if other is not None:
        assert mask is not None, "when other is set, mask must also be set"


def _native_buffer_ops(semantic, offsets, cache=None, has_result=True):
    """Whether to emit the amdg buffer ops directly, as the fork does.

    Only for offsets with an explicit layout: the ops keep it, and their
    trusted ``contiguity`` holds for it. Coalesce does not lay these ops out,
    so offsets without one take the ``ptr + offsets`` fallback, which it does,
    with the contiguity as axis-analysis hints (:func:`_trusted_ptrs`).
    A cache modifier is set on the op's result afterwards
    (:func:`_set_cache_policy`), which needs Triton 3.9's cache-policy
    attribute and an op with a result; anything else that sets one keeps the
    fallback.
    """
    b = semantic.builder
    if (getattr(b.options, "backend_name", None) != "hip"
            or not hasattr(b, "utlx_buffer_load")
            or not isinstance(offsets.type, _carrier_type)):
        return False
    return not _uw(cache) or (has_result and hasattr(b, "get_cache_policy"))


def _trusted_ptrs(semantic, ptr, offsets, contiguity):
    """``ptr + offsets``, with the fork's trusted ``contiguity`` as hints: runs
    of that many elements along the minor dim, starting aligned."""
    ptrs = semantic.add(ptr, offsets, False)
    contiguity = _uw(contiguity)
    if contiguity > 1 and ptrs.type.is_block():
        rank = len(ptrs.type.shape)
        nbytes = contiguity * ptr.type.element_ty.primitive_bitwidth // 8
        ctx = ptrs.handle.get_context()
        ptrs.handle.set_attr(
            "tt.contiguity", ir.make_attr([1] * (rank - 1) + [contiguity],
                                          ctx))
        ptrs.handle.set_attr("tt.divisibility",
                             ir.make_attr([1] * (rank - 1) + [nbytes], ctx))
    return ptrs


def _buffer_access_ptrs(semantic, ptr, offsets, contiguity):
    """:func:`_trusted_ptrs` for a buffer_load / buffer_store that does not
    create the amdg op itself. On AMD the addptr is marked so that the access
    still becomes one when the stock ConvertToBufferOps leaves it
    (passes/amd/BufferOps.cpp)."""
    ptrs = _trusted_ptrs(semantic, ptr, offsets, contiguity)
    if (getattr(semantic.builder.options, "backend_name", None) == "hip"
            and ptrs.type.is_block()):
        ptrs.handle.set_attr("utlx.buffer_ptr",
                             semantic.builder.get_unit_attr())
    return ptrs


def _set_cache_policy(semantic, handle, cache):
    """Give the buffer op defining ``handle`` the cache modifier ``cache``."""
    cache = _uw(cache)
    if cache:
        handle.set_attr(
            "cachePolicy",
            semantic.builder.get_cache_policy(cache.removeprefix("."),
                                              "evict_normal"))


def _like_offsets(semantic, v, offsets, dtype):
    """``v`` as a ``dtype`` tensor with the shape and layout of ``offsets``:
    the buffer ops require mask and other to match the offsets exactly."""
    from .compiler.semantic import _encoding
    v = semantic.cast(semantic.to_tensor(_uw(v)), dtype)
    shape = list(offsets.type.shape)
    if not v.type.is_block():
        v = semantic.splat(v, shape)
    elif list(v.type.shape) != shape:
        v = semantic.broadcast_impl_shape(v, shape)
    if _encoding(v) != _encoding(offsets):
        v = _require(semantic, v, offsets)
    return v


def _buffer_operands(semantic, ptr, offsets, mask, other):
    """Handles for ``ptr, offsets[, mask[, other]]`` in the order the
    ``utlx_buffer_*`` ops take them."""
    mask, other = _uw(mask), _uw(other)
    handles = [ptr.handle, offsets.handle]
    if mask is not None:
        handles.append(_like_offsets(semantic, mask, offsets, tl.int1).handle)
        if other is not None:
            handles.append(
                _like_offsets(semantic, other, offsets,
                              ptr.type.scalar.element_ty).handle)
    return handles


def _keep_type(handle, like):
    """Wrap ``handle`` like ``like``, keeping a layout carrier a carrier."""
    if isinstance(like.type, _carrier_type):
        return _carrier(handle, like.type.scalar)
    return tl.tensor(handle, _promote(handle, like.type))


# --- memory ---------------------------------------------------------------


@tl.builtin
def buffer_load_to_local(dest,
                         ptr,
                         offsets,
                         mask=None,
                         other=None,
                         cache_modifier: str = "",
                         contiguity=1,
                         _semantic=None) -> tlx.async_token:
    """Async copy ``ptr[offsets]`` into ``dest``; returns an async token.

    On AMD, with laid-out offsets, this is the fork's
    amdg.buffer_load_to_local, with ``contiguity`` as its trusted vector width.
    Otherwise it is ``async_load`` on ``ptr + offsets`` with ``contiguity`` as
    axis-analysis hints.
    """
    from ._compat import checked_handle
    from .mem_ops import async_load

    mask = _uw(mask)
    other = _uw(other)
    _verify_buffer_ops(ptr, offsets, mask, other)
    _check_contiguity(contiguity)
    if _native_buffer_ops(_semantic, offsets, cache_modifier):
        b = _semantic.builder
        token = b.utlx_buffer_load_to_local(
            [dest.handle] +
            _buffer_operands(_semantic, ptr, offsets, mask, other) +
            [b.get_int32(_uw(contiguity))])
        token = checked_handle(token, "buffer_load_to_local")
        _set_cache_policy(_semantic, token, cache_modifier)
        return tlx.async_token(token)
    ptrs = _trusted_ptrs(_semantic, ptr, offsets, contiguity)
    return async_load(ptrs,
                      dest,
                      mask=mask,
                      other=other,
                      cache_modifier=cache_modifier,
                      _semantic=_semantic)


@tl.builtin
def buffer_atomic_add(ptr,
                      offsets,
                      value,
                      mask=None,
                      sem=None,
                      scope=None,
                      contiguity=1,
                      _semantic=None):
    """``atomic_add(ptr + offsets, value)``; returns the old values."""
    mask = _uw(mask)
    _verify_buffer_ops(ptr, offsets, mask)
    _check_contiguity(contiguity)
    element_ty = ptr.type.scalar.element_ty
    assert (element_ty.is_standard_floating() or
            (element_ty.is_int() and element_ty.primitive_bitwidth in (32, 64))), \
        "buffer_atomic_add supports only f16, bf16, f32, f64, i32, and i64 values"
    value = _semantic.cast(_semantic.to_tensor(_uw(value)), element_ty)
    if mask is not None:
        mask = _semantic.cast(_semantic.to_tensor(mask), tl.int1)
    ptrs = _semantic.add(ptr, offsets, False)
    return _semantic.atomic_add(ptrs, value, mask, _uw(sem), _uw(scope))


@tl.builtin
def assert_same_layout(lhs, rhs, _semantic=None) -> None:
    """Accepted and not checked.

    The fork compares the final LinearLayouts after layout propagation, a
    pass uTLX does not have. It never changes the program, only rejects it.
    """
    rhs = _uw(rhs)
    if not isinstance(rhs,
                      (tl.tensor, tlx.buffered_tensor, tlx.layout_encoding)):
        raise TypeError(
            "`rhs` must be a TLX tensor/buffer value or layout encoding")


# --- registers / MFMA -----------------------------------------------------


@tl.builtin
def extract_slice(source, shape, offsets, _semantic=None):
    """Return the static ``shape`` slice of ``source`` starting at ``offsets``.

    Each sliced axis must split evenly into a power-of-two number of
    ``shape``-sized pieces with ``offsets`` on a piece boundary -- the aligned
    slices the fork accepts. The piece is picked by reshaping the axis into
    ``[pieces, extent]`` and splitting the ``pieces`` dim bit by bit.
    """
    assert isinstance(source, tl.tensor), \
        f"source must be a tensor, got {type(source).__name__}"
    shape = [_uw(d) for d in shape]
    offsets = [_uw(o) for o in offsets]
    src_shape = [_uw(d) for d in source.shape]
    rank = len(src_shape)
    assert len(shape) == rank, f"shape must have rank {rank}, got {len(shape)}"
    assert len(offsets) == rank, \
        f"offsets must have rank {rank}, got {len(offsets)}"
    b = _semantic.builder
    if (isinstance(source.type, _carrier_type)
            and getattr(b.options, "backend_name", None) == "hip"):
        # An encoded source, e.g. a dot operand after require_layout: slice it
        # in place so the result keeps that layout.
        handle = b.utlx_amd_extract_slice([source.handle] +
                                          [b.get_int32(d) for d in shape] +
                                          [b.get_int32(o) for o in offsets])
        return _carrier(handle, source.type.scalar)
    x = source
    for axis, (extent, offset,
               src_extent) in enumerate(zip(shape, offsets, src_shape)):
        assert isinstance(extent, int) and extent > 0, \
            "shape must contain positive constexpr integers"
        assert isinstance(offset, int) and offset >= 0, \
            "offsets must contain non-negative constexpr integers"
        assert offset + extent <= src_extent, (
            f"slice exceeds source extent at axis {axis}: "
            f"{offset} + {extent} > {src_extent}")
        if extent == src_extent:
            continue
        pieces = src_extent // extent
        assert src_extent % extent == 0 and _is_pow2(pieces) \
            and offset % extent == 0, (
                f"unaligned slice at axis {axis}: extent {extent} at offset "
                f"{offset} of {src_extent}")
        x = _select_piece(_semantic, x, axis, extent, pieces, offset // extent)
    return x


def _select_piece(semantic, x, axis, extent, pieces, index):
    cur = [_uw(d) for d in x.shape]
    rest = cur[:axis] + [extent] + cur[axis + 1:]
    # [.., pieces * extent, ..] -> [.., pieces, extent, ..] -> pieces last.
    x = semantic.reshape(x, cur[:axis] + [pieces, extent] + cur[axis + 1:],
                         False)
    perm = [d for d in range(len(cur) + 1) if d != axis] + [axis]
    x = semantic.permute(x, perm)
    bits = pieces.bit_length() - 1
    x = semantic.reshape(x, rest + [2] * bits, False)
    # Row-major: the last dim is the lowest bit of the piece index.
    for bit in range(bits):
        lo, hi = semantic.split(x)
        x = hi if (index >> bit) & 1 else lo
    return x


@tl.builtin
def rematerialized_range(start, end, identity, placement=None, _semantic=None):
    """Compute the same values as ``tl.arange(start, end)``.

    On AMD, distinct identities prevent common-subexpression elimination.
    A scalar placement (e.g. a loop induction variable) keeps the range
    near its use instead of carrying computed coordinates across iterations.
    """
    start = _uw(start)
    end = _uw(end)
    identity = _uw(identity)
    assert isinstance(start, int) and not isinstance(start, bool), \
        "start must be a constexpr integer"
    assert isinstance(end, int) and not isinstance(end, bool) \
        and end > start, "end must be a constexpr integer greater than start"
    assert isinstance(identity, int) and not isinstance(identity, bool), \
        "identity must be a constexpr integer"
    if not _is_amd(_semantic):
        return _semantic.arange(start, end)
    assert all(-(1 << 31) <= v < (1 << 31) for v in (start, end, identity)), \
        "start, end and identity must fit in int32"
    placement = _uw(placement)
    placement = _semantic.to_tensor(0 if placement is None else placement)
    assert not placement.type.is_block(), "placement must be a scalar"
    placement = _semantic.cast(placement, tl.int32)
    b = _semantic.builder
    result = b.utlx_rematerialized_range([
        placement.handle,
        b.get_int32(start),
        b.get_int32(end),
        b.get_int32(identity)
    ])
    _checked(result, "rematerialized_range")
    return tl.tensor(result, tl.block_type(tl.int32, [end - start]))


@tl.builtin
def amd_register_resident(value,
                          register_class: tl.constexpr = "agpr",
                          registers_per_group: tl.constexpr = 1,
                          _semantic=None):
    """Register-class placement hint; returns ``value`` unchanged."""
    register_class = _uw(register_class)
    assert register_class in ("agpr", "vgpr"), \
        f'register_class must be "agpr" or "vgpr", got {register_class!r}'
    assert isinstance(value, tl.tensor), "value must be a tensor"
    return value


@tl.builtin
def assume_uniform(value, _semantic=None):
    """Wave-uniformity hint: the value of the first active lane.

    The fork emits ``amdg.assume_uniform`` (``v_readfirstlane``) so a scalar
    loaded from memory -- typically a page id or a buffer-op base pointer --
    lives in an SGPR. On AMD this emits ``rocdl.readfirstlane`` for a scalar
    32/64-bit integer, f32 or pointer (through its 64-bit integer). Other
    values, and other targets, are returned unchanged.
    """
    assert isinstance(value, tl.tensor), "value must be a tensor"
    ty = value.type
    assert ty.is_ptr() or ty.primitive_bitwidth >= 16, \
        f"assume_uniform expects a scalar pointer or a 16/32/64-bit value, got {ty}"
    if ty.is_block() or not _is_amd(_semantic):
        return value
    builder = _semantic.builder
    if ty.is_ptr():
        as_int = builder.create_ptr_to_int(value.handle,
                                           tlang.int64.to_ir(builder))
        uniform = builder.utlx_amd_readfirstlane([as_int])
        _checked(uniform, "assume_uniform")
        return tl.tensor(builder.create_int_to_ptr(uniform, ty.to_ir(builder)),
                         ty)
    if ty.is_int() and ty.primitive_bitwidth in (32, 64) or ty.is_fp32():
        uniform = builder.utlx_amd_readfirstlane([value.handle])
        _checked(uniform, "assume_uniform")
        return tl.tensor(uniform, ty)
    return value


@tl.builtin
def amd_register_class_anchor(value,
                              register_class: tl.constexpr = "vgpr",
                              _semantic=None):
    """Register-class anchor hint; returns ``value`` unchanged."""
    register_class = _uw(register_class)
    assert register_class in ("agpr", "vgpr"), \
        f'register_class must be "agpr" or "vgpr", got {register_class!r}'
    assert isinstance(value, tl.tensor), "value must be a tensor"
    return value


@tl.builtin
def amd_scheduled_mfma(a,
                       b,
                       acc,
                       accumulator_role: tl.constexpr,
                       resident_operand: tl.constexpr = None,
                       accumulator_register_class: tl.constexpr = None,
                       initialize: tl.constexpr = False,
                       _semantic=None):
    """``acc + a @ b``, or ``a @ b`` with ``initialize=True``.

    The role / residency / register-class arguments only steer the fork's
    MFMA scheduling and register assignment; they are validated and dropped.
    """
    accumulator_role = _uw(accumulator_role)
    resident_operand = _uw(resident_operand)
    accumulator_register_class = _uw(accumulator_register_class)
    initialize = _uw(initialize)
    assert isinstance(a, tl.tensor) and isinstance(b, tl.tensor), \
        "a and b must be distributed tensors"
    assert isinstance(acc, tl.tensor), "acc must be a distributed tensor"
    assert resident_operand is None or (
        isinstance(resident_operand, int)
        and not isinstance(resident_operand, bool)
        and resident_operand in (0, 1)), \
        "resident_operand must be None, 0, or 1"
    assert accumulator_role in ("transient", "persistent"), \
        'accumulator_role must be either "transient" or "persistent"'
    assert accumulator_register_class in (None, "agpr", "vgpr"), \
        'accumulator_register_class must be None, "agpr", or "vgpr"'
    assert isinstance(initialize, bool), "initialize must be a constexpr bool"
    if initialize:
        zeros = _semantic.full([_uw(d) for d in acc.shape], 0, acc.dtype)
        acc = _require(_semantic, zeros, acc) if isinstance(
            acc.type, _carrier_type) else zeros
    out = _semantic.dot(a, b, acc, None, None, acc.dtype)
    return _carrier(out.handle, acc.dtype)


@tl.builtin
def amd_mfma_commit(value, preserve=None, _semantic=None):
    """MFMA completion boundary; returns every value unchanged.

    A single value is returned directly; a tuple keeps its arity; a
    ``preserve`` operand is appended to the result.
    """
    single_value = isinstance(value, tl.tensor)
    values = (value, ) if single_value else tuple(value)
    assert len(values) > 0 and all(isinstance(v, tl.tensor) for v in values), \
        "value must be a tensor or nonempty tensor tuple"
    assert preserve is None or isinstance(preserve, tl.tensor), \
        "preserve must be None or a tensor"
    if preserve is None:
        return values[0] if single_value else values
    return values + (preserve, )


@tl.builtin
def amd_sched_barrier(mask: tl.constexpr = 0, _semantic=None):
    """Prevent AMD machine instructions from crossing this source boundary.

    ``rocdl.sched.barrier``: a compiler scheduling marker, not a workgroup
    barrier or a memory fence. ``mask`` lists the LLVM AMDGPU scheduling
    classes that may cross it; ``mask=0`` blocks every class in both
    directions. Emits nothing on other targets.
    """
    mask = _uw(mask)
    assert isinstance(mask, int), \
        f"mask must be a constexpr integer, got {type(mask).__name__}"
    assert 0 <= mask <= 0xFFF, \
        f"mask must use only AMD scheduling-class bits 0..11, got {mask:#x}"
    if _is_amd(_semantic):
        b = _semantic.builder
        b.utlx_amd_sched_barrier([b.get_int32(mask)])


@tl.builtin
def amd_sched_group_barrier(mask: tl.constexpr,
                            size: tl.constexpr,
                            sync_id: tl.constexpr = 0,
                            _semantic=None):
    """Constrain the relative order of AMD instruction groups.

    ``rocdl.sched.group.barrier``: markers with the same ``sync_id`` describe a
    sequence of groups of up to ``size`` instructions of the scheduling classes
    in ``mask`` (0x8 MFMA, 0x100 LDS reads, ...). Adds no synchronization. Do
    not combine with ``amd_iglp_opt`` in one scheduling region. Emits nothing
    on other targets.
    """
    mask, size, sync_id = (_uw(v) for v in (mask, size, sync_id))
    for name, value in (("mask", mask), ("size", size), ("sync_id", sync_id)):
        assert isinstance(value, int) and not isinstance(value, bool), \
            f"{name} must be a constexpr integer"
    assert 0 <= mask <= 0xFFF, \
        f"mask must use only AMD scheduling-class bits 0..11, got {mask:#x}"
    assert 0 <= size < 1 << 31 and 0 <= sync_id < 1 << 31
    if _is_amd(_semantic):
        b = _semantic.builder
        b.utlx_amd_sched_group_barrier(
            [b.get_int32(mask),
             b.get_int32(size),
             b.get_int32(sync_id)])


@tl.builtin
def amd_iglp_opt(variant: tl.constexpr, _semantic=None):
    """``llvm.amdgcn.iglp.opt`` scheduling hint (``rocdl.iglp.opt``).

    Variants 0 and 1 interleave LDS and MFMA operations for small GEMMs;
    2 and 3 interleave transcendental and MFMA operations for attention. At
    most one per scheduling region, without sched barriers in that region.
    Emits nothing on other targets.
    """
    variant = _uw(variant)
    assert isinstance(variant, int) and not isinstance(variant, bool), \
        "variant must be a constexpr integer"
    assert 0 <= variant <= 3, \
        f"variant must be one of 0, 1, 2, or 3, got {variant}"
    if _is_amd(_semantic):
        b = _semantic.builder
        b.utlx_amd_iglp_opt([b.get_int32(variant)])


# --- wave-level control ---------------------------------------------------


@tl.builtin
def num_warps(_semantic=None):
    """The number of warps executing the current kernel."""
    return tl.constexpr(_semantic.builder.options.num_warps)


@jit
def _cta_any(pred):
    return tlang.max(pred.to(tlang.int32)) != 0


@jit
def _cta_all(pred):
    return tlang.min(pred.to(tlang.int32)) != 0


def _wave_vote(pred, kind, _semantic):
    """tlx.wave_vote: ``kind`` 0 = any, 1 = all, over the executing wave."""
    pred = _semantic.to_tensor(pred)
    if pred.dtype != tl.int1:
        pred = _semantic.not_equal(pred, _semantic.to_tensor(0))
    b = _semantic.builder
    handle = b.utlx_wave_vote([pred.handle, b.get_int32(kind)])
    _checked(handle, "warp_any" if kind == 0 else "warp_all")
    return tl.tensor(handle, tl.int1)


@tl.builtin
def warp_any(pred, _semantic=None, _generator=None):
    """Whether any lane of the executing wavefront has a true predicate.

    For a tensor predicate, each lane first ORs the elements it holds. The
    result is uniform within a wavefront but may differ between wavefronts,
    so an ``if`` on it must not need cross-wave synchronization; that is what
    makes it a branch one wave takes or skips on its own (FlyDSL's lazy
    softmax rescale). On AMD this is ``tlx.wave_vote``; elsewhere it falls
    back to a CTA-wide vote, which is true whenever some wave's would be.
    """
    if _is_amd(_semantic):
        return _wave_vote(pred, 0, _semantic)
    return _generator.call_JitFunction(_cta_any, [pred], kwargs={})


@tl.builtin
def warp_all(pred, _semantic=None, _generator=None):
    """Whether every lane of the executing wavefront has a true predicate.

    The AND counterpart of ``warp_any``; elsewhere a CTA-wide vote, which is
    false whenever some wave's would be.
    """
    if _is_amd(_semantic):
        return _wave_vote(pred, 1, _semantic)
    return _generator.call_JitFunction(_cta_all, [pred], kwargs={})


@tl.builtin
def warp_predicate(predicate,
                   inits,
                   body,
                   args=(),
                   wave_uniform=False,
                   _semantic=None,
                   _generator=None):
    """``body(*inits, *args)`` where ``predicate`` holds, ``inits`` elsewhere.

    ``body`` must be straight-line and free of cross-wave synchronization, as
    on the fork. A tensor predicate may cover a leading prefix of the carried
    shape (e.g. one per row).

    On AMD the body runs under a branch on ``warp_any(predicate)``, so a
    wavefront where no lane's predicate holds skips it, as the fork's EXEC-mask
    lowering does. Within a wavefront that takes the branch, lanes whose
    predicate is false keep ``inits`` through a per-element select; with
    ``wave_uniform=True`` (the predicate is the same on every lane of a wave)
    the body's values are used as they are. Elsewhere every lane computes
    ``body`` and the carried values are selected per element.
    """
    if isinstance(inits, tl.tensor):
        inits = (inits, )
    elif not isinstance(inits, (builtins.tuple, builtins.list, tl.tuple)):
        raise TypeError(
            "warp_predicate inits must be a tensor, tuple, or list")
    if not isinstance(args, (builtins.tuple, builtins.list, tl.tuple)):
        args = (args, )
    inits = builtins.list(inits)
    args = builtins.list(args)
    if not inits:
        raise ValueError("warp_predicate requires at least one carried value")
    if not all(isinstance(v, tl.tensor) for v in inits):
        raise TypeError("warp_predicate carried values must be tensors")
    predicate = _semantic.to_tensor(predicate)
    if predicate.dtype != tl.int1:
        raise TypeError("warp_predicate predicate must have bool dtype, got "
                        f"{predicate.dtype}")
    if not isinstance(_uw(wave_uniform), builtins.bool):
        raise TypeError("warp_predicate wave_uniform must be a bool")

    wave_uniform = _uw(wave_uniform)
    amd = _is_amd(_semantic)
    builder = _semantic.builder
    if amd:
        vote = _wave_vote(predicate, 0, _semantic)
        parent = builder.get_insertion_block()
        body_block = builder.create_block()
        builder.set_insertion_point_to_start(body_block)

    body_result = _generator.call_JitFunction(body, inits + args, kwargs={})
    if isinstance(body_result, tl.tensor):
        results = [body_result]
    elif isinstance(body_result, (builtins.tuple, builtins.list, tl.tuple)):
        results = builtins.list(body_result)
    else:
        raise TypeError(
            "warp_predicate body must return a tensor, tuple, or list")
    if len(results) != len(inits):
        raise TypeError(f"warp_predicate body returned {len(results)} values "
                        f"for {len(inits)} carried values")

    merged = []
    for index, (init, result) in enumerate(zip(inits, results)):
        if not isinstance(result, tl.tensor):
            raise TypeError(f"warp_predicate result {index} is not a tensor")
        if amd and wave_uniform and \
                result.handle.get_type() == init.handle.get_type():
            merged.append(_keep_type(result.handle, init))
            continue
        cond = predicate
        if cond.type.is_block():
            while len(cond.shape) < len(init.shape):
                cond = _semantic.expand_dims(cond, len(cond.shape))
            # Full shape up front, so where() can give it init's layout.
            cond = _semantic.broadcast_impl_shape(cond,
                                                  [_uw(d) for d in init.shape])
        out = _semantic.where(cond, result, init)
        merged.append(_keep_type(out.handle, init))
    if not amd:
        return merged[0] if len(merged) == 1 else builtins.tuple(merged)

    handles = [m.handle for m in merged]
    builder.set_insertion_point_to_end(parent)
    if_op = builder.create_if_op([h.get_type() for h in handles], vote.handle,
                                 True)
    body_block.merge_block_before(if_op.get_then_block())
    builder.set_insertion_point_to_end(if_op.get_then_block())
    builder.create_yield_op(handles)
    builder.set_insertion_point_to_end(if_op.get_else_block())
    builder.create_yield_op([init.handle for init in inits])
    builder.set_insertion_point_to_end(parent)
    outs = [
        _keep_type(if_op.get_result(i), init) for i, init in enumerate(inits)
    ]
    return outs[0] if len(outs) == 1 else builtins.tuple(outs)
