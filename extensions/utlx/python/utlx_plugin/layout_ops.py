"""uTLX explicit register-layout ops.

Layouts are represented as *carrier values*: a value whose RankedTensorType
carries the encoding. Plugin ops can only take and return ``mlir::Value``, so an
encoding is passed around as a value and the consumer reads the encoding back
off its type. A carrier's own shape and element type are immaterial.

require_layout/release_layout lower to tlx.require_layout / tlx.release_layout,
which the plugin's ConvertTritonToTritonGPU turns into ttg.convert_layout.
"""

import functools
import hashlib
import inspect

import triton.language as tlang
import triton.language.core as tl

from ._compat import triton_at_least
from .types import _value_layout, layout_encoding


def _uw(x):
    return tl._unwrap_if_constexpr(x)


class _carrier_type(tl.block_type):
    """A block_type that lowers back to the exact encoded IR type.

    tl.block_type.to_ir() rebuilds an *unencoded* tensor type, which silently
    drops the layout whenever a carrier crosses a @triton.jit boundary (Triton
    builds the callee signature from arg.type.to_ir()). Carriers exist only to
    hold an encoding, so remember the concrete IR type instead of rebuilding it.
    """

    def __init__(self, element_ty, shape, ir_type):
        super().__init__(element_ty, shape)
        self._ir_type = ir_type

    def to_ir(self, builder):
        return self._ir_type

    def mangle(self):
        # Triton uses this name to decide whether to reuse a helper already in
        # the module. Shape and dtype alone would reuse a signature with the
        # wrong encoding (or no encoding), along with its buffer lowering.
        digest = hashlib.sha256(str(self._ir_type).encode("utf-8")).hexdigest()
        return f"{super().mangle()}_utlx_layout_{digest}"


def _carrier(handle, element_ty=None):
    """Wrap a layout-carrying handle so its encoding survives jit boundaries."""
    element_ty = element_ty or tl.float32
    try:
        return tl.tensor(
            handle,
            _carrier_type(element_ty, handle.get_shape(), handle.get_type()))
    except AttributeError:
        return tl.tensor(handle, element_ty)


def _require(semantic, src, layout, pin=False):
    """Apply a layout carrier's encoding to ``src`` (a tl.tensor); ``pin``
    marks it as a hard anchor (see :func:`require_layout`).

    The result keeps a carrier type so the encoding survives a @triton.jit
    return as well as a jit argument -- Triton builds the function result type
    from the frontend type of the returned value, which would otherwise be an
    unencoded block_type.
    """
    layout = _uw(layout)
    b = semantic.builder
    args = [src.handle, _layout_carrier(semantic, src, layout)]
    if pin:
        args.append(b.get_int32(1))
    handle = b.utlx_require_with_layout_carrier(args)
    return _carrier(handle, src.type.scalar)


def _layout_carrier(semantic, src, layout):
    """Return a carrier handle for ``layout``, as required for ``src``.

    Layouts built by the ops in this module are already carriers. Encoding
    objects such as ``tlx.layout`` (shape/stride) are attributes instead; give
    them a poison value of the encoded type, as only its type is ever read.
    """
    if not isinstance(layout, layout_encoding):
        return layout.handle
    b = semantic.builder
    shape = [int(d) for d in src.shape]
    try:
        enc = layout.to_ir(b, shape, src.dtype)
    except TypeError:
        enc = layout.to_ir(b)
    return b.create_poison(b.get_distributed_ty(src.dtype.to_ir(b), shape,
                                                enc))


class _register_layout(_value_layout, layout_encoding):
    """A register layout kept as a description until an op applies it.

    The fork's layouts are attributes. As carrier values instead, every layout
    a kernel defines lands in the IR whether used or not, and the module
    verifier rejects one whose warp count does not match the kernel's -- e.g.
    the 4-warp variant a kernel defines next to the 8-warp one a config picks.
    These lower through :func:`_layout_carrier` only when applied, and are
    constexprs, so they cross @triton.jit calls as the fork's do.
    """

    def to_ir(self, builder, *_):
        # The extra arguments are the shape and dtype _layout_carrier offers
        # layouts that depend on them; register layouts do not.
        raise NotImplementedError


class amd_mfma_layout_encoding(_register_layout):

    def __init__(self, version, instr_shape, transposed, warps_per_cta):
        self.version = version
        self.instr_shape = list(instr_shape)
        self.transposed = transposed
        self.warps_per_cta = list(warps_per_cta)

    def to_ir(self, builder, *_):
        rank = len(self.warps_per_cta)
        return builder.get_amd_mfma_layout(self.version, self.warps_per_cta,
                                           self.instr_shape, self.transposed,
                                           [], [1] * rank, 32)


class dot_operand_layout_encoding(_register_layout):

    def __init__(self, op_idx, parent, k_width):
        self.op_idx = op_idx
        self.parent = parent
        self.k_width = k_width

    def to_ir(self, builder, *_):
        return builder.get_dot_operand_layout(self.op_idx,
                                              self.parent.to_ir(builder),
                                              self.k_width)


def _layout_builtin(fn):
    """A builtin that also runs outside a jit body, as the fork's layouts do.

    Called from a jit function it gets ``_semantic`` like any builtin. Called
    without one -- from a ``@triton.constexpr_function`` or Python code that
    builds layouts ahead of the kernel -- it returns the layout object itself;
    the forms that need the kernel (e.g. the default warp grid) raise.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    setattr(wrapper, tl.TRITON_BUILTIN, True)
    wrapper.signature = inspect.signature(fn)
    return wrapper


@_layout_builtin
def amd_mfma_layout(version,
                    instr_shape,
                    transposed=False,
                    warps_per_cta=None,
                    _semantic=None):
    """Build an AMD MFMA (matrix-core) register layout.

    Args:
        version: MFMA instruction version (e.g. 4 for gfx950).
        instr_shape: [M, N, K] of the MFMA instruction, e.g. [16, 16, 32].
        transposed: whether the MFMA result is stored transposed.
        warps_per_cta: warp grid, e.g. [4, 1], or [B, M, N] for a batched
            (rank-3) layout. Defaults to [num_warps, 1] inside a jit
            function; required outside one.
    """
    version = _uw(version)
    transposed = _uw(transposed)
    instr_shape = [_uw(v) for v in _uw(instr_shape)]
    if len(instr_shape) != 3:
        raise ValueError(
            f"instr_shape must be [M, N, K]; got {len(instr_shape)} entries")

    if warps_per_cta is None:
        if _semantic is None:
            raise ValueError("amd_mfma_layout outside a jit function needs "
                             "warps_per_cta")
        warps_per_cta = [_semantic.builder.options.num_warps, 1]
    else:
        warps_per_cta = [_uw(v) for v in _uw(warps_per_cta)]
    if len(warps_per_cta) not in (2, 3):
        raise ValueError("warps_per_cta must have 2 entries (or 3 with a "
                         f"leading batch dim); got {len(warps_per_cta)}")

    layout = amd_mfma_layout_encoding(int(version), instr_shape,
                                      bool(transposed), warps_per_cta)
    return layout if _semantic is None else tl.constexpr(layout)


@_layout_builtin
def dot_operand_layout(op_idx, parent, k_width=None, _semantic=None):
    """Layout for dot operand ``op_idx`` (0=lhs, 1=rhs) of an mma ``parent``.

    ``k_width`` must be given for AMD MFMA parents; the element-type-inferred
    form only covers NVIDIA MMA.
    """
    op_idx = _uw(op_idx)
    k_width = _uw(k_width)
    parent = _uw(parent)
    if isinstance(parent, _register_layout):
        if not k_width:
            raise ValueError("dot_operand_layout of an AMD MFMA layout needs "
                             "k_width")
        layout = dot_operand_layout_encoding(int(op_idx), parent, int(k_width))
        return layout if _semantic is None else tl.constexpr(layout)
    if _semantic is None:
        raise ValueError("dot_operand_layout of a layout value (not a layout "
                         "encoding) needs a jit function")
    b = _semantic.builder
    args = [
        parent.handle,
        b.get_int32(int(op_idx)), parent.handle,
        b.get_int32(int(k_width) if k_width else 0)
    ]
    return _carrier(b.utlx_require_dot_operand_layout(args))


class slice_layout(_register_layout):
    """Layout of ``parent`` with dimension ``dim`` sliced away.

    A class, as in the fork, so kernels can subclass it and override
    ``to_ir`` (e.g. to give a shape-dependent parent its shape). Called from
    a jit function it acts as a builtin: a layout-encoding parent gives a
    constexpr slice layout, and a layout carrier (the value-typed layouts the
    ops in this module build) gives a carrier.
    """

    # Jit calls go through the builtin path, which passes _semantic.
    __triton_builtin__ = True

    def __new__(cls, parent, dim, _semantic=None):
        parent = _uw(parent)
        if _semantic is None:
            return super().__new__(cls)
        if not isinstance(parent, layout_encoding):
            b = _semantic.builder
            return _carrier(
                b.utlx_make_slice_layout(
                    [parent.handle, b.get_int32(int(_uw(dim)))]))
        self = super().__new__(cls)
        self.__init__(parent, dim)
        return tl.constexpr(self)

    def __init__(self, parent, dim, _semantic=None):
        self.parent = _uw(parent)
        self.dim = int(_uw(dim))
        if self.dim < 0:
            raise ValueError("slice_layout dim must be non-negative")

    def to_ir(self, builder, shape=None, element_type=None):
        # The parent's shape is not known from the sliced one; a parent whose
        # encoding depends on it needs a subclass that supplies it.
        try:
            parent = self.parent.to_ir(builder, None, element_type)
        except TypeError:
            parent = self.parent.to_ir(builder)
        return builder.make_slice_encoding_attr(self.dim, parent)


@tl.builtin
def require_layout(src,
                   layout,
                   pin=True,
                   late_address_compute=False,
                   _semantic=None):
    """Require that ``src`` be materialised in ``layout``.

    With ``pin`` (the default, as in fork TLX) the layout is a hard anchor:
    a reduction or scan of the value, or of values computed from it in the
    same layout, runs in this layout, so its order (and its bits) is the one
    the kernel chose. With ``pin=False`` layout passes may move it.
    ``late_address_compute`` is accepted for source compatibility and ignored.
    """
    pin = _uw(pin)
    assert isinstance(
        pin, bool), (f"pin must be a constexpr bool, got {type(pin).__name__}")
    return _require(_semantic, src, layout, pin=pin)


@tl.builtin
def release_layout(src, relaxed=False, _semantic=None):
    """Drop an explicit layout, returning ``src`` with a default encoding.

    Passes through anything that is not an IR tensor (constexprs, scalars) so it
    can be applied unconditionally in helpers that accept either.

    ``relaxed`` is accepted for fork compatibility. There it lets layout
    optimization remove the release; here every release lowers to a plain
    convert_layout that later passes may fold anyway, so it has no effect.
    """
    relaxed = tl._unwrap_if_constexpr(relaxed)
    assert isinstance(relaxed, bool), (
        f"relaxed must be a constexpr bool, got {type(relaxed).__name__}")
    if not isinstance(src, tl.tensor):
        return src
    handle = _semantic.builder.utlx_release_layout([src.handle])
    # Deliberately a plain block_type: if src came from require_layout its type
    # is a carrier that would lower straight back to the encoded type, which is
    # the opposite of releasing it.
    ty = src.type
    if isinstance(ty, _carrier_type):
        ty = tl.block_type(ty.scalar, ty.shape)
    return tl.tensor(handle, ty)


@tl.builtin
def zeros(shape, dtype, layout=None, _semantic=None):
    """``tl.zeros`` materialised directly in ``layout``."""
    shape = [_uw(s) for s in shape]
    dtype = _uw(dtype)
    z = _semantic.full(shape, 0, dtype)
    return z if layout is None else _require(_semantic, z, layout)


class swizzled_layout:
    """A CuTe ``Swizzle<B, M, S>`` shared-memory layout, as Meta's TLX defines it.

    Constructed like ``cute::Swizzle<B, M, S>`` with three positional bit-count
    args, e.g. ``tlx.swizzled_layout(3, 3, 3)``:

      - ``bits``  (B): log2 number of XOR phases      -> ``maxPhase = 2**B``
      - ``base``  (M): log2 unswizzled contiguous unit -> ``vec = 2**M``
      - ``shift`` (S): distance between the XOR'd bit fields in log2 units

    ``order`` lists axes fastest-varying first; omitted, it defaults to
    row-major once the rank is known. CuTe's ``S`` is defined on the flat
    offset while Triton's ``perPhase`` is per-row, so the concrete
    ``(vec, perPhase, maxPhase)`` is known only with the buffer shape:
    ``_to_encoding(shape)`` resolves it, with
    ``perPhase = 2**(shift + base) // shape[order[0]]``.

    Callable from a @triton.jit kernel (a Triton builtin) and bindable to a
    ``tl.constexpr`` name. Like other non-pinned ``layout=`` values, uTLX's
    ``local_alloc`` leaves the shared encoding to the layout pass.
    """

    __triton_builtin__ = True

    def __init__(self, bits, base=0, shift=0, order=None, _semantic=None):
        self.bits = int(_uw(bits))  # B
        self.base = int(_uw(base))  # M
        self.shift = int(_uw(shift))  # S
        order = _uw(order)
        self.order = ([int(_uw(dim))
                       for dim in order] if order is not None else None)

    @classmethod
    def make_default(cls, rank):
        """No swizzle (``Swizzle<0,0,0>``), row-major order."""
        return cls(bits=0, base=0, shift=0, order=list(reversed(range(rank))))

    @property
    def maxPhase(self):
        return 1 << self.bits

    @property
    def vectorSize(self):
        return 1 << self.base

    def __repr__(self):
        return (
            f"swizzled_layout(Swizzle<{self.bits},{self.base},{self.shift}>"
            f", order={self.order})")

    def __eq__(self, other):
        return (isinstance(other, swizzled_layout) and self.bits == other.bits
                and self.base == other.base and self.shift == other.shift
                and self.order == other.order)

    def __hash__(self):
        return hash((self.bits, self.base, self.shift,
                     tuple(self.order) if self.order else None))

    def _to_encoding(self, shape=None):
        """The :class:`swizzled_shared_layout_encoding` for a ``shape`` buffer.

        ``shape`` is required for a real swizzle (``maxPhase > 1``); the
        trivial ``Swizzle<0,0,0>`` is shape-independent.
        """
        from .types import swizzled_shared_layout_encoding
        if self.order is not None:
            rank = len(self.order)
        elif shape is not None:
            rank = len(shape)
        else:
            raise ValueError(
                "swizzled_layout: cannot resolve without an order or a shape")
        order = (list(self.order) if self.order is not None else list(
            reversed(range(rank))))
        if self.maxPhase == 1:
            per_phase = 1
        else:
            if shape is None:
                raise ValueError(
                    "swizzled_layout: a non-trivial Swizzle requires the "
                    "buffer shape")
            num_contig = int(shape[order[0]])
            span = 1 << (self.shift + self.base)
            if span % num_contig:
                raise ValueError(
                    f"swizzled_layout: Swizzle<{self.bits},{self.base},"
                    f"{self.shift}> gives perPhase < 1 for contiguous extent "
                    f"{num_contig} (need shift + base >= log2({num_contig}))")
            per_phase = span // num_contig
        return swizzled_shared_layout_encoding(self.vectorSize, per_phase,
                                               self.maxPhase, order, 1,
                                               [1] * rank, [1] * rank,
                                               list(reversed(range(rank))))


# --- AMD buffer ops --------------------------------------------------------
#
# On AMD, with laid-out offsets, the amdg buffer ops themselves (amd_ops).
# Otherwise a tl.load/tl.store of base+offsets, so they work unchanged on
# non-AMD targets; on AMD the utlx_lower_buffer_accesses pass makes those
# buffer ops after the stock add_convert_to_buffer_ops, which does not convert
# all of them.

_TRITON_3_9 = triton_at_least(3, 9)


def _semantic_load(load, ptr, mask, other, cache):
    """Call a ``TritonSemantic.load`` under either Triton's signature.

    Triton 3.9 folds the cache modifier and eviction policy into one
    cache-policy argument and drops boundary_check/padding_option, which only
    block pointers used.
    """
    if _TRITON_3_9:
        return load(ptr, mask, other,
                    tl._normalize_cache_policy(None, cache, None), False)
    return load(ptr, mask, other, (), "", cache, "", False)


@tl.builtin
def _load_keeping_layout(ptr, mask, other, cache, _semantic=None):
    """tt.load whose result keeps ``ptr``'s register layout.

    The semantic's load shim strips pointer layouts. buffer_load offsets are
    laid out on purpose, though -- often in a dot operand layout so the values
    reach MFMA registers without a conversion through LDS -- and Meta's fork
    loads straight into that layout. Do the same, giving ``mask`` and
    ``other`` the pointer's layout since tt.load requires all three to agree.
    """
    from .compiler.semantic import UTLXSemantic, _has_layout, _promote_value
    cache = _uw(cache) or ""
    ptr = _promote_value(ptr)
    if not _has_layout(ptr):
        # As tl.load: mask and other may be constexprs or Python scalars.
        mask, other = _uw(mask), _uw(other)
        mask = None if mask is None else _semantic.to_tensor(mask)
        other = None if other is None else _semantic.to_tensor(other)
        return _semantic_load(_semantic.load, ptr, mask, other, cache)

    def like_ptr(v):
        v = _uw(v)
        if v is None:
            return None
        v = _semantic.to_tensor(v)
        if not v.type.is_block():
            v = _semantic.splat(v, list(ptr.type.shape))
        return v if _has_layout(v) else _require(_semantic, v, ptr)

    out = _semantic_load(
        super(UTLXSemantic, _semantic).load, ptr, like_ptr(mask),
        like_ptr(other), cache)
    # Coalesce would re-lay the tensor-of-pointer load out; the
    # utlx_keep_load_layout pass restores this layout afterwards.
    out.handle.set_attr("utlx.keep_layout", _semantic.builder.get_unit_attr())
    return out


@tl.builtin
def buffer_load(base,
                offsets,
                mask=None,
                other=None,
                cache=None,
                contiguity=1,
                _semantic=None):
    """Load ``base[offsets]`` as a buffer load.

    The result has the layout of ``offsets``, if they carry one. On AMD, for
    laid-out offsets, this is the fork's amdg.buffer_load, with
    ``contiguity`` as its trusted vector width. For offsets without an
    explicit layout on AMD, the compiler must establish the full group along
    the last dimension; it cannot silently use a narrower register group.
    Other backends use ``base + offsets`` with axis-analysis hints.
    """
    from ._compat import checked_handle
    from .amd_ops import (_buffer_access_ptrs, _buffer_operands,
                          _check_contiguity, _native_buffer_ops,
                          _set_cache_policy, _verify_buffer_ops)
    _verify_buffer_ops(base, offsets, _uw(mask), _uw(other))
    _check_contiguity(contiguity)
    b = _semantic.builder
    if not _native_buffer_ops(_semantic, offsets, cache):
        width = _uw(contiguity)
        required = (getattr(b.options, "backend_name", None) == "hip"
                    and width > 1
                    and not isinstance(offsets.type, _carrier_type))
        # The group promises adjacent addresses, not base-pointer alignment.
        if required:
            assert width <= _uw(offsets.type.shape[-1]), (
                f"buffer_load contiguity {width} exceeds the last dimension")
        ptrs = _buffer_access_ptrs(_semantic, base, offsets,
                                   1 if required else contiguity)
        out = _load_keeping_layout(ptrs,
                                   mask,
                                   other,
                                   cache,
                                   _semantic=_semantic)
        if required:
            out.handle.set_attr("utlx.buffer_load_contiguity",
                                b.get_int32_attr(width))
        return out
    handle = checked_handle(
        b.utlx_buffer_load(
            _buffer_operands(_semantic, base, offsets, mask, other) +
            [b.get_int32(_uw(contiguity))]), "buffer_load")
    _set_cache_policy(_semantic, handle, cache)
    element_ty = base.type.scalar.element_ty
    if isinstance(offsets.type, _carrier_type):
        return _carrier(handle, element_ty)
    return tl.tensor(handle, tl.block_type(element_ty, offsets.type.shape))


@tl.builtin
def buffer_store(value,
                 base,
                 offsets,
                 mask=None,
                 cache=None,
                 contiguity=1,
                 _semantic=None):
    """Store ``value`` to ``base[offsets]`` as a buffer store.

    As :func:`buffer_load`: amdg.buffer_store for laid-out offsets on AMD,
    otherwise a store to ``base + offsets``. With a cache modifier and a
    trusted ``contiguity`` greater than one, Triton 3.9+ preserves the
    explicit layout and splits groups wider than 128 bits into transactions.
    An uncached AMD store with implicit offsets and ``contiguity > 1``
    instead uses the stored value's directly pinned ``tlx.require_layout``
    layout. It must have room for the full group, even if the hardware
    splits the group into 128-bit transactions. The caller promises adjacent
    addresses and a uniform mask within each group. Boolean stores still use
    the pointer fallback.
    """
    from .amd_ops import (_buffer_access_ptrs, _buffer_operands,
                          _check_contiguity, _like_offsets, _native_buffer_ops,
                          _verify_buffer_ops)
    _verify_buffer_ops(base, offsets, _uw(mask))
    _check_contiguity(contiguity)
    cache = _uw(cache)
    contiguity = _uw(contiguity)
    b = _semantic.builder
    element_ty = base.type.scalar.element_ty
    if (getattr(b.options, "backend_name", None) == "hip" and contiguity > 1
            and not cache and element_ty != tl.int1
            and not isinstance(offsets.type, _carrier_type)):
        if base.type.is_const() or base.type.scalar.is_const():
            raise ValueError("Cannot store to a constant pointer")
        if contiguity >= 2**31 or not isinstance(value, tl.tensor):
            raise ValueError(
                "invalid value or contiguity for AMD buffer_store")
        handle = b.utlx_pinned_store_offsets(
            [offsets.handle, value.handle,
             b.get_int32(contiguity)])
        if handle.id() == 0:
            raise ValueError(
                f"buffer_store contiguity {contiguity} requires a directly pinned "
                "stored value with matching shape and enough elements "
                "per thread along the layout's fastest dimension")
        offsets = _carrier(handle, offsets.type.scalar)
    # Preserve tl.store's bool-pointer handling. Width-one cached accesses
    # have no layout promise, so keep the existing fallback for those too.
    if (not _native_buffer_ops(_semantic, offsets, cache)
            or (cache and (contiguity == 1 or element_ty == tl.int1))):
        return tlang.store(_buffer_access_ptrs(_semantic, base, offsets,
                                               contiguity),
                           value,
                           mask=mask,
                           cache_modifier=cache,
                           _semantic=_semantic)
    if cache and (base.type.is_const() or base.type.scalar.is_const()):
        raise ValueError("Cannot store to a constant pointer")
    value = _like_offsets(_semantic, value, offsets, element_ty)
    args = [value.handle] + _buffer_operands(_semantic, base, offsets, mask,
                                             None) + [b.get_int32(contiguity)]
    if cache:
        modifier = _semantic._str_to_store_cache_modifier(cache)
        args.insert(0, b.get_int32(modifier.value))
    b.utlx_buffer_store(args)
