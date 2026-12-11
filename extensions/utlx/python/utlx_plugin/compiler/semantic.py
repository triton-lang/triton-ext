"""A ``TritonSemantic`` subclass that propagates explicit layouts.

Triton's frontend has no notion of layout encodings: ``TritonSemantic`` types
every result from shape and dtype alone. That stays invisible until a frontend
type is turned back into IR -- at a ``@triton.jit`` argument or return, or at a
cast -- where the encoding an explicit ``require_layout`` established is dropped
and the verifier rejects the mismatch. uTLX therefore has to supply the
propagation itself.

It lives in a subclass rather than in wrappers patched onto
``TritonSemantic``'s methods: the behaviour is then readable in one place,
composes through ``super()``, and needs a single injection point.
``triton.compiler.code_generator`` imports ``TritonSemantic`` from this module
at call time, so rebinding the module attribute is enough.

Every override is a no-op on values that carry no explicit layout, so ordinary
Triton kernels are unaffected.
"""

from typing import Generic, TypeVar

import triton.language.core as tl
from triton.language import semantic as _semantic_mod

# Imported directly, not as `_semantic_mod.TritonSemantic`: mypy rejects a
# module attribute as a base class ("not valid as a type"). This also pins the
# base to the original class, which is what we want -- `_semantic_mod` is only
# used for the rebind in install_semantic().
from triton.language.semantic import TritonSemantic as _BaseSemantic

from ..layout_ops import _carrier_type, _require

try:
    from triton.experimental.gluon.language import distributed_type as _gluon_type
except ImportError:  # Triton built without gluon
    _gluon_type = ()

_TensorTy = TypeVar("_TensorTy")


def _has_layout(v):
    return isinstance(getattr(v, "type", None), _carrier_type)


def _encoding(v):
    """The ``#...`` encoding of ``v``'s IR type, or None if it carries none."""
    if not _has_layout(v):
        return None
    ir_ty = str(v.type.to_ir(None))
    return ir_ty[ir_ty.index("#"):] if "#" in ir_ty else None


def _promote(handle, type):
    """Re-type a frontend ``block_type`` from the encoding its IR value carries.

    Triton types results from shape and dtype alone, so an op whose result type
    is inferred in C++ (``tl.dot``, comparisons, reductions) leaves an encoded IR
    value behind a plain ``block_type``. That only bites when the frontend type
    is turned back into IR -- a jit argument or return, or a cast -- where the
    encoding is silently dropped.
    """
    if not isinstance(type, tl.block_type) or isinstance(type, _carrier_type):
        return type
    # Gluon's distributed_type subclasses block_type and always carries its
    # layout; re-typing it as a carrier makes gluon ops reject the value. This
    # path also sees gluon kernels whenever the tl.tensor fallback patch is in.
    if isinstance(type, _gluon_type):
        return type
    try:
        ir_ty = handle.get_type()
    except AttributeError:
        return type  # not an ir.value (constexpr placeholder, etc.)
    # Encoded tensor types print as `tensor<...xT, #enc>`.
    if "#" not in str(ir_ty):
        return type
    return _carrier_type(type.scalar, type.shape, ir_ty)


def _promote_value(v):
    """``v`` with its type promoted as by :func:`_promote`."""
    if isinstance(v, tl.tensor) and not _has_layout(v):
        ty = _promote(v.handle, v.type)
        if ty is not v.type:
            return tl.tensor(v.handle, ty)
    return v


#: Whether this Triton routes result construction through an overridable
#: factory. Without it the same promotion has to be patched onto tl.tensor:
#: the `tensor` attribute is not usable for this because `to_tensor` also tests
#: it with `isinstance`, so overriding it rejects plain tl.tensor values built
#: in language/math.py, extensions and user code.
HAS_MAKE_TENSOR = hasattr(_BaseSemantic, "make_tensor")


class UTLXSemantic(_BaseSemantic[_TensorTy], Generic[_TensorTy]):
    """TritonSemantic that keeps explicit register layouts consistent.

    Generic like its base: ``GluonSemantic`` is declared as
    ``TritonSemantic[TensorTy]``, so whatever the name is bound to must stay
    subscriptable.
    """

    if HAS_MAKE_TENSOR:

        def make_tensor(self, handle, type):
            """Every result the semantic builds passes through here."""
            return super().make_tensor(handle, _promote(handle, type))

    # -- casts --------------------------------------------------------------

    def cast(self, input, dst_ty, fp_downcast_rounding=None):
        """``.to(dtype)`` on a value that carries an explicit layout.

        The base implementation builds its result type from shape and dtype, so
        on an encoded operand it emits e.g.
        ``arith.extf : tensor<...xbf16, #dot_op> -> tensor<...xf32>``, which is
        rejected as cast-incompatible. Encodings are element-type agnostic, so
        round-trip: release, cast, re-apply the same encoding.
        """
        if not _has_layout(input):
            return super().cast(input, dst_ty, fp_downcast_rounding)
        if input.type.scalar == dst_ty.scalar:
            return input
        plain = self._drop_layout(input)
        return _require(self,
                        super().cast(plain, dst_ty, fp_downcast_rounding),
                        input)

    def bitcast(self, input, dst_ty):
        """``.to(dtype, bitcast=True)``: the same round-trip as :meth:`cast`.

        Without it ``tt.bitcast`` gets an encoded operand and a plain result
        and fails ``SameOperandsAndResultEncoding``.
        """
        input = _promote_value(input)
        if not _has_layout(input):
            return super().bitcast(input, dst_ty)
        if input.type.scalar == dst_ty.scalar:
            return input
        plain = self._drop_layout(input)
        return _require(self, super().bitcast(plain, dst_ty), input)

    # -- dot ----------------------------------------------------------------

    def _release_dot_operands(self, lhs, rhs, acc):
        """Release A/B layouts that ``tt.dot`` cannot take as they are.

        The verifier wants A and B both in dot-operand encodings or both plain.
        A value pinned to a register layout (fbtriton's gfx950 MXFP8 flash
        attention feeds its row sums a reshaped, require_layout'd P against a
        plain constant B) fails that with "mismatching encoding between A and B
        operands". Release both and let layout assignment convert them; an
        accumulator layout is released too and returned so it can be re-applied
        to the result. Operands already in dot-operand encodings are untouched.
        """
        lhs, rhs, acc = (_promote_value(lhs), _promote_value(rhs),
                         _promote_value(acc))

        def is_dot_operand(v):
            return _has_layout(v) and "dot_op" in str(v.handle.get_type())

        if not (_has_layout(lhs) or _has_layout(rhs)) or (
                is_dot_operand(lhs) and is_dot_operand(rhs)):
            return lhs, rhs, acc, None
        carrier = acc if acc is not None and _has_layout(acc) else None
        return (self._drop_layout(lhs), self._drop_layout(rhs),
                self._drop_layout(acc), carrier)

    def _repin(self, out, carrier):
        if carrier is not None and list(out.shape) == list(carrier.shape):
            return _require(self, out, carrier)
        return out

    def dot(self, lhs, rhs, acc, *args, **kwargs):
        lhs, rhs, acc, carrier = self._release_dot_operands(lhs, rhs, acc)
        return self._repin(super().dot(lhs, rhs, acc, *args, **kwargs),
                           carrier)

    # -- mixed-encoding binary ops -----------------------------------------

    def binary_op_type_checking_impl(self, lhs, rhs, *args, **kwargs):
        """Give both operands the same layout when only one has it.

        The base implementation broadcasts or splats the other side into a plain
        ``block_type``, so ``encoded != 0`` compares an encoded tensor against an
        unencoded splat.
        """
        lhs, rhs = super().binary_op_type_checking_impl(
            _promote_value(lhs), _promote_value(rhs), *args, **kwargs)
        lhs_c, rhs_c = _has_layout(lhs), _has_layout(rhs)
        if lhs_c and rhs_c:
            # Two explicit layouts that disagree: the op needs one, take lhs's.
            if (_encoding(lhs) != _encoding(rhs)
                    and list(lhs.type.shape) == list(rhs.type.shape)):
                rhs = _require(self, rhs, lhs)
            return lhs, rhs
        if lhs_c == rhs_c:
            return lhs, rhs
        enc, plain = (lhs, rhs) if lhs_c else (rhs, lhs)
        if not isinstance(getattr(plain, "type", None), tl.block_type):
            return lhs, rhs
        if list(plain.type.shape) != list(enc.type.shape):
            return lhs, rhs
        fixed = _require(self, plain, enc)
        return (lhs, fixed) if lhs_c else (fixed, rhs)

    def join(self, a, b):
        """``tt.join`` requires both operands to have the same type.

        As in :meth:`binary_op_type_checking_impl`: an operand without the
        other's explicit layout (``tl.join(x, tl.zeros_like(x))``, where the
        zeros come out plain) or with a different one is converted to the
        layout of ``a``, or of ``b`` when only ``b`` has one.
        """
        a, b = _promote_value(a), _promote_value(b)
        a_c, b_c = _has_layout(a), _has_layout(b)
        if (a_c or b_c) and list(a.type.shape) == list(
                b.type.shape) and (_encoding(a) != _encoding(b)):
            if a_c:
                b = _require(self, b, a)
            else:
                a = _require(self, a, b)
        return super().join(a, b)

    def ternary_op_type_checking_impl(self, a, b, c):
        """Give the operands of ``tl.fma`` / ``tl.clamp`` one layout.

        The base implementation broadcasts the operands pairwise without
        :meth:`binary_op_type_checking_impl`, so a scalar or plain operand stays
        unencoded next to one with an explicit layout. As there, operands of
        the same shape without the first explicit layout are converted to it.
        """
        args = super().ternary_op_type_checking_impl(_promote_value(a),
                                                     _promote_value(b),
                                                     _promote_value(c))
        args = [_promote_value(v) for v in args]
        carrier = next((v for v in args if _has_layout(v)), None)
        if carrier is None:
            return tuple(args)
        enc = _encoding(carrier)
        shape = list(carrier.type.shape)
        return tuple(
            _require(self, v, carrier) if (
                isinstance(getattr(v, "type", None), tl.block_type)
                and list(v.type.shape) == shape and _encoding(v) != enc) else v
            for v in args)

    # -- select -------------------------------------------------------------

    def where(self, condition, x, y):
        """``arith.select`` requires condition, both arms and result to agree.

        The arms' layout wins: any operand without it, or with a different one
        (e.g. a condition broadcast from a reduction while an arm comes from a
        split), is converted to it. Block operands are broadcast to the common
        shape first, so a carrier that is itself broadcast (``idx[:, None]``)
        still reaches a plain condition of the full shape.
        """
        condition, x, y = (_promote_value(condition), _promote_value(x),
                           _promote_value(y))
        if any(map(_has_layout, (condition, x, y))):
            condition, x, y = self._broadcast_blocks(condition, x, y)
        carrier = next((v for v in (x, y, condition) if _has_layout(v)), None)
        if carrier is not None:
            shape = list(carrier.type.shape)
            enc = _encoding(carrier)

            def fix(v):
                ty = getattr(v, "type", None)
                if (isinstance(ty, tl.block_type) and list(ty.shape) == shape
                        and _encoding(v) != enc):
                    return _require(self, v, carrier)
                return v

            # A scalar condition would be splatted without the layout.
            condition = self.to_tensor(condition)
            if not condition.type.is_block():
                condition = self.splat(condition, shape)
            condition, x, y = fix(condition), fix(x), fix(y)
        return super().where(condition, x, y)

    def _broadcast_blocks(self, *vals):
        """``vals`` with every block-typed one broadcast to their common shape;
        scalars are left for the base class to splat."""
        blocks = [
            i for i, v in enumerate(vals)
            if isinstance(getattr(v, "type", None), tl.block_type)
        ]
        out = list(vals)
        for _ in range(2):  # the second pass carries the final shape back
            for i, j in zip(blocks, blocks[1:]):
                out[i], out[j] = self.broadcast_impl_value(out[i], out[j])
        return out

    # -- pointer ops --------------------------------------------------------

    def _drop_layout(self, v):
        """Strip an explicit layout, returning a plainly-typed tensor."""
        if not _has_layout(v):
            return v
        return tl.tensor(self.builder.utlx_release_layout([v.handle]),
                         tl.block_type(v.type.scalar, v.type.shape))

    def load(self, ptr, mask, other, *args, **kwargs):
        """A pointer tensor carries no register layout, and tt.load requires
        ptr, mask and other to agree."""
        return super().load(self._drop_layout(ptr), self._drop_layout(mask),
                            self._drop_layout(other), *args, **kwargs)

    def store(self, ptr, val, mask, *args, **kwargs):
        """As :meth:`load`; tt.store requires value and pointer to agree."""
        return super().store(self._drop_layout(ptr), self._drop_layout(val),
                             self._drop_layout(mask), *args, **kwargs)

    def _atomic_typechecking_impl(self, ptr, val, mask, op):
        """As :meth:`store`, for every atomic on Triton 3.9 and newer:
        tl.atomic_load / atomic_store / atomic_poll check their operands here,
        not in :meth:`atom_red_typechecking_impl`. ``val`` is None for a
        load."""
        ptr, val, mask = super()._atomic_typechecking_impl(ptr, val, mask, op)
        return (self._drop_layout(ptr), self._drop_layout(val),
                self._drop_layout(mask))

    def atom_red_typechecking_impl(self, ptr, val, mask, op):
        """As :meth:`store`; the default mask is built plain, so an encoded
        pointer or value would disagree with it. (Triton 3.9 routes this
        through :meth:`_atomic_typechecking_impl` too; dropping twice is a
        no-op.)"""
        ptr, val, mask = super().atom_red_typechecking_impl(ptr, val, mask, op)
        return (self._drop_layout(ptr), self._drop_layout(val),
                self._drop_layout(mask))


def _install_tensor_patch():
    """Fallback for a Triton without the make_tensor hook.

    Patches ``tl.tensor.__init__`` to do what the override would. Idempotent.
    Delete this once the oldest supported Triton has the hook.
    """
    if getattr(tl.tensor, "_utlx_encoding_shim", False):
        return
    orig_init = tl.tensor.__init__

    def __init__(self, handle, type):
        orig_init(self, handle, _promote(handle, type))

    tl.tensor.__init__ = __init__
    tl.tensor._utlx_encoding_shim = True


def install_semantic():
    """Make uTLX's semantic the one the code generator builds. Idempotent.

    Gluon is imported first on purpose: ``GluonSemantic`` subclasses
    ``TritonSemantic`` at module scope, and importing it before the rebind
    pins it to the original base. Gluon has its own layout model and should not
    inherit these overrides, and this keeps that true regardless of the order
    the user happens to import things in.
    """
    if getattr(_semantic_mod.TritonSemantic, "_utlx_semantic", False):
        return
    try:
        import triton.experimental.gluon.language._semantic  # noqa: F401
    except ImportError:
        pass  # Triton built without gluon; nothing to pin
    UTLXSemantic._utlx_semantic = True
    _semantic_mod.TritonSemantic = UTLXSemantic
    if not HAS_MAKE_TENSOR:
        _install_tensor_patch()


__all__ = ["UTLXSemantic", "install_semantic"]
