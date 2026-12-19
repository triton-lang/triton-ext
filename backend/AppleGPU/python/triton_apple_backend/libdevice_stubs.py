"""Metal-compatible stubs for CUDA libdevice functions.

Metal has no libdevice. These are Triton JIT composites over tl.* and
tl.math.* primitives.
"""
import triton
import triton.language as tl

# ── Direct mappings (tl.* → libdevice) ──────────────────────────────────

DIRECT = {
    'exp': tl.exp,
    'exp2': tl.exp2,
    'log': tl.log,
    'log2': tl.log2,
    'sin': tl.sin,
    'cos': tl.cos,
    'sqrt': tl.sqrt,
    'abs': tl.abs,
    'fabs': tl.abs,
}

for _name in ['floor', 'ceil', 'rsqrt', 'erf', 'exp2', 'log2', 'div_rn']:
    _fn = getattr(tl.math, _name, None)
    if _fn is not None:
        DIRECT[_name] = _fn

# ── Composite stubs ─────────────────────────────────────────────────────


@triton.jit
def _log1p(x):
    # log(1+x) loses the whole mantissa once x is small enough that 1+x rounds:
    # rescaling by u = (1+x)-x recovers the discarded low bits.
    u = 1.0 + x
    d = u - 1.0
    val = tl.where(u == 1.0, x, tl.log(u) * (x / tl.where(d == 0.0, 1.0, d)))
    # Once u saturates the rescaling reads inf/inf; the limit is the log itself.
    return tl.where(u == float("inf"), float("inf"), val)


@triton.jit
def _exp10(x):
    return tl.inline_asm_elementwise("agpu.math.exp10",
                                     "=r,r", [tl.cast(x, tl.float32)],
                                     dtype=tl.float32,
                                     is_pure=True,
                                     pack=1).to(x.dtype)


@triton.jit
def _log10(x):
    return tl.inline_asm_elementwise("agpu.math.log10",
                                     "=r,r", [tl.cast(x, tl.float32)],
                                     dtype=tl.float32,
                                     is_pure=True,
                                     pack=1).to(x.dtype)


@triton.jit
def _cbrt(x):
    return tl.inline_asm_elementwise("agpu.math.cbrt",
                                     "=r,r", [tl.cast(x, tl.float32)],
                                     dtype=tl.float32,
                                     is_pure=True,
                                     pack=1).to(x.dtype)


@triton.jit
def _fma(a, b, c):
    return tl.inline_asm_elementwise("agpu.fma.ftz",
                                     "=r,r,r,r", [a, b, c],
                                     dtype=tl.float32,
                                     is_pure=True,
                                     pack=1)


@triton.jit
def _round_to_int(y):
    # Round-half-away-from-zero to the nearest integral float value.
    return tl.where(y >= 0.0, tl.floor(y + 0.5), tl.ceil(y - 0.5))


@triton.jit
def _pow_mag(ax, y):
    # |ax|**y via compensated product (Metal has no f64). ax**y =
    # 2**(y*log2(ax)); t = y*log2(ax) kept as a (hi, lo) double-single pair,
    # then 2**t = 2**ki1 * 2**ki2 * 2**frac so ki == 128 does not overflow
    # before multiplying by 2**frac (e.g. 2**127.9 is finite!).
    lg = tl.log2(ax)
    hi = y * lg
    e = _fma(y, lg, -hi)
    t = hi + e
    ki = _round_to_int(t)
    tf = (hi - ki) + e
    ki1 = tl.minimum(tl.maximum(ki, -126.0), 127.0)
    ki2 = ki - ki1
    return tl.math.exp2(tf) * tl.math.exp2(ki1) * tl.math.exp2(ki2)


@triton.jit
def _pow(x, y):
    # IEEE-754 pow(x, y):
    # - pow(x, ±0) == 1 even when x is NaN / inf / 0
    # - pow(+1, y) == 1 even when y is NaN / inf
    # - pow(-1, ±inf) == 1
    # - otherwise any NaN returns NaN
    xf = tl.cast(x, tl.float32)
    yf = tl.cast(y, tl.float32)
    ax = tl.abs(xf)
    mag = _pow_mag(ax, yf)
    zero_mag = tl.where(yf == 0.0, 1.0, tl.where(yf < 0.0, float("inf"), 0.0))
    mag = tl.where(ax == 0.0, zero_mag, mag)
    inf_mag = tl.where(yf < 0.0, 0.0, float("inf"))
    mag = tl.where(_isinf(xf), inf_mag, mag)
    y_rounded = _round_to_int(yf)
    is_int = (y_rounded == yf) & _finitef(yf)
    odd = is_int & ((y_rounded * 0.5 - tl.floor(y_rounded * 0.5)) != 0.0)
    neg_sign = tl.where(odd, -1.0, 1.0)
    nan = float("nan")
    neg_result = tl.where(_isinf(yf), tl.where(ax == 1.0, 1.0, mag),
                          tl.where(is_int, neg_sign * mag, nan))
    res = tl.where(xf < 0.0, neg_result, mag)
    res = tl.where(_isnan(xf) | _isnan(yf), nan, res)
    res = tl.where((yf == 0.0) | (xf == 1.0), 1.0, res)
    return res


@triton.jit
def _tan(x):
    return tl.inline_asm_elementwise("agpu.math.tan",
                                     "=r,r", [tl.cast(x, tl.float32)],
                                     dtype=tl.float32,
                                     is_pure=True,
                                     pack=1).to(x.dtype)


@triton.jit
def _tanh(x):
    return tl.inline_asm_elementwise("agpu.math.tanh",
                                     "=r,r", [tl.cast(x, tl.float32)],
                                     dtype=tl.float32,
                                     is_pure=True,
                                     pack=1).to(x.dtype)


@triton.jit
def _sinh(x):
    return tl.inline_asm_elementwise("agpu.math.sinh",
                                     "=r,r", [tl.cast(x, tl.float32)],
                                     dtype=tl.float32,
                                     is_pure=True,
                                     pack=1).to(x.dtype)


@triton.jit
def _cosh(x):
    return tl.inline_asm_elementwise("agpu.math.cosh",
                                     "=r,r", [tl.cast(x, tl.float32)],
                                     dtype=tl.float32,
                                     is_pure=True,
                                     pack=1).to(x.dtype)


@triton.jit
def _asinh(x):
    return tl.inline_asm_elementwise("agpu.math.asinh",
                                     "=r,r", [tl.cast(x, tl.float32)],
                                     dtype=tl.float32,
                                     is_pure=True,
                                     pack=1).to(x.dtype)


@triton.jit
def _acosh(x):
    return tl.inline_asm_elementwise("agpu.math.acosh",
                                     "=r,r", [tl.cast(x, tl.float32)],
                                     dtype=tl.float32,
                                     is_pure=True,
                                     pack=1).to(x.dtype)


@triton.jit
def _atanh(x):
    return tl.inline_asm_elementwise("agpu.math.atanh",
                                     "=r,r", [tl.cast(x, tl.float32)],
                                     dtype=tl.float32,
                                     is_pure=True,
                                     pack=1).to(x.dtype)


@triton.jit
def _atan(x):
    return tl.inline_asm_elementwise("agpu.math.atan",
                                     "=r,r", [tl.cast(x, tl.float32)],
                                     dtype=tl.float32,
                                     is_pure=True,
                                     pack=1).to(x.dtype)


@triton.jit
def _atan2(y, x):
    return tl.inline_asm_elementwise(
        "agpu.math.atan2",
        "=r,r,r", [tl.cast(y, tl.float32),
                   tl.cast(x, tl.float32)],
        dtype=tl.float32,
        is_pure=True,
        pack=1)


@triton.jit
def _asin(x):
    return tl.inline_asm_elementwise("agpu.math.asin",
                                     "=r,r", [tl.cast(x, tl.float32)],
                                     dtype=tl.float32,
                                     is_pure=True,
                                     pack=1).to(x.dtype)


@triton.jit
def _acos(x):
    return tl.inline_asm_elementwise("agpu.math.acos",
                                     "=r,r", [tl.cast(x, tl.float32)],
                                     dtype=tl.float32,
                                     is_pure=True,
                                     pack=1).to(x.dtype)


@triton.jit
def _fmod(x, y):
    return tl.inline_asm_elementwise(
        "agpu.math.fmod",
        "=r,r,r", [tl.cast(x, tl.float32),
                   tl.cast(y, tl.float32)],
        dtype=tl.float32,
        is_pure=True,
        pack=1)


@triton.jit
def _rint(x):
    return tl.inline_asm_elementwise("agpu.math.rint",
                                     "=r,r", [tl.cast(x, tl.float32)],
                                     dtype=tl.float32,
                                     is_pure=True,
                                     pack=1).to(x.dtype)


@triton.jit
def _llrint(x):
    return _rint(x).to(tl.int64)


@triton.jit
def _erfc(x):
    # 1 - erf(x) cancels once erf(x) -> 1, so it is used only for
    # |x| <= 0.927734375. The tail is a degree-9 Remez fit.
    ax = tl.abs(x)
    t = tl.minimum(ax, 10.5)
    q = (t - 4.0) / (t + 4.0)
    p = 5.271875e-03
    p = p * q + -1.6534764e-02
    p = p * q + 3.702093e-02
    p = p * q + -6.6275224e-02
    p = p * q + 9.375815e-02
    p = p * q + -1.01042934e-01
    p = p * q + 6.809548e-02
    p = p * q + 1.5379757e-02
    p = p * q + -1.396211e-01
    p = p * q + 2.3299512e-01
    s = t * t
    r = _fma(t, t, -s)
    e = tl.exp(-s)
    e = _fma(-e, r, e)
    tail = (1.0 + p) / (2.0 * t + 1.0) * e
    near = 1.0 - tl.math.erf(x)
    big = tl.where(x >= 0.0, tail, 2.0 - tail)
    # min(nan, 10.5) is 10.5 on Metal, so NaN must be special-cased here.
    return tl.where(x != x, x, tl.where(ax <= 0.927734375, near, big))


@triton.jit
def _expm1(x):
    u = tl.exp(x)
    d = u - 1.0
    lg = tl.log(tl.where(u == 0.0, 1.0, u))
    val = tl.where(u == 1.0, x, d * (x / tl.where(lg == 0.0, 1.0, lg)))
    # u saturates at both ends: `d * x` is +inf where the limit is -1, and
    # `inf * (inf / inf)` is nan where it is +inf.
    val = tl.where(u == 0.0, -1.0, val)
    return tl.where(u == float("inf"), float("inf"), val)


@triton.jit
def _erfcx(x):
    # exp(x^2)*erfc(x); positive tail folds the exponential into erfc's own
    # scaled form since exp(x*x) overflows before erfcx does.
    ax = tl.abs(x)
    t = 1.0 / (1.0 + 0.5 * ax)
    poly = (-1.26551223 + t * (1.00002368 + t *
                               (0.37409196 + t *
                                (0.09678418 + t *
                                 (-0.18628806 + t *
                                  (0.27886807 + t *
                                   (-1.13520398 + t *
                                    (1.48851587 + t *
                                     (-0.82215223 + t * 0.17087277)))))))))
    scaled = t * tl.exp(poly)
    return tl.where(x >= 0.5, scaled, tl.exp(x * x) * _erfc(x))


@triton.jit
def _lgamma_pos(x):
    # Lanczos approximation (g=5) for x > 0; log|Gamma(x)|.
    c0 = 1.000000000190015
    c1 = 76.18009172947146
    c2 = -86.50532032941677
    c3 = 24.01409824083091
    c4 = -1.231739572450155
    c5 = 0.1208650973866179e-2
    c6 = -0.5395239384953e-5
    xm1 = x - 1.0
    ser = (c0 + c1 / (xm1 + 1.0) + c2 / (xm1 + 2.0) + c3 / (xm1 + 3.0) + c4 /
           (xm1 + 4.0) + c5 / (xm1 + 5.0) + c6 / (xm1 + 6.0))
    tmp = xm1 + 5.5
    return (xm1 + 0.5) * tl.log(tmp) - tmp + tl.log(2.5066282746310005 * ser)


@triton.jit
def _lgamma(x):
    pi = 3.141592653589793
    pos = _lgamma_pos(x)
    refl = tl.log(pi / tl.abs(tl.sin(pi * x))) - _lgamma_pos(1.0 - x)
    # Gamma has a pole at every non-positive integer. sin(pi*x) only rounds to
    # zero there, so the reflection returns a finite value where inf is due.
    pole = (x <= 0.0) & (x == tl.floor(x))
    return tl.where(pole, float("inf"), tl.where(x > 0.0, pos, refl))


@triton.jit
def _erfinv(x):
    # Rational approximation (Giles 2010).
    w = -tl.log((1.0 - x) * (1.0 + x))
    w1 = w - 2.5
    p1 = 2.81022636e-08
    p1 = 3.43273939e-07 + p1 * w1
    p1 = -3.5233877e-06 + p1 * w1
    p1 = -4.39150654e-06 + p1 * w1
    p1 = 0.00021858087 + p1 * w1
    p1 = -0.00125372503 + p1 * w1
    p1 = -0.00417768164 + p1 * w1
    p1 = 0.246640727 + p1 * w1
    p1 = 1.50140941 + p1 * w1
    ws = tl.sqrt(w) - 3.0
    p2 = -0.000200214257
    p2 = 0.000100950558 + p2 * ws
    p2 = 0.00134934322 + p2 * ws
    p2 = -0.00367342844 + p2 * ws
    p2 = 0.00573950773 + p2 * ws
    p2 = -0.0076224613 + p2 * ws
    p2 = 0.00943887047 + p2 * ws
    p2 = 1.00167406 + p2 * ws
    p2 = 2.83297682 + p2 * ws
    p = tl.where(w < 5.0, p1, p2)
    # At |x| == 1 the log is +inf and p2 diverges negative, so `p * x` lands on
    # the wrong signed infinity.
    edge = tl.where(x > 0.0, float("inf"), float("-inf"))
    return tl.where(tl.abs(x) == 1.0, edge, p * x)


@triton.jit
def _trunc(x):
    return tl.inline_asm_elementwise("agpu.math.trunc",
                                     "=r,r", [tl.cast(x, tl.float32)],
                                     dtype=tl.float32,
                                     is_pure=True,
                                     pack=1).to(x.dtype)


@triton.jit
def _signbit(x):
    return tl.inline_asm_elementwise("agpu.math.signbit",
                                     "=r,r", [tl.cast(x, tl.float32)],
                                     dtype=tl.int32,
                                     is_pure=True,
                                     pack=1)


@triton.jit
def _isinf(x):
    # Bit-level test: fast-math folds away x==inf / x!=x.
    bits = tl.cast(x, tl.float32).to(tl.uint32, bitcast=True) & 0x7FFFFFFF
    return bits == 0x7F800000


@triton.jit
def _isnan(x):
    bits = tl.cast(x, tl.float32).to(tl.uint32, bitcast=True) & 0x7FFFFFFF
    return bits > 0x7F800000


@triton.jit
def _finitef(x):
    bits = tl.cast(x, tl.float32).to(tl.uint32, bitcast=True) & 0x7F800000
    return bits != 0x7F800000


@triton.jit
def _div_rz(x, y):
    # IEEE-754 float division rounded toward zero (NOT integer truncation!).
    xf = tl.cast(x, tl.float32)
    yf = tl.cast(y, tl.float32)
    q = tl.math.div_rn(xf, yf)
    q_bits = q.to(tl.uint32, bitcast=True)
    q_abs = q_bits & 0x7FFFFFFF
    finite_nz = (q_abs > 0) & (q_abs < 0x7F800000)
    r = tl.fma(-q, yf, xf)
    overshot = finite_nz & (((xf > 0.0) & (r < 0.0)) | ((xf < 0.0) &
                                                        (r > 0.0)))
    q_down = (q_bits - 1).to(tl.float32, bitcast=True)
    q_out = tl.where(overshot, q_down, q)
    both_finite = _finitef(xf) & _finitef(yf) & (yf != 0.0)
    overflowed = both_finite & (q_abs == 0x7F800000)
    flt_max = ((q_bits & 0x80000000) | 0x7F7FFFFF).to(tl.float32, bitcast=True)
    return tl.where(overflowed, flt_max, q_out)


@triton.jit
def _fast_dividef(x, y):
    return x / y


@triton.jit
def _mul_rn(x, y):
    # +0.0 prevents contraction into an FMA with any later add.
    return tl.fma(x, y, 0.0)


@triton.jit
def _fast_gelu(x):
    return 0.5 * x * (1.0 + _tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


@triton.jit
def _cyl_bessel_i0(x):
    # Modified Bessel I0, A&S 9.8.1/9.8.2. Split at 3.75: polynomial for
    # small, asymptotic exp(ax)/sqrt(ax)*poly for large.
    ax = tl.abs(x)
    small = ax < 3.75
    ts = (ax / 3.75) * (ax / 3.75)
    ps = 0.0045813
    ps = 0.0360768 + ps * ts
    ps = 0.2659732 + ps * ts
    ps = 1.2067492 + ps * ts
    ps = 3.0899424 + ps * ts
    ps = 3.5156229 + ps * ts
    ps = 1.0 + ps * ts
    # Guard the division so the unused branch never sees ax==0.
    axl = tl.where(small, 3.75, ax)
    tl_ = 3.75 / axl
    pl = 0.00392377
    pl = -0.01647633 + pl * tl_
    pl = 0.02635537 + pl * tl_
    pl = -0.02057706 + pl * tl_
    pl = 0.00916281 + pl * tl_
    pl = -0.00157565 + pl * tl_
    pl = 0.00225319 + pl * tl_
    pl = 0.01328592 + pl * tl_
    pl = 0.39894228 + pl * tl_
    large = (tl.exp(axl) / tl.sqrt(axl)) * pl
    return tl.where(small, ps, large)


@triton.jit
def _cyl_bessel_i1(x):
    # Modified Bessel I1, A&S 9.8.3/9.8.4. Odd: compute for |x|, restore sign.
    ax = tl.abs(x)
    small = ax < 3.75
    ts = (ax / 3.75) * (ax / 3.75)
    ps = 0.00032411
    ps = 0.00301532 + ps * ts
    ps = 0.02658733 + ps * ts
    ps = 0.15084934 + ps * ts
    ps = 0.51498869 + ps * ts
    ps = 0.87890594 + ps * ts
    ps = 0.5 + ps * ts
    small_val = ax * ps
    axl = tl.where(small, 3.75, ax)
    tl_ = 3.75 / axl
    pl = -0.00420059
    pl = 0.01787654 + pl * tl_
    pl = -0.02895312 + pl * tl_
    pl = 0.02282967 + pl * tl_
    pl = -0.01031555 + pl * tl_
    pl = 0.00163801 + pl * tl_
    pl = -0.00362018 + pl * tl_
    pl = -0.03988024 + pl * tl_
    pl = 0.39894228 + pl * tl_
    large_val = (tl.exp(axl) / tl.sqrt(axl)) * pl
    mag = tl.where(small, small_val, large_val)
    return tl.where(x < 0.0, -mag, mag)


@triton.jit
def _hypot(x, y):
    # Scaled hypot avoids intermediate overflow/underflow and honours
    # IEEE hypot(±inf, NaN) == +inf.
    xf = tl.cast(x, tl.float32)
    yf = tl.cast(y, tl.float32)
    ax = tl.abs(xf)
    ay = tl.abs(yf)
    m = tl.maximum(ax, ay)
    safe_m = tl.where(m == 0.0, 1.0, m)
    rx = ax / safe_m
    ry = ay / safe_m
    res = tl.where(m == 0.0, 0.0, m * tl.sqrt(rx * rx + ry * ry))
    return tl.where(_isinf(xf) | _isinf(yf), float("inf"), res)


@triton.jit
def _copysign(x, y):
    return tl.inline_asm_elementwise(
        "agpu.math.copysign",
        "=r,r,r", [tl.cast(x, tl.float32),
                   tl.cast(y, tl.float32)],
        dtype=tl.float32,
        is_pure=True,
        pack=1)


@triton.jit
def _j0(x):
    # Bessel J0, A&S 9.4.1/9.4.3. Small |x|<8: rational polynomial.
    # Large: amplitude/phase asymptotic.
    ax = tl.abs(x)
    small = ax < 8.0
    y = x * x
    p1 = 57568490574.0 + y * (-13362590354.0 + y * (651619640.7 + y *
                                                    (-11214424.18 + y *
                                                     (77392.33017 + y *
                                                      (-184.9052456)))))
    q1 = 57568490411.0 + y * (1029532985.0 + y * (9494680.718 + y *
                                                  (59272.64853 + y *
                                                   (267.8532712 + y))))
    small_val = p1 / q1
    axl = tl.where(small, 8.0, ax)
    z = 8.0 / axl
    y2 = z * z
    xx = axl - 0.785398164
    pa = 1.0 + y2 * (-0.1098628627e-2 + y2 *
                     (0.2734510407e-4 + y2 *
                      (-0.2073370639e-5 + y2 * 0.2093887211e-6)))
    pb = -0.1562499995e-1 + y2 * (0.1430488765e-3 + y2 *
                                  (-0.6911147651e-5 + y2 *
                                   (0.7621095161e-6 + y2 * (-0.934935152e-7))))
    large_val = tl.sqrt(
        0.636619772 / axl) * (tl.cos(xx) * pa - z * tl.sin(xx) * pb)
    return tl.where(small, small_val, large_val)


@triton.jit
def _j1(x):
    # Bessel J1, A&S 9.4.4/9.4.6. Odd function.
    ax = tl.abs(x)
    small = ax < 8.0
    y = x * x
    p1 = x * (72362614232.0 + y * (-7895059235.0 + y * (242396853.1 + y *
                                                        (-2972611.439 + y *
                                                         (15704.48260 + y *
                                                          (-30.16036606))))))
    q1 = 144725228442.0 + y * (2300535178.0 + y * (18583304.74 + y *
                                                   (99447.43394 + y *
                                                    (376.9991397 + y))))
    small_val = p1 / q1
    axl = tl.where(small, 8.0, ax)
    z = 8.0 / axl
    y2 = z * z
    xx = axl - 2.356194491
    pa = 1.0 + y2 * (0.183105e-2 + y2 * (-0.3516396496e-4 + y2 *
                                         (0.2457520174e-5 + y2 *
                                          (-0.240337019e-6))))
    pb = 0.04687499995 + y2 * (-0.2002690873e-3 + y2 *
                               (0.8449199096e-5 + y2 *
                                (-0.88228987e-6 + y2 * 0.105787412e-6)))
    mag = tl.sqrt(0.636619772 / axl) * (tl.cos(xx) * pa - z * tl.sin(xx) * pb)
    large_val = tl.where(x < 0.0, -mag, mag)
    return tl.where(small, small_val, large_val)


@triton.jit
def _y0(x):
    # Bessel Y0 (second kind), A&S 9.4.2/9.4.3. Defined for x > 0.
    small = x < 8.0
    y = x * x
    p1 = -2957821389.0 + y * (7062834065.0 + y *
                              (-512359803.6 + y *
                               (10879881.29 + y *
                                (-86327.92757 + y * 228.4622733))))
    q1 = 40076544269.0 + y * (745249964.8 + y * (7189466.438 + y *
                                                 (47447.26470 + y *
                                                  (226.1030244 + y))))
    xs = tl.where(small, x, 1.0)
    small_val = (p1 / q1) + 0.636619772 * _j0(x) * tl.log(xs)
    xl = tl.where(small, 8.0, x)
    z = 8.0 / xl
    y2 = z * z
    xx = xl - 0.785398164
    pa = 1.0 + y2 * (-0.1098628627e-2 + y2 *
                     (0.2734510407e-4 + y2 *
                      (-0.2073370639e-5 + y2 * 0.2093887211e-6)))
    pb = -0.1562499995e-1 + y2 * (0.1430488765e-3 + y2 *
                                  (-0.6911147651e-5 + y2 *
                                   (0.7621095161e-6 + y2 * (-0.934935152e-7))))
    large_val = tl.sqrt(
        0.636619772 / xl) * (tl.sin(xx) * pa + z * tl.cos(xx) * pb)
    return tl.where(small, small_val, large_val)


@triton.jit
def _y1(x):
    # Bessel Y1 (second kind), A&S 9.4.5/9.4.6. x > 0.
    small = x < 8.0
    y = x * x
    p1 = x * (-0.4900604943e13 + y *
              (0.1275274390e13 + y *
               (-0.5153438139e11 + y *
                (0.7349264551e9 + y *
                 (-0.4237922726e7 + y * 0.8511937935e4)))))
    q1 = 0.2499580570e14 + y * (0.4244419664e12 + y *
                                (0.3733650367e10 + y *
                                 (0.2245904002e8 + y *
                                  (0.1020426050e6 + y *
                                   (0.3549632885e3 + y)))))
    xs = tl.where(small, x, 1.0)
    small_val = (p1 / q1) + 0.636619772 * (_j1(x) * tl.log(xs) - 1.0 / xs)
    xl = tl.where(small, 8.0, x)
    z = 8.0 / xl
    y2 = z * z
    xx = xl - 2.356194491
    pa = 1.0 + y2 * (0.183105e-2 + y2 * (-0.3516396496e-4 + y2 *
                                         (0.2457520174e-5 + y2 *
                                          (-0.240337019e-6))))
    pb = 0.04687499995 + y2 * (-0.2002690873e-3 + y2 *
                               (0.8449199096e-5 + y2 *
                                (-0.88228987e-6 + y2 * 0.105787412e-6)))
    large_val = tl.sqrt(
        0.636619772 / xl) * (tl.sin(xx) * pa + z * tl.cos(xx) * pb)
    # j1(0) is 0 and log(0) is -inf, so the small-x arm evaluates 0 * -inf and
    # poisons the pole to nan.
    val = tl.where(small, small_val, large_val)
    return tl.where(x == 0.0, float("-inf"), val)


@triton.jit
def _nextafter(x, y):
    # Bit-space comparison and stepping so Apple GPU FTZ never conflates
    # subnormals with 0.0f.
    xf = tl.cast(x, tl.float32)
    yf = tl.cast(y, tl.float32)
    xb = xf.to(tl.uint32, bitcast=True)
    yb = yf.to(tl.uint32, bitcast=True)
    x_mag = xb & 0x7FFFFFFF
    y_mag = yb & 0x7FFFFFFF
    # Signed monotonic key: negative values flip magnitude bits.
    xk = tl.where((xb & 0x80000000) != 0, -(x_mag.to(tl.int32)),
                  x_mag.to(tl.int32))
    yk = tl.where((yb & 0x80000000) != 0, -(y_mag.to(tl.int32)),
                  y_mag.to(tl.int32))
    up = yk > xk
    x_neg = (xb & 0x80000000) != 0
    step = tl.where(x_neg, tl.where(up, -1, 1), tl.where(up, 1, -1))
    stepped = (xb.to(tl.int32) + step).to(tl.float32, bitcast=True)
    from_zero = tl.where(up, tl.full(xb.shape, 1, tl.uint32),
                         tl.full(xb.shape, 0x80000001,
                                 tl.uint32)).to(tl.float32, bitcast=True)
    r = tl.where(x_mag == 0, from_zero, stepped)
    r = tl.where(xk == yk, yf, r)
    r = tl.where(_isnan(xf) | _isnan(yf), xf + yf, r)
    return r.to(x.dtype)


@triton.jit
def _ilogb(x):
    # The ALU reads a subnormal operand as zero, so every test here is on the
    # bit pattern: comparing or scaling the value would classify one as zero.
    mag = tl.cast(x, tl.float32).to(tl.int32, bitcast=True) & 0x7FFFFFFF
    e = (mag >> 23) - 127
    # A subnormal's exponent is the position of its highest set bit.
    lead = 0
    m = mag
    for shift in tl.static_range(4, -1, -1):
        step = 1 << shift
        wide = m >= (1 << step)
        lead += tl.where(wide, step, 0)
        m = tl.where(wide, m >> step, m)
    sub = tl.where(mag == 0, -2147483648, lead - 149)
    res = tl.where(mag < 0x00800000, sub, e)
    res = tl.where(mag == 0x7F800000, 2147483647, res)
    res = tl.where(mag > 0x7F800000, -2147483648, res)
    return res.to(tl.int32)


@triton.jit
def _ldexp(x, n):
    # Apply exponent shift in three clamped stages of [-126, 127] so full
    # normal+subnormal range works, and handle extreme |n| > 278 cleanly.
    xf = tl.cast(x, tl.float32)
    ni = tl.cast(n, tl.int32)
    k = tl.minimum(tl.maximum(ni, -378), 378)
    s1 = tl.minimum(tl.maximum(k, -126), 127)
    k = k - s1
    s2 = tl.minimum(tl.maximum(k, -126), 127)
    s3 = k - s2
    f1 = ((s1 + 127) << 23).to(tl.float32, bitcast=True)
    f2 = ((s2 + 127) << 23).to(tl.float32, bitcast=True)
    f3 = ((s3 + 127) << 23).to(tl.float32, bitcast=True)
    res = xf * f1 * f2 * f3
    zero_signed = _copysign(0.0, xf)
    inf_signed = _copysign(float("inf"), xf)
    res = tl.where((ni < -278) & _finitef(xf), zero_signed, res)
    res = tl.where((ni > 278) & _finitef(xf) & (xf != 0.0), inf_signed, res)
    return res


@triton.jit
def _popc(x):
    return tl.inline_asm_elementwise("agpu.math.popc",
                                     "=r,r", [x],
                                     dtype=tl.int32,
                                     is_pure=True,
                                     pack=1)


@triton.jit
def _clz(x):
    return tl.inline_asm_elementwise("agpu.math.clz",
                                     "=r,r", [x],
                                     dtype=tl.int32,
                                     is_pure=True,
                                     pack=1)


COMPOSITES = {
    'clz': _clz,
    'popc': _popc,
    'log1p': _log1p,
    'exp10': _exp10,
    'log10': _log10,
    'cbrt': _cbrt,
    'pow': _pow,
    'tan': _tan,
    'tanh': _tanh,
    'sinh': _sinh,
    'cosh': _cosh,
    'asinh': _asinh,
    'acosh': _acosh,
    'atanh': _atanh,
    'acos': _acos,
    'asin': _asin,
    'atan': _atan,
    'atan2': _atan2,
    'fmod': _fmod,
    'hypot': _hypot,
    'copysign': _copysign,
    'nextafter': _nextafter,
    'ldexp': _ldexp,
    'ilogb': _ilogb,
    'rint': _rint,
    'nearbyint': _rint,
    'llrint': _llrint,
    'lrint': _llrint,
    'erfc': _erfc,
    'erfcx': _erfcx,
    'expm1': _expm1,
    'lgamma': _lgamma,
    'erfinv': _erfinv,
    'trunc': _trunc,
    'signbit': _signbit,
    'isinf': _isinf,
    'isnan': _isnan,
    'finitef': _finitef,
    'isfinited': _finitef,
    'div_rz': _div_rz,
    'mul_rn': _mul_rn,
    'fast_dividef': _fast_dividef,
    'fast_tanh': _tanh,
    'fast_erf': DIRECT.get('erf', _tanh),
    'fast_gelu': _fast_gelu,
    'cyl_bessel_i0': _cyl_bessel_i0,
    'cyl_bessel_i1': _cyl_bessel_i1,
    'j0': _j0,
    'j1': _j1,
    'y0': _y0,
    'y1': _y1,
}

ALL_STUBS = {**DIRECT, **COMPOSITES}

# Export every stub as a module attribute so MetalBackend.get_module_map()
# maps triton.language.extra.libdevice directly to this module.
globals().update(ALL_STUBS)
