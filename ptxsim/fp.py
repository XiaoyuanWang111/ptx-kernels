"""IEEE 754 binary32 arithmetic on bit patterns, rounded to nearest even.

Every operation computes the exact result with Python integers and rounds it
once, so add, sub, mul, fma, div and sqrt are correctly rounded by construction
(no double-precision intermediate, hence no double rounding). Subnormal inputs
and results are kept (no flush to zero), as for the PTX instructions without
the .ftz modifier.

NaN results of arithmetic are returned as CANONICAL_NAN; the interpreter does
not model NaN payloads of arithmetic results, and the tests compare those
results by NaN-ness only. Instructions that move bits (mov, selp, and max.f32
when exactly one input is NaN) keep payloads exactly.
"""

import math
import struct

_U32 = struct.Struct("<I")
_F32 = struct.Struct("<f")

SIGN = 0x80000000
POS_INF = 0x7F800000
NEG_INF = 0xFF800000
CANONICAL_NAN = 0x7FFFFFFF


def to_float(bits):
    """The value of a binary32 bit pattern as a Python float (exact)."""
    return _F32.unpack(_U32.pack(bits & 0xFFFFFFFF))[0]


def from_float(x):
    """Bit pattern of a Python float that is exactly representable in binary32."""
    return _U32.unpack(_F32.pack(x))[0]


def is_nan(b):
    return (b & 0x7F800000) == 0x7F800000 and (b & 0x007FFFFF) != 0


def is_inf(b):
    return (b & 0x7FFFFFFF) == 0x7F800000


def is_zero(b):
    return (b & 0x7FFFFFFF) == 0


def _decode(b):
    """Finite binary32 -> (signed integer m, exponent e) with value m * 2**e."""
    e = (b >> 23) & 0xFF
    f = b & 0x7FFFFF
    if e == 0:
        m, ex = f, -149
    else:
        m, ex = f | 0x800000, e - 150
    return (-m if b & SIGN else m), ex


def round_exact(m, e, sticky=False):
    """Round the exact value m * 2**e (m a nonzero signed int) to binary32, RNE.

    `sticky` is True when the true value is slightly larger in magnitude than
    |m| * 2**e (a nonzero remainder below the last bit of m); it only breaks ties.
    """
    neg = m < 0
    mag = -m if neg else m
    if sticky:  # append the sticky bit below everything else
        mag = (mag << 1) | 1
        e -= 1
    q = max(mag.bit_length() + e - 24, -149)  # exponent of the result's last bit
    if q <= e:
        r = mag << (e - q)  # exact, fewer than 24 significant bits shifted up
    else:
        sh = q - e
        r = mag >> sh
        rem = mag & ((1 << sh) - 1)
        half = 1 << (sh - 1)
        if rem > half or (rem == half and (r & 1)):
            r += 1
        if r == 1 << 24:
            r >>= 1
            q += 1
    sign = SIGN if neg else 0
    if r >= 1 << 23:  # normal
        biased = q + 150
        if biased >= 255:
            return sign | POS_INF
        return sign | (biased << 23) | (r - (1 << 23))
    return sign | r  # subnormal (q == -149) or zero


def _sum_exact(m1, e1, m2, e2):
    e = min(e1, e2)
    return (m1 << (e1 - e)) + (m2 << (e2 - e)), e


def add(a, b):
    if is_nan(a) or is_nan(b):
        return CANONICAL_NAN
    if is_inf(a) or is_inf(b):
        if is_inf(a) and is_inf(b) and (a ^ b) & SIGN:
            return CANONICAL_NAN
        return a if is_inf(a) else b
    if is_zero(a) and is_zero(b):
        return a & b & SIGN  # -0 only for (-0) + (-0)
    if is_zero(a):
        return b
    if is_zero(b):
        return a
    m, e = _sum_exact(*_decode(a), *_decode(b))
    if m == 0:
        return 0  # exact cancellation gives +0 when rounding to nearest
    return round_exact(m, e)


def sub(a, b):
    return add(a, b ^ SIGN)


def mul(a, b):
    sign = (a ^ b) & SIGN
    if is_nan(a) or is_nan(b):
        return CANONICAL_NAN
    if is_inf(a) or is_inf(b):
        if is_zero(a) or is_zero(b):
            return CANONICAL_NAN
        return sign | POS_INF
    if is_zero(a) or is_zero(b):
        return sign
    ma, ea = _decode(a)
    mb, eb = _decode(b)
    return round_exact(ma * mb, ea + eb)


def fma(a, b, c):
    """a * b + c with a single rounding (fma.rn.f32)."""
    if is_nan(a) or is_nan(b) or is_nan(c):
        return CANONICAL_NAN
    psign = (a ^ b) & SIGN
    if is_inf(a) or is_inf(b):
        if is_zero(a) or is_zero(b):
            return CANONICAL_NAN
        if is_inf(c) and (c & SIGN) != psign:
            return CANONICAL_NAN
        return psign | POS_INF
    if is_inf(c):
        return c
    if is_zero(a) or is_zero(b):
        if is_zero(c):
            return psign & c  # -0 only when the product and c are both -0
        return c
    ma, ea = _decode(a)
    mb, eb = _decode(b)
    if is_zero(c):
        return round_exact(ma * mb, ea + eb)
    m, e = _sum_exact(ma * mb, ea + eb, *_decode(c))
    if m == 0:
        return 0
    return round_exact(m, e)


def div(a, b):
    """a / b correctly rounded (div.rn.f32)."""
    sign = (a ^ b) & SIGN
    if is_nan(a) or is_nan(b):
        return CANONICAL_NAN
    if is_inf(a):
        return CANONICAL_NAN if is_inf(b) else sign | POS_INF
    if is_inf(b):
        return sign
    if is_zero(b):
        return CANONICAL_NAN if is_zero(a) else sign | POS_INF
    if is_zero(a):
        return sign
    ma, ea = _decode(a)
    mb, eb = _decode(b)
    ma, mb = abs(ma), abs(mb)
    k = max(0, 27 + mb.bit_length() - ma.bit_length())  # quotient gets >= 27 bits
    q, r = divmod(ma << k, mb)
    m = -q if sign else q
    return round_exact(m, ea - eb - k, sticky=r != 0)


def sqrt(a):
    """Square root correctly rounded (sqrt.rn.f32)."""
    if is_nan(a):
        return CANONICAL_NAN
    if is_zero(a):
        return a  # sqrt(-0) = -0
    if a & SIGN:
        return CANONICAL_NAN
    if is_inf(a):
        return a
    m, e = _decode(a)
    if e & 1:
        m <<= 1
        e -= 1
    k = 27  # 2k extra bits under the root give k extra result bits
    big = m << (2 * k)
    r = math.isqrt(big)
    return round_exact(r, (e - 2 * k) // 2, sticky=r * r != big)


def max_f32(a, b):
    """max.f32 (no .NaN modifier): the PTX ISA's semantics for max.

    NaN and NaN -> NaN; one NaN -> the other operand; both zero -> +0 is
    larger than -0; otherwise the larger value.
    """
    if is_nan(a) and is_nan(b):
        return CANONICAL_NAN
    if is_nan(a):
        return b
    if is_nan(b):
        return a
    if is_zero(a) and is_zero(b):
        return a & b  # -0 only when both are -0
    return a if to_float(a) > to_float(b) else b


def exact_from_double(x):
    """Bit pattern of the binary32 value equal to the Python float x, or None if x is
    not exactly representable (the interpreter then refuses the literal)."""
    if math.isnan(x) or math.isinf(x):
        return None
    if x == 0.0:
        return SIGN if math.copysign(1.0, x) < 0 else 0
    num, den = x.as_integer_ratio()  # den is a power of two
    bits = round_exact(num, -(den.bit_length() - 1))
    return bits if to_float(bits) == x else None


def cvt_rn_f32_from_int(v):
    """cvt.rn.f32.u32 / .s32 from an integer value."""
    if v == 0:
        return 0
    return round_exact(v, 0)


# setp comparisons on binary32 operands. The PTX names without a "u" suffix
# are ordered: false when either operand is NaN (including "ne").
def setp_f32(cmp, a, b):
    if is_nan(a) or is_nan(b):
        return False
    x, y = to_float(a), to_float(b)
    if cmp == "eq":
        return x == y
    if cmp == "ne":
        return x != y
    if cmp == "lt":
        return x < y
    if cmp == "le":
        return x <= y
    if cmp == "gt":
        return x > y
    if cmp == "ge":
        return x >= y
    raise ValueError(cmp)
