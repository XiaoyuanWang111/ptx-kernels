"""Exactness of ptxsim.fp, the float32 arithmetic the interpreter executes.

add/sub/mul/div/sqrt are compared with NumPy's float32 operations (IEEE 754,
round to nearest even). fma has no float32 counterpart in NumPy, so it is checked
against exact rational arithmetic (fractions.Fraction) with an independent
nearest-even selection.
"""

from fractions import Fraction

import numpy as np
import pytest

from ptxsim import fp


def _sample(seed, n=4000):
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 2**32, n, dtype=np.uint64).astype(np.uint32)  # every class of value
    normal = rng.standard_normal(n).astype(np.float32).view(np.uint32)
    sub = (rng.standard_normal(n) * 1e-39).astype(np.float32).view(np.uint32)  # subnormals
    with np.errstate(over="ignore"):
        big = (rng.standard_normal(n) * 1e38).astype(np.float32).view(np.uint32)  # overflow region
    return np.concatenate([raw, normal, sub, big])


def _same(got, want):
    return got == want or (fp.is_nan(got) and fp.is_nan(want))


@pytest.mark.parametrize("name,op,npop", [
    ("add", fp.add, np.add), ("sub", fp.sub, np.subtract),
    ("mul", fp.mul, np.multiply), ("div", fp.div, np.divide),
])
def test_binary_ops_match_numpy_float32(name, op, npop):
    a, b = _sample(1), _sample(2)
    with np.errstate(all="ignore"):
        want = npop(a.view(np.float32), b.view(np.float32)).view(np.uint32)
    bad = [(x, y) for x, y, w in zip(a.tolist(), b.tolist(), want.tolist()) if not _same(op(x, y), w)]
    assert bad == []


def test_sqrt_matches_numpy_float32():
    a = _sample(3)
    with np.errstate(all="ignore"):
        want = np.sqrt(a.view(np.float32)).view(np.uint32)
    assert [x for x, w in zip(a.tolist(), want.tolist()) if not _same(fp.sqrt(x), w)] == []


def _value(bits):
    return Fraction(fp.to_float(bits))


def _neighbours(bits):
    """The float32 values just below and just above a finite nonzero float32."""
    x = np.array([bits], dtype=np.uint32).view(np.float32)
    lo = np.nextafter(x, np.float32(-np.inf)).view(np.uint32)[0]
    hi = np.nextafter(x, np.float32(np.inf)).view(np.uint32)[0]
    return int(lo), int(hi)


def _is_correctly_rounded(bits, exact):
    """True if float32 `bits` is the nearest float32 to the rational `exact`, ties to even."""
    if fp.is_inf(bits) or fp.is_nan(bits):
        return False
    r = _value(bits)
    for nb in _neighbours(bits):
        if fp.is_inf(nb):
            continue
        d_r, d_n = abs(exact - r), abs(exact - _value(nb))
        if d_n < d_r:
            return False
        if d_n == d_r and (bits & 1):  # a tie must land on the even significand
            return False
    return True


def test_fma_is_correctly_rounded_against_fractions():
    rng = np.random.default_rng(4)
    n = 3000
    a = rng.standard_normal(n).astype(np.float32).view(np.uint32)
    b = rng.standard_normal(n).astype(np.float32).view(np.uint32)
    # c near -a*b makes the sum cancel, the hard case for a single rounding
    c = np.where(rng.random(n) < 0.5,
                 rng.standard_normal(n).astype(np.float32),
                 -(a.view(np.float32) * b.view(np.float32)) * np.float32(1 + 2**-20)).astype(np.float32).view(np.uint32)
    checked = 0
    for x, y, z in zip(a.tolist(), b.tolist(), c.tolist()):
        exact = _value(x) * _value(y) + _value(z)
        got = fp.fma(x, y, z)
        if exact == 0:
            assert fp.is_zero(got)
            continue
        assert _is_correctly_rounded(got, exact), (hex(x), hex(y), hex(z))
        checked += 1
    assert checked > 2900


def test_fma_rounds_once_where_double_rounding_fails():
    a = fp.from_float(1.0 + 2.0 ** -12)
    c = fp.from_float(2.0 ** -80)
    # a*a = 1 + 2^-11 + 2^-24: exactly halfway between two float32 values.
    want = fp.from_float(1.0 + 2.0 ** -11 + 2.0 ** -23)  # c pushes the exact sum above halfway
    assert fp.fma(a, a, c) == want
    exact = _value(a) * _value(a) + _value(c)
    assert _is_correctly_rounded(want, exact)  # the oracle agrees ...
    assert not _is_correctly_rounded(fp.from_float(1.0 + 2.0 ** -11), exact)  # ... and is not vacuous
    # Rounding the product first (mul.rn then add.rn) lands on the even neighbour instead.
    assert fp.add(fp.mul(a, a), c) == fp.from_float(1.0 + 2.0 ** -11)
    # So does a double-precision fma followed by a cast to float32 (two roundings).
    # float(Fraction) rounds the exact value to the nearest double, which is what an fma returns.
    x = Fraction(1.0 + 2.0 ** -12)
    assert np.float32(float(x * x + Fraction(2.0 ** -80))) == np.float32(1.0 + 2.0 ** -11)


def test_fma_special_values():
    inf, ninf, nan = fp.POS_INF, fp.NEG_INF, fp.CANONICAL_NAN
    one, zero, nzero = fp.from_float(1.0), 0, fp.SIGN
    assert fp.is_nan(fp.fma(inf, zero, one))
    assert fp.is_nan(fp.fma(inf, one, ninf))
    assert fp.fma(inf, one, inf) == inf
    assert fp.fma(one, one, ninf) == ninf
    assert fp.is_nan(fp.fma(nan, one, one))
    assert fp.fma(nzero, one, nzero) == nzero  # (-0) + (-0) = -0
    assert fp.fma(nzero, one, zero) == zero  # (-0) + (+0) = +0
    assert fp.fma(one, one, fp.from_float(-1.0)) == zero  # exact cancellation gives +0
    big = fp.from_float(3.0e38)
    assert fp.fma(big, fp.from_float(2.0), zero) == inf  # overflow rounds to +inf


def test_max_follows_the_isa_semantics():
    nan, nan2 = 0x7FC00000, 0xFFC00001
    x = fp.from_float(-3.5)
    assert fp.max_f32(nan, x) == x  # one NaN: the other operand
    assert fp.max_f32(x, nan2) == x
    assert fp.is_nan(fp.max_f32(nan, nan2))  # both NaN: NaN
    assert fp.max_f32(fp.SIGN, 0) == 0  # +0 is larger than -0
    assert fp.max_f32(0, fp.SIGN) == 0
    assert fp.max_f32(fp.SIGN, fp.SIGN) == fp.SIGN
    assert fp.max_f32(fp.from_float(2.0), fp.from_float(1.0)) == fp.from_float(2.0)


def test_setp_comparisons_are_ordered():
    nan, one = 0x7FC00000, fp.from_float(1.0)
    for cmp in ("eq", "ne", "lt", "le", "gt", "ge"):
        assert fp.setp_f32(cmp, nan, one) is False
        assert fp.setp_f32(cmp, one, nan) is False
    assert fp.setp_f32("lt", fp.SIGN, 0) is False  # -0 < +0 is false
    assert fp.setp_f32("eq", fp.SIGN, 0) is True


def test_int_to_float_rounds_to_nearest_even():
    assert fp.cvt_rn_f32_from_int(2**24 + 1) == fp.from_float(2.0 ** 24)  # tie -> even
    assert fp.cvt_rn_f32_from_int(2**24 + 3) == fp.from_float(2.0 ** 24 + 4)  # tie -> even
    assert fp.cvt_rn_f32_from_int(4096) == fp.from_float(4096.0)


def test_decimal_literals_must_be_exact():
    assert fp.exact_from_double(1.0) == 0x3F800000
    assert fp.exact_from_double(-0.0) == fp.SIGN
    assert fp.exact_from_double(0.1) is None
