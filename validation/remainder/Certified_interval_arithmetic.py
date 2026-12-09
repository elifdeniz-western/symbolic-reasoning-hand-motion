"""Small, dependency-free interval arithmetic for exact-real certificates.

Endpoints are ``Fraction`` objects on a dyadic grid. Every public arithmetic
operation rounds its lower endpoint down and its upper endpoint up. A Python
float is interpreted as its *exact binary value*, using ``as_integer_ratio``;
use ``decimal_exact("0.1")`` when the intended input is exactly one tenth.

These intervals enclose mathematical real-number expressions on the specified
inputs. They do not certify the separate rounding trajectory of a NumPy or
other floating-point implementation of those expressions.

Square roots use integer square roots. Arctangents use a rational alternating
series with an explicit remainder bound, and pi uses Machin's identity. Neither
``math.atan`` nor a floating-point approximation of pi establishes a bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
from math import inf, isfinite, isqrt, nextafter
from operator import index
from sys import float_info
from typing import Union


DEFAULT_BITS = 96
Scalar = Union[int, float, Fraction, Decimal]


def decimal_exact(value: str) -> Fraction:
    """Return the exact rational denoted by a finite decimal string."""
    number = Decimal(value)
    if not number.is_finite():
        raise ValueError("An exact decimal must be finite")
    return Fraction(number)


def _fraction(value: Scalar) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("Interval endpoints must be finite")
        return Fraction(value)
    if hasattr(value, "as_integer_ratio"):
        try:
            numerator, denominator = value.as_integer_ratio()
        except (ValueError, OverflowError) as error:
            raise ValueError("Interval endpoints must be finite") from error
        return Fraction(int(numerator), int(denominator))
    try:
        return Fraction(index(value))
    except TypeError as error:
        raise TypeError(
            "Use an integer, finite float, Fraction, or Decimal; "
            "use decimal_exact for decimal strings"
        ) from error


def _round_down(value: Fraction, bits: int) -> Fraction:
    scale = 1 << bits
    return Fraction((value.numerator * scale) // value.denominator, scale)


def _round_up(value: Fraction, bits: int) -> Fraction:
    scale = 1 << bits
    return Fraction(-((-value.numerator * scale) // value.denominator), scale)


@dataclass(frozen=True, init=False, eq=False)
class Interval:
    """Closed finite interval with outward rounding to ``2**(-bits)``.

    ``Interval(x)`` is an outward enclosure of x; if x is not on the grid it
    need not be a singleton. Mixed-precision operations use the smaller bit
    count. Ordering comparisons mean "every value satisfies this ordering";
    overlapping intervals will generally compare neither less nor greater.
    """

    lo: Fraction
    hi: Fraction
    bits: int

    def __init__(self, lo: Scalar, hi: Scalar | None = None,
                 bits: int = DEFAULT_BITS) -> None:
        bits = index(bits)
        if bits < 0:
            raise ValueError("bits must be nonnegative")
        lower = _fraction(lo)
        upper = lower if hi is None else _fraction(hi)
        if lower > upper:
            raise ValueError("An interval's lower bound exceeds its upper bound")
        object.__setattr__(self, "lo", _round_down(lower, bits))
        object.__setattr__(self, "hi", _round_up(upper, bits))
        object.__setattr__(self, "bits", bits)

    @classmethod
    def point(cls, value: Scalar, bits: int = DEFAULT_BITS) -> Interval:
        """Enclose the exact input value on the chosen grid."""
        return cls(value, bits=bits)

    @classmethod
    def from_bounds(cls, lo: Scalar, hi: Scalar,
                    bits: int = DEFAULT_BITS) -> Interval:
        return cls(lo, hi, bits=bits)

    @property
    def lower(self) -> Fraction:
        return self.lo

    @property
    def upper(self) -> Fraction:
        return self.hi

    @property
    def width(self) -> Fraction:
        return self.hi - self.lo

    @property
    def midpoint(self) -> Fraction:
        return (self.lo + self.hi) / 2

    @property
    def radius(self) -> Fraction:
        return self.width / 2

    def _coerce(self, other: Scalar | Interval) -> Interval:
        return other if isinstance(other, Interval) else Interval(other, bits=self.bits)

    def contains(self, other: Scalar | Interval) -> bool:
        if isinstance(other, Interval):
            return self.lo <= other.lo and other.hi <= self.hi
        return self.lo <= _fraction(other) <= self.hi

    def __contains__(self, other: Scalar | Interval) -> bool:
        return self.contains(other)

    def overlaps(self, other: Scalar | Interval) -> bool:
        rhs = self._coerce(other)
        return self.lo <= rhs.hi and rhs.lo <= self.hi

    def __add__(self, other: Scalar | Interval) -> Interval:
        rhs = self._coerce(other)
        return Interval(self.lo + rhs.lo, self.hi + rhs.hi,
                        bits=min(self.bits, rhs.bits))

    __radd__ = __add__

    def __sub__(self, other: Scalar | Interval) -> Interval:
        rhs = self._coerce(other)
        return Interval(self.lo - rhs.hi, self.hi - rhs.lo,
                        bits=min(self.bits, rhs.bits))

    def __rsub__(self, other: Scalar | Interval) -> Interval:
        return self._coerce(other) - self

    def __neg__(self) -> Interval:
        return Interval(-self.hi, -self.lo, bits=self.bits)

    def __pos__(self) -> Interval:
        return self

    def __mul__(self, other: Scalar | Interval) -> Interval:
        rhs = self._coerce(other)
        products = (self.lo * rhs.lo, self.lo * rhs.hi,
                    self.hi * rhs.lo, self.hi * rhs.hi)
        return Interval(min(products), max(products), bits=min(self.bits, rhs.bits))

    __rmul__ = __mul__

    def __truediv__(self, other: Scalar | Interval) -> Interval:
        rhs = self._coerce(other)
        if rhs.lo <= 0 <= rhs.hi:
            raise ZeroDivisionError("Cannot divide by an interval containing zero")
        quotients = (self.lo / rhs.lo, self.lo / rhs.hi,
                     self.hi / rhs.lo, self.hi / rhs.hi)
        return Interval(min(quotients), max(quotients), bits=min(self.bits, rhs.bits))

    def __rtruediv__(self, other: Scalar | Interval) -> Interval:
        return self._coerce(other) / self

    def __pow__(self, exponent: int) -> Interval:
        exponent = index(exponent)
        if exponent < 0:
            return 1 / (self ** (-exponent))
        if exponent == 0:
            return Interval(1, bits=self.bits)
        if exponent % 2:
            return Interval(self.lo ** exponent, self.hi ** exponent, bits=self.bits)
        farthest = max(abs(self.lo), abs(self.hi))
        nearest = 0 if self.lo <= 0 <= self.hi else min(abs(self.lo), abs(self.hi))
        return Interval(nearest ** exponent, farthest ** exponent, bits=self.bits)

    def square(self) -> Interval:
        """Enclose x squared, retaining the dependency between the factors."""
        return self ** 2

    def __abs__(self) -> Interval:
        if self.lo >= 0:
            return self
        if self.hi <= 0:
            return -self
        return Interval(0, max(-self.lo, self.hi), bits=self.bits)

    def abs(self) -> Interval:
        return abs(self)

    def hull(self, other: Scalar | Interval) -> Interval:
        rhs = self._coerce(other)
        return Interval(min(self.lo, rhs.lo), max(self.hi, rhs.hi),
                        bits=min(self.bits, rhs.bits))

    def sqrt(self) -> Interval:
        """Enclose the nonnegative square root; reject negative input bounds."""
        if self.lo < 0:
            raise ValueError("sqrt requires a nonnegative lower bound")
        scale = 1 << self.bits

        def floor_root(value: Fraction) -> int:
            scaled_floor = (value.numerator * scale * scale) // value.denominator
            return isqrt(scaled_floor)

        lower_numerator = floor_root(self.lo)
        upper_numerator = floor_root(self.hi)
        if Fraction(upper_numerator * upper_numerator, scale * scale) < self.hi:
            upper_numerator += 1
        return Interval(Fraction(lower_numerator, scale),
                        Fraction(upper_numerator, scale), bits=self.bits)

    def atan(self) -> Interval:
        """Enclose atan in radians using monotonicity and rational bounds."""
        lower, _ = _atan_point_bounds(self.lo, self.bits)
        _, upper = _atan_point_bounds(self.hi, self.bits)
        return Interval(lower, upper, bits=self.bits)

    def __lt__(self, other: Scalar | Interval) -> bool:
        return self.hi < self._coerce(other).lo

    def __le__(self, other: Scalar | Interval) -> bool:
        return self.hi <= self._coerce(other).lo

    def __gt__(self, other: Scalar | Interval) -> bool:
        return self.lo > self._coerce(other).hi

    def __ge__(self, other: Scalar | Interval) -> bool:
        return self.lo >= self._coerce(other).hi

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Interval):
            return self.lo == other.lo and self.hi == other.hi
        try:
            return self.lo == self.hi == _fraction(other)
        except (TypeError, ValueError):
            return False

    def __hash__(self) -> int:
        if self.lo == self.hi:
            return hash(self.lo)
        return hash((self.lo, self.hi))

    def to_float_bounds(self) -> tuple[float, float]:
        """Return outward-rounded binary64 bounds for display/export only."""
        def convert(value: Fraction, upward: bool) -> float:
            try:
                result = float(value)
            except OverflowError:
                result = inf if value > 0 else -inf
            if not isfinite(result):
                if upward:
                    return result if result > 0 else -float_info.max
                return result if result < 0 else float_info.max
            represented = Fraction.from_float(result)
            if upward and represented < value:
                return nextafter(result, inf)
            if not upward and represented > value:
                return nextafter(result, -inf)
            return result

        return convert(self.lo, False), convert(self.hi, True)


def _atan_small_bounds(value: Fraction, bits: int) -> tuple[Fraction, Fraction]:
    """Rigorous alternating-series enclosure for an exact |value| <= 1/2.

    Powers and partial sums themselves use outward interval arithmetic with
    guard bits. The omitted alternating tail has the sign of its first term
    and magnitude at most that term. This remains a proof even if accumulated
    arithmetic enclosure error exceeds the requested final grid spacing.
    """
    if abs(value) > Fraction(1, 2):
        raise ValueError("Internal atan series requires |value| <= 1/2")
    if value < 0:
        lower, upper = _atan_small_bounds(-value, bits)
        return -upper, -lower
    if value == 0:
        return Fraction(0), Fraction(0)

    working_bits = bits + 32
    argument = Interval(value, bits=working_bits)
    argument_squared = argument.square()
    power = argument
    partial_sum = Interval(0, bits=working_bits)
    tolerance = Fraction(1, 1 << (bits + 8))
    term_number = 0
    # For |value| <= 1/2 the exact terms decrease geometrically; the guarded
    # rounding floor is much smaller than tolerance, so this loop terminates.
    while True:
        term = power / (2 * term_number + 1)
        if term.hi <= tolerance:
            tail = (Interval(0, term.hi, bits=working_bits)
                    if term_number % 2 == 0
                    else Interval(-term.hi, 0, bits=working_bits))
            result = partial_sum + tail
            return result.lo, result.hi
        partial_sum = partial_sum + term if term_number % 2 == 0 else partial_sum - term
        power = power * argument_squared
        term_number += 1


@lru_cache(maxsize=32)
def pi_interval(bits: int = DEFAULT_BITS) -> Interval:
    """Enclose pi via pi = 16 atan(1/5) - 4 atan(1/239)."""
    bits = index(bits)
    if bits < 0:
        raise ValueError("bits must be nonnegative")
    working_bits = bits + 8
    first = Interval(*_atan_small_bounds(Fraction(1, 5), working_bits),
                     bits=working_bits)
    second = Interval(*_atan_small_bounds(Fraction(1, 239), working_bits),
                      bits=working_bits)
    result = 16 * first - 4 * second
    return Interval(result.lo, result.hi, bits=bits)


def _atan_point_bounds(value: Fraction, bits: int) -> tuple[Fraction, Fraction]:
    if value < 0:
        lower, upper = _atan_point_bounds(-value, bits)
        return -upper, -lower
    if value <= Fraction(1, 2):
        return _atan_small_bounds(value, bits)
    working_bits = bits + 8
    if value <= 2:
        reduced = (value - 1) / (value + 1)
        small = Interval(*_atan_small_bounds(reduced, working_bits),
                         bits=working_bits)
        result = pi_interval(working_bits) / 4 + small
    else:
        small = Interval(*_atan_small_bounds(1 / value, working_bits),
                         bits=working_bits)
        result = pi_interval(working_bits) / 2 - small
    return result.lo, result.hi


def sqrt(value: Scalar | Interval, bits: int = DEFAULT_BITS) -> Interval:
    return (value if isinstance(value, Interval) else Interval(value, bits=bits)).sqrt()


def atan(value: Scalar | Interval, bits: int = DEFAULT_BITS) -> Interval:
    return (value if isinstance(value, Interval) else Interval(value, bits=bits)).atan()


def atan2(y: Scalar | Interval, x: Scalar | Interval,
          bits: int = DEFAULT_BITS) -> Interval:
    """Enclose atan2(y, x) in radians, requiring x.lower > 0.

    This deliberately supports only the right half-plane, where atan2 has no
    branch cut and equals atan(y/x). Other domains fail conservatively.
    """
    if isinstance(x, Interval) and not isinstance(y, Interval):
        y = Interval(y, bits=x.bits)
    elif isinstance(y, Interval) and not isinstance(x, Interval):
        x = Interval(x, bits=y.bits)
    else:
        x = x if isinstance(x, Interval) else Interval(x, bits=bits)
        y = y if isinstance(y, Interval) else Interval(y, bits=bits)
    if x.lo <= 0:
        raise ValueError("Certified atan2 requires a strictly positive x lower bound")
    return (y / x).atan()


def atan2_degrees(y: Scalar | Interval, x: Scalar | Interval,
                  bits: int = DEFAULT_BITS) -> Interval:
    """Enclose atan2(y, x) in degrees for a strictly positive x interval."""
    radians = atan2(y, x, bits=bits)
    return radians * 180 / pi_interval(radians.bits)


def hull(*values: Scalar | Interval, bits: int = DEFAULT_BITS) -> Interval:
    """Return the smallest outward-grid interval containing all inputs."""
    if not values:
        raise ValueError("hull requires at least one value")
    interval_bits = [value.bits for value in values if isinstance(value, Interval)]
    chosen_bits = min(interval_bits) if interval_bits else bits
    result = values[0] if isinstance(values[0], Interval) else Interval(values[0], bits=chosen_bits)
    for value in values[1:]:
        result = result.hull(value)
    return result
