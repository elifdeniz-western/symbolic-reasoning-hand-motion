"""Outward-rounded affine enclosures; auxiliary noise is never probabilistic.

Each object encloses c + sum(a_i * xi_i) + R, with |xi_i| <= 1 and R an
interval remainder. Reusing a symbol preserves linear dependence. Products
retain their exact linear part and enclose the nonlinear deviation product.
Every coefficient-rounding error is added to R. Optional interval caps are
intersections with independently valid enclosures of the same expression.
"""
from fractions import Fraction

from validation.remainder.Certified_interval_arithmetic import Interval


class EmptyDomain(Exception):
    """An interval contradiction proved this domain has no admissible point."""


def intersect(first, second):
    lo, hi = max(first.lo, second.lo), min(first.hi, second.hi)
    if lo > hi:
        raise EmptyDomain("Disjoint rigorous interval enclosures.")
    return Interval(lo, hi, bits=min(first.bits, second.bits))


class Affine:
    __slots__ = ("c", "a", "rem", "bits", "bound")

    def __init__(self, centre=0, coefficients=None, remainder=None, *, bits=80, cap=None):
        self.bits = bits
        exact = Fraction(centre)
        self.c = Interval.point(exact, bits=bits).lo
        rest = Interval.point(exact - self.c, bits=bits)
        self.a = {}
        rounding = Fraction(0)
        for symbol, value in (coefficients or {}).items():
            value = Fraction(value)
            rounded = Interval.point(value, bits=bits).lo
            rounding += abs(value - rounded)
            if rounded:
                self.a[symbol] = rounded
        rest += Interval(-rounding, rounding, bits=bits)
        if remainder is not None:
            rest += remainder
        self.rem = rest
        width = sum(abs(v) for v in self.a.values())
        bound = Interval(self.c - width, self.c + width, bits=bits) + rest
        self.bound = bound if cap is None else intersect(bound, cap)

    def coerce(self, other):
        return other if isinstance(other, Affine) else Affine(other, bits=self.bits)

    def cap(self, bounds):
        return Affine(self.c, self.a, self.rem, bits=self.bits, cap=intersect(self.bound, bounds))

    def __neg__(self):
        return Affine(-self.c, {k: -v for k, v in self.a.items()}, -self.rem,
                      bits=self.bits, cap=-self.bound)

    def __add__(self, other):
        other = self.coerce(other)
        coefficients = dict(self.a)
        for key, value in other.a.items():
            coefficients[key] = coefficients.get(key, 0) + value
        return Affine(self.c + other.c, coefficients, self.rem + other.rem,
                      bits=min(self.bits, other.bits), cap=self.bound + other.bound)

    __radd__ = __add__

    def __sub__(self, other):
        if self is other:
            return Affine(0, bits=self.bits)
        return self + (-self.coerce(other))

    def __rsub__(self, other):
        return self.coerce(other) - self

    def __mul__(self, other):
        other = self.coerce(other)
        coefficients = {k: other.c * v for k, v in self.a.items()}
        for key, value in other.a.items():
            coefficients[key] = coefficients.get(key, 0) + self.c * value
        first_dev, second_dev = self.bound - self.c, other.bound - other.c
        nonlinear = first_dev.square() if other is self else first_dev * second_dev
        remainder = self.c * other.rem + other.c * self.rem + nonlinear
        cap = self.bound.square() if other is self else self.bound * other.bound
        return Affine(self.c * other.c, coefficients, remainder,
                      bits=min(self.bits, other.bits), cap=cap)

    __rmul__ = __mul__

    def __truediv__(self, scalar):
        if isinstance(scalar, Affine):
            raise TypeError("Only exact scalar division is implemented.")
        return self * (Fraction(1) / Fraction(scalar))

    def square(self):
        return self * self


class Symbols:
    """Auxiliary variables start after the 63 landmark coordinate symbols."""
    def __init__(self, bits):
        self.next_id = 63
        self.bits = bits

    def enclosure(self, interval):
        symbol = self.next_id
        self.next_id += 1
        return Affine(interval.midpoint, {symbol: interval.radius}, bits=self.bits, cap=interval)

    def sqrt(self, expression):
        return self.enclosure(expression.bound.sqrt())
