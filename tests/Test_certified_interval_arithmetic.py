"""Exact enclosure tests plus floating-reference corroboration of angles."""

import math
import unittest
from fractions import Fraction

from validation.remainder.Certified_interval_arithmetic import (
    Interval, atan, atan2, atan2_degrees, decimal_exact, hull, pi_interval, sqrt,
)


class ExactArithmeticTests(unittest.TestCase):
    def assertContains(self, interval, value):
        self.assertTrue(interval.contains(value), (interval, value))

    def test_dyadic_rounding_both_signs(self):
        positive = Interval.point(Fraction(1, 3), bits=4)
        negative = Interval.point(Fraction(-1, 3), bits=4)
        self.assertEqual((positive.lo, positive.hi), (Fraction(5, 16), Fraction(6, 16)))
        self.assertEqual((negative.lo, negative.hi), (Fraction(-6, 16), Fraction(-5, 16)))

    def test_float_input_means_exact_binary_float(self):
        value = Fraction(*0.1.as_integer_ratio())
        interval = Interval.point(0.1)
        self.assertEqual(interval.lo, value)
        self.assertEqual(interval.hi, value)
        self.assertNotEqual(value, decimal_exact("0.1"))
        self.assertEqual(decimal_exact("1.25e-3"), Fraction(1, 800))

    def test_endpoint_arithmetic(self):
        left = Interval(-2, 3)
        right = Interval(4, 5)
        self.assertEqual(left + right, Interval(2, 8))
        self.assertEqual(left - right, Interval(-7, -1))
        self.assertEqual(left * right, Interval(-10, 15))
        self.assertContains(left / right, Fraction(-1, 2))
        self.assertContains(left / right, Fraction(3, 4))
        self.assertEqual(2 - left, Interval(-1, 4))
        self.assertContains(1 / Interval(3, 4), Fraction(1, 3))
        self.assertContains(1 / Interval(-4, -3), Fraction(-1, 3))

    def test_exact_rational_point_operations_are_enclosed(self):
        samples = [Fraction(-5, 7), Fraction(-1, 100), Fraction(0),
                   Fraction(2, 3), Fraction(123, 17)]
        for left in samples:
            for right in samples:
                a, b = Interval(left, bits=24), Interval(right, bits=24)
                self.assertContains(a + b, left + right)
                self.assertContains(a - b, left - right)
                self.assertContains(a * b, left * right)
                if right:
                    self.assertContains(a / b, left / right)
                for result in (a + b, a - b, a * b):
                    self.assertEqual((result.lo * 2**24).denominator, 1)
                    self.assertEqual((result.hi * 2**24).denominator, 1)

    def test_sqrt_enclosure_by_exact_squaring(self):
        for bits in (0, 4, 32, 96, 128):
            for value in (Fraction(0), Fraction(2), Fraction(1, 3),
                          Fraction(1000000001, 17), Fraction(1, 10**40)):
                source = Interval(value, bits=bits)
                result = source.sqrt()
                self.assertGreaterEqual(result.lo, 0)
                self.assertLessEqual(result.lo**2, source.lo)
                self.assertGreaterEqual(result.hi**2, source.hi)
                grid = Fraction(1, 2**bits)
                self.assertGreater((result.lo + grid)**2, source.lo)
                if result.hi:
                    self.assertLess((result.hi - grid)**2, source.hi)
        self.assertEqual(sqrt(Interval(4, 9)), Interval(2, 3))

    def test_abs_powers_hull_and_comparisons(self):
        value = Interval(-2, 3)
        self.assertEqual(abs(value), Interval(0, 3))
        self.assertEqual(value.square(), Interval(0, 9))
        self.assertEqual(value**3, Interval(-8, 27))
        self.assertEqual(Interval(-3, -2)**2, Interval(4, 9))
        self.assertEqual(hull(Interval(-3, -1), Interval(2, 4), 6), Interval(-3, 6))
        self.assertTrue(Interval(0, 1) < Interval(2, 3))
        self.assertFalse(Interval(0, 2) < Interval(1, 3))
        self.assertTrue(Interval(0, 2).overlaps(Interval(1, 3)))
        self.assertEqual((Interval(1, bits=24) + Interval(2, bits=96)).bits, 24)

    def test_float_export_rounds_outward(self):
        for value in (Fraction(1, 3), Fraction(-1, 3), Fraction(1, 10**100),
                      Fraction(-1, 10**100), Fraction(10**400), Fraction(-10**400)):
            interval = Interval(value, bits=512)
            lower, upper = interval.to_float_bounds()
            if math.isfinite(lower):
                self.assertLessEqual(Fraction.from_float(lower), interval.lo)
            else:
                self.assertEqual(lower, -math.inf)
            if math.isfinite(upper):
                self.assertGreaterEqual(Fraction.from_float(upper), interval.hi)
            else:
                self.assertEqual(upper, math.inf)

    def test_invalid_domains_fail(self):
        with self.assertRaises(ValueError):
            Interval(2, 1)
        with self.assertRaises(ValueError):
            sqrt(Interval(-1, 2))
        with self.assertRaises(ZeroDivisionError):
            Interval(1) / Interval(-1, 1)
        with self.assertRaises(ValueError):
            atan2(1, Interval(0, 2))
        with self.assertRaises(ValueError):
            Interval(float("nan"))
        with self.assertRaises(ValueError):
            Interval(float("inf"))


class TranscendentalTests(unittest.TestCase):
    def test_pi_rational_reference_bounds(self):
        result = pi_interval()
        self.assertGreater(result.lo, decimal_exact("3.1415926535897932384626433832"))
        self.assertLess(result.hi, decimal_exact("3.1415926535897932384626433834"))
        self.assertLessEqual(result.width, Fraction(2, 2**96))

    def test_atan_special_values_and_symmetry(self):
        self.assertEqual(atan(0), Interval(0))
        self.assertTrue(atan(1).overlaps(pi_interval() / 4))
        for value in (Fraction(1, 100), Fraction(1, 2), Fraction(3, 4), 2, 100):
            self.assertEqual(atan(-value), -atan(value))
        interval = atan(Interval(-2, 3))
        self.assertTrue(interval.contains(atan(-2)))
        self.assertTrue(interval.contains(atan(3)))

    def test_atan_reference_floats_corroborate(self):
        # Standard-library float references are a plausibility check only;
        # the implementation's rational remainder bound supplies the proof.
        for value in (-1000.0, -2.0, -1.0, -0.51, -0.5, -0.01, 0.0,
                      0.01, 0.5, 0.51, 1.0, 2.0, 1000.0):
            result = atan(value)
            self.assertAlmostEqual(float(result.midpoint), math.atan(value), places=14)
            self.assertLessEqual(result.width, Fraction(4, 2**96))

    def test_atan2_degrees_and_positive_x_domain(self):
        forty_five = atan2_degrees(1, 1)
        self.assertTrue(forty_five.contains(45))
        self.assertTrue(atan2_degrees(-1, 1).contains(-45))
        self.assertEqual(atan2_degrees(0, 1), Interval(0))
        box = atan2_degrees(Interval(-1, 2), Interval(3, 5))
        self.assertTrue(box.contains(atan2_degrees(-1, 3)))
        self.assertTrue(box.contains(atan2_degrees(2, 3)))
        with self.assertRaises(ValueError):
            atan2(1, -1)


if __name__ == "__main__":
    unittest.main()
