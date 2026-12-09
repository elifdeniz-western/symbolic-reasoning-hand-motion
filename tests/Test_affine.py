"""Regression tests. Numerical samples corroborate, but never certify, bounds."""
import copy
import math
import random
import unittest
from fractions import Fraction as F

import numpy as np

from hand_kinematics import Angle_calculation as angle
from validation.remainder.Certified_interval_arithmetic import Interval
from certification.affine import Affine, EmptyDomain, intersect
from certification.constrained import Context, evaluate, proper_basis, determinant


class AffineTests(unittest.TestCase):
    def test_cancellation(self):
        x = Affine(F(1, 3), {0: F(2, 7)}, bits=40)
        self.assertEqual((x - x).bound.lo, 0)
        self.assertEqual((x - x).bound.hi, 0)

    def test_rounding_and_products(self):
        rng = random.Random(1701)
        for _ in range(100):
            c, d, a, b = (F(rng.randint(-20, 20), rng.randint(1, 20)) for _ in range(4))
            x, y = Affine(c, {0: a}, bits=32), Affine(d, {0: b}, bits=32)
            for j in range(-10, 11):
                t = F(j, 10)
                for expression, exact in ((x+y, c+d+(a+b)*t), (x*y, (c+a*t)*(d+b*t)),
                                          (x.square(), (c+a*t)**2)):
                    self.assertLessEqual(expression.bound.lo, exact)
                    self.assertGreaterEqual(expression.bound.hi, exact)

    def test_caps_preserve_product(self):
        x = Affine(0, {0: 1}).cap(Interval(0, 1))
        y = x * x - x
        for j in range(101):
            t = F(j, 100)
            self.assertLessEqual(y.bound.lo, t*t-t)
            self.assertGreaterEqual(y.bound.hi, t*t-t)

    def test_empty_intersection(self):
        with self.assertRaises(EmptyDomain):
            intersect(Interval(0, 1), Interval(2, 3))


