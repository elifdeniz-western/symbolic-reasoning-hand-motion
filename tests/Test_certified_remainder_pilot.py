"""Regression checks for the rigorous index-MCP pilot.

Exact basis, perturbation-radius, and covariance comparisons use Fractions.
The source NumPy angles at nominal and sampled poses are corroboration only:
neither these finite tests nor floating-point SVD establish the certificate.
"""

from copy import deepcopy
from fractions import Fraction
from random import Random
import unittest
from unittest.mock import patch

import numpy as np
import z3

from hand_kinematics import Angle_calculation as angle
from validation.remainder import Certified_remainder_pilot as pilot


def rational_sphere_delta(rng, radius):
    """Stereographic parametrization gives an exactly radius-length vector."""
    u = Fraction(rng.randrange(-31, 32), 17)
    v = Fraction(rng.randrange(-31, 32), 19)
    denominator = 1 + u * u + v * v
    return [radius * 2 * u / denominator,
            radius * 2 * v / denominator,
            radius * (1 - u * u - v * v) / denominator]


class CertifiedRemainderPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.radius = Fraction(1, 4)
        cls.inputs = pilot.make_inputs(cls.radius, 96)
        cls.result = pilot.evaluate(cls.inputs, 10000)
        cls.points = [[Fraction(value) for value in row]
                      for row in cls.inputs["points_exact"]]
        cls.basis = [[Fraction(value) for value in row]
                     for row in cls.inputs["basis_exact"]]
        cls.coefficients = [[Fraction(value) for value in row]
                            for row in cls.inputs["affine_coefficients_exact"]]
        cls.intercept = Fraction(cls.inputs["affine_intercept_exact"])
        rng = Random(20261027)
        cls.perturbations = [
            [rational_sphere_delta(rng, cls.radius) for _ in range(21)]
            for _ in range(30)
        ]

    def assertRecordContains(self, record, value):
        self.assertLessEqual(Fraction(record["lower_exact"]), value)
        self.assertLessEqual(value, Fraction(record["upper_exact"]))

    def test_reference_basis_is_exactly_orthogonal(self):
        pilot.check_basis(self.basis)
        # Compute the column dot products directly, independently of the
        # pilot's matrix multiplication helper.
        for j in range(3):
            for k in range(3):
                inner = sum(self.basis[i][j] * self.basis[i][k] for i in range(3))
                self.assertEqual(inner, Fraction(int(j == k)))

    def test_invalid_basis_is_rejected(self):
        bad = deepcopy(self.basis)
        bad[0][0] += Fraction(1, 100)
        with self.assertRaisesRegex(pilot.NotCertified, "exactly orthogonal"):
            pilot.check_basis(bad)
        inputs = deepcopy(self.inputs)
        inputs["basis_exact"] = [[pilot.fraction_text(v) for v in row] for row in bad]
        result = pilot.evaluate(inputs, 10000)
        self.assertEqual(result["status"], "NOT_CERTIFIED")
        self.assertIn("orthogonal", result["failure_reason"])

    def test_default_certificate_and_independent_smt_recheck(self):
        self.assertEqual(self.result["status"], "CERTIFIED_LOCAL_ROM_ROBUSTNESS")
        self.assertEqual(self.result["stage"], "complete")
        self.assertEqual(self.result["outer_query"]["status"], "UNSAT")
        self.assertTrue(self.result["direct_angle_range_excludes_reversal"])
        self.assertGreater(Fraction(self.result["certified_remainder_deg"]), 0)
        independent_solver = z3.Solver()
        independent_solver.set(timeout=10000)
        independent_solver.add(z3.parse_smt2_string(self.result["outer_query"]["smt2"]))
        self.assertEqual(independent_solver.check(), z3.unsat)

    def test_replay_needs_no_numerical_eigensolver(self):
        with patch.object(np.linalg, "svd", side_effect=AssertionError("Unexpected SVD during replay")):
            replayed = pilot.evaluate(deepcopy(self.inputs), 10000)
        self.assertEqual(replayed["status"], self.result["status"])
        self.assertEqual(replayed["palm_certificate"], self.result["palm_certificate"])
        self.assertEqual(replayed["geometry_certificate"], self.result["geometry_certificate"])
        self.assertEqual(replayed["certified_remainder_deg"], self.result["certified_remainder_deg"])
        self.assertEqual(replayed["outer_query"]["status"], "UNSAT")

    def test_exact_covariance_for_rational_sphere_perturbations(self):
        bounds = self.result["palm_certificate"]["covariance_in_reference_basis"]
        for delta in self.perturbations:
            for row in delta:
                self.assertEqual(sum(value * value for value in row), self.radius**2)
            # Recompute the perturbed centered covariance from scratch, rather
            # than substituting into the pilot's covariance error formula.
            palm = [[self.points[i][j] + delta[i][j] for j in range(3)]
                    for i in pilot.PALM]
            centre = [sum(point[j] for point in palm) / len(palm) for j in range(3)]
            coordinates = [
                [sum((point[k] - centre[k]) * self.basis[k][j] for k in range(3))
                 for j in range(3)]
                for point in palm
            ]
            for j in range(3):
                for k in range(3):
                    covariance_entry = sum(point[j] * point[k] for point in coordinates)
                    self.assertRecordContains(bounds[j][k], covariance_entry)

    def test_source_angles_corroborate_bounds_at_nominal_and_sphere_samples(self):
        zero = [[Fraction(0) for _ in range(3)] for _ in range(21)]
        for delta in [zero, *self.perturbations]:
            perturbed = np.array([[float(self.points[i][j] + delta[i][j])
                                   for j in range(3)] for i in range(21)])
            value = angle.calculate_raw_angles(perturbed, self.inputs["handedness"])[pilot.KEY]
            self.assertIsNotNone(value)
            value = Fraction.from_float(float(value))
            self.assertRecordContains(self.result["geometry_certificate"]["angle_range_deg"], value)
            affine = self.intercept + sum(
                self.coefficients[i][j] * delta[i][j]
                for i in range(21) for j in range(3)
            )
            self.assertRecordContains(self.result["affine_range_deg"], affine)
            self.assertRecordContains(self.result["real_residual_range_deg"], value - affine)
            self.assertLessEqual(abs(value - affine), Fraction(self.result["certified_remainder_deg"]))
            source_normal = angle.palm_frame(perturbed, self.inputs["handedness"])[0]
            for record, component in zip(self.result["palm_certificate"]["normal_components"],
                                         source_normal):
                self.assertRecordContains(record, Fraction.from_float(float(component)))

    def test_reversed_normal_basis_orientation_fails_conservatively(self):
        inputs = deepcopy(self.inputs)
        basis = [[(-value if j == 0 else value) for j, value in enumerate(row)]
                 for row in self.basis]
        pilot.check_basis(basis)
        inputs["basis_exact"] = [[pilot.fraction_text(v) for v in row] for row in basis]
        result = pilot.evaluate(inputs, 10000)
        self.assertEqual(result["status"], "NOT_CERTIFIED")
        self.assertEqual(result["stage"], "angle_geometry")
        self.assertIn("orientation", result["failure_reason"])
        self.assertNotIn("outer_query", result)

    def test_degenerate_palm_fails_conservatively(self):
        inputs = deepcopy(self.inputs)
        for i in pilot.PALM:
            inputs["points_exact"][i] = deepcopy(inputs["points_exact"][0])
        result = pilot.evaluate(inputs, 10000)
        self.assertEqual(result["status"], "NOT_CERTIFIED")
        self.assertIn("eigenvalue", result["failure_reason"])
        self.assertNotIn("outer_query", result)

    def test_large_unproved_radius_fails_conservatively(self):
        inputs = deepcopy(self.inputs)
        inputs["radius_mm"] = "10/1"
        result = pilot.evaluate(inputs, 10000)
        self.assertEqual(result["status"], "NOT_CERTIFIED")
        self.assertIn("failure_reason", result)
        self.assertNotIn("outer_query", result)


if __name__ == "__main__":
    unittest.main()
