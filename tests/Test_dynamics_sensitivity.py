"""Regression tests for the separate dynamics sensitivity experiment."""

import math
import unittest

from analyses.dynamics import Dynamics_sensitivity as study
from analyses.neutral_to_target import Neutral_target_activation_final as bridge


class ProtocolTests(unittest.TestCase):
    def test_independent_parameter_grid(self):
        cases = study.make_cases()
        grid = [c for c in cases if c["group"] == "parameter_grid"]
        self.assertEqual(len(grid), 25)
        self.assertEqual(len(cases), 28)
        k_sets = [{c["k"] for c in grid if c["damping"] == mu}
                  for mu in study.DAMPING_VALUES]
        self.assertTrue(all(values == k_sets[0] for values in k_sets))
        initial_angles = [bridge.closed_form_theta(0, c["inertia"], c["damping"], c["k"]) for c in grid]
        self.assertGreater(max(initial_angles), min(initial_angles) * 10)

    def test_common_window_and_alteration_time(self):
        case = study.make_cases()[0]
        for fps in study.FPS_VALUES:
            dt, samples, index = study.sample_trajectory(case, fps)
            self.assertAlmostEqual((len(samples) - 1) * dt, .10)
            self.assertAlmostEqual(index * dt, .05)
            self.assertGreater(index, 0)
            self.assertLess(index, len(samples) - 1)

    def test_original_sampling_preserved(self):
        for case in study.make_cases()[-3:]:
            for fps in study.FPS_VALUES:
                dt, samples, index = study.sample_trajectory(case, fps)
                self.assertEqual(len(samples), max(5, int(round(.075 * fps)) + 1))
                self.assertEqual(index, len(samples) // 2)
                self.assertAlmostEqual(math.degrees(samples[0]), 10)

    def test_amplitude_grid_includes_original_control_and_smaller_values(self):
        self.assertEqual(len(study.AMPLITUDES_DEG), 28)
        self.assertEqual(list(study.AMPLITUDES_DEG), sorted(set(study.AMPLITUDES_DEG)))
        self.assertEqual(study.AMPLITUDES_DEG[0], 1e-9)
        self.assertEqual(study.AMPLITUDES_DEG[-1], 1.0)
        self.assertIn(.01, study.AMPLITUDES_DEG)


class EvidenceTests(unittest.TestCase):
    @staticmethod
    def series(statuses):
        return [{"amplitude_deg": 10.0**i, "z3_status": status} for i, status in enumerate(statuses)]

    def test_unknown_is_not_acceptance_or_rejection(self):
        result = study.transition_summary(self.series(["SAT", "UNKNOWN", "UNSAT"]))
        self.assertEqual(result["unknown_controls"], 1)
        self.assertEqual(result["smallest_tested_rejected_deg"], 100)
        self.assertEqual(result["largest_accepted_below_first_rejection_deg"], 1)

    def test_no_rejection_has_no_invented_threshold(self):
        result = study.transition_summary(self.series(["SAT", "SAT", "UNKNOWN"]))
        self.assertIsNone(result["smallest_tested_rejected_deg"])
        self.assertFalse(result["rejected_at_grid_minimum"])

    def test_left_censoring_and_nonmonotonicity_are_visible(self):
        result = study.transition_summary(self.series(["UNSAT", "SAT", "UNSAT"]))
        self.assertTrue(result["rejected_at_grid_minimum"])
        self.assertTrue(result["acceptance_after_rejection"])


class SolverTests(unittest.TestCase):
    def test_original_reference_residuals(self):
        expected = {"P1": (3.694e-6, 9.681e-7, 2.448e-7, 6.154e-8),
                    "P2": (9.567e-7, 2.464e-7, 6.203e-8, 1.556e-8),
                    "P3": (1.252e-5, 3.360e-6, 8.543e-7, 2.154e-7)}
        for case in study.make_cases()[-3:]:
            for fps, reported in zip(study.FPS_VALUES, expected[case["case"]]):
                dt, samples, _ = study.sample_trajectory(case, fps)
                allowance = bridge.truncation_bound(dt, case["inertia"], case["damping"], case["k"])
                row = study.evaluate_samples(samples, dt, case, allowance)
                self.assertTrue(math.isclose(row["max_residual"], reported, rel_tol=5e-4))
                self.assertEqual(row["z3_status"], "SAT")
                self.assertFalse(row["solver_audit_mismatch"])

    def test_single_sample_controls_both_signs(self):
        case = study.make_cases()[-3]
        for fps in study.FPS_VALUES:
            dt, original, index = study.sample_trajectory(case, fps)
            allowance = bridge.truncation_bound(dt, case["inertia"], case["damping"], case["k"])
            for sign in (-1, 1):
                altered = list(original)
                altered[index] += math.radians(sign)
                self.assertEqual(sum(a != b for a, b in zip(original, altered)), 1)
                row = study.evaluate_samples(altered, dt, case, allowance)
                self.assertEqual(row["z3_status"], "UNSAT")
                self.assertFalse(row["solver_audit_mismatch"])

    def test_exact_rational_audit_agrees_near_rejection_transition(self):
        case = study.make_cases()[12]
        dt, samples, index = study.sample_trajectory(case, 120)
        allowance = bridge.truncation_bound(dt, case["inertia"], case["damping"], case["k"])
        observed = set()
        for magnitude in study.AMPLITUDES_DEG:
            altered = list(samples)
            altered[index] += math.radians(magnitude)
            row = study.evaluate_samples(altered, dt, case, allowance)
            self.assertFalse(row["solver_audit_mismatch"])
            observed.add(row["z3_status"])
        self.assertEqual(observed, {"SAT", "UNSAT"})


if __name__ == "__main__":
    unittest.main()
