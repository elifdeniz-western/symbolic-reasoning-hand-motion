"""Small regression tests for ROM_limit_sensitivity.py (no dataset run)."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import z3

from hand_kinematics import Angle_calculation as angle
from validation.rom_limits import ROM_limit_sensitivity as rom


class IntervalTests(unittest.TestCase):
    def test_defaults_keep_baseline_and_isolate_symmetry(self):
        intervals = rom.make_intervals()
        self.assertEqual(len(intervals), 6)
        self.assertEqual((intervals[0]["lower_deg"], intervals[0]["upper_deg"]), (-5, 5))
        for interval in intervals[-2:]:
            self.assertEqual(interval["upper_deg"] - interval["lower_deg"], 10)
            self.assertNotEqual(interval["upper_deg"], -interval["lower_deg"])

    def test_custom_bounds_do_not_change_original_rom(self):
        original = copy.deepcopy(angle.ROM_MAXIMA)
        intervals = rom.make_intervals([("custom", -3, 9)])
        self.assertEqual(intervals[1]["upper_deg"], 9)
        self.assertEqual(angle.ROM_MAXIMA, original)
        self.assertEqual(angle.rom_interval(*rom.KEY), (-5, 5))

    def test_invalid_intervals_fail(self):
        for item in [("a", 5, 5), ("a", 5, -5), ("a", float("nan"), 5),
                     ("a", -180, 5), ("baseline", -5, 5), ("../a", -5, 5)]:
            with self.subTest(item=item), self.assertRaises(ValueError):
                rom.make_intervals([item])

    def test_endpoints_are_inside(self):
        self.assertTrue(rom.within_rom(-5, -5, 5))
        self.assertTrue(rom.within_rom(5, -5, 5))
        self.assertFalse(rom.within_rom(5 + 1e-9, -5, 5))

    def test_new_bounds_change_query_direction(self):
        self.assertEqual(rom.reversal_question(6, -5, 5), "VALID_REALIZATION_EXISTS")
        self.assertEqual(rom.reversal_question(6, -2.5, 7.5), "VIOLATION_EXISTS")


class EvidenceTests(unittest.TestCase):
    def test_unsat_requires_supported_empirical_model(self):
        self.assertEqual(rom.classify_evidence("UNSAT", True, False, False), rom.ROBUST)
        self.assertEqual(rom.classify_evidence("UNSAT", False, False, False), rom.INCONCLUSIVE)

    def test_sat_or_unknown_alone_never_means_reversal(self):
        self.assertEqual(rom.classify_evidence("SAT", True, False, False), rom.INCONCLUSIVE)
        self.assertEqual(rom.classify_evidence("UNKNOWN", True, False, False), rom.UNKNOWN)

    def test_same_radius_contradiction_and_larger_witness_differ(self):
        self.assertEqual(rom.classify_evidence("UNSAT", True, True, True), rom.ALARM)
        self.assertEqual(rom.classify_evidence("UNSAT", True, False, True), rom.WITNESS)

    def test_reversal_does_not_invalidate_remainder(self):
        phase = {"summary": {"unobservable_or_nonfinite_evaluations": 0,
                             "ball_allowance_exceeded": False,
                             "validated_classification_reversal": True}}
        self.assertTrue(rom.phase_supports_remainder(phase, validation=True))
        phase["summary"]["ball_allowance_exceeded"] = True
        self.assertFalse(rom.phase_supports_remainder(phase, validation=True))


class NonlinearAndSolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        points = np.asarray(angle.POSE_242499_2324["points"])
        nominal = angle.calculate_raw_angles(points, "right")[rom.KEY]
        gradient = angle.numerical_angle_jacobian(points, "right", [rom.KEY], .01)[rom.KEY]
        cls.model = {"input_points_mm": points.tolist(), "nominal_angle_deg": nominal,
                     "gradient": gradient.tolist(), "handedness": "right",
                     "radius_mm": .5, "allowance_deg": .5}

    def test_zero_displacement_reproduces_original_angle(self):
        candidate = rom.evaluate_candidate(self.model, np.zeros((21, 3)), "test", 2., 1.)
        self.assertEqual(candidate["angle_deg"], self.model["nominal_angle_deg"])
        self.assertTrue(candidate["geometrically_admissible"])
        self.assertTrue(candidate["within_local_ball"])
        self.assertFalse(candidate["local_model_issue"])

    def test_radii_and_exact_segment_lengths_are_checked(self):
        translated = np.zeros((21, 3))
        translated[:, 0] = 1.
        candidate = rom.evaluate_candidate(self.model, translated, "test", 2., 1.)
        self.assertTrue(candidate["geometrically_admissible"])
        self.assertFalse(candidate["within_local_ball"])
        translated[:, 0] = 3.
        self.assertFalse(rom.evaluate_candidate(self.model, translated, "test", 2., 1.)["geometrically_admissible"])
        stretched = np.zeros((21, 3))
        points = np.asarray(self.model["input_points_mm"])
        direction = points[3] - points[2]
        stretched[3] = 1.5 * direction / np.linalg.norm(direction)
        result = rom.evaluate_candidate(self.model, stretched, "test", 2., 1.)
        self.assertLessEqual(result["radius_mm"], 2.)
        self.assertFalse(result["geometrically_admissible"])

    def test_saved_smt_queries_replay_and_use_asymmetric_limits(self):
        interval = {"name": "asymmetric", "lower_deg": -2.5, "upper_deg": 7.5}
        with tempfile.TemporaryDirectory() as directory:
            records, candidates = rom.query_interval(self.model, interval,
                {"segment_tolerance_mm": 1.}, 3000, Path(directory))
            for label, record in records.items():
                solver = z3.Solver()
                solver.from_file(str(Path(directory) / f"asymmetric_{label}.smt2"))
                self.assertEqual(str(solver.check()).upper(), record["status"])
            script = (Path(directory) / "asymmetric_outer.smt2").read_text()
            theta = f"theta_{rom.KEY[0]}_{rom.KEY[1]}"
            question = rom.reversal_question(self.model["nominal_angle_deg"], -2.5, 7.5)
            self.assertIn(angle._surrogate_predicate(question, theta, -2.5, 7.5, .5), script)


if __name__ == "__main__":
    unittest.main()
