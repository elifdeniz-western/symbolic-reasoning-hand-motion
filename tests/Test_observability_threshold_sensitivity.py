"""Tests for the isolated nominal observability-threshold comparison."""

import math
import unittest
from unittest.mock import patch

import numpy as np
from hand_kinematics import Angle_calculation as original
from validation.observability import Observability_threshold_sensitivity as study


class ThresholdTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = study.isolated_pipeline()
        self.points = original._synthetic_sign_test_hand("right", 30)
        self.pose = {"name": "synthetic", "frame": "test", "hand_id": "test",
                     "handedness": "right", "points": self.points}

    def test_validation_and_baseline(self):
        self.assertEqual(study.validate_thresholds(study.THRESHOLDS), study.THRESHOLDS)
        for values in ((0, .2), (-.1, .2), (float("nan"), .2), (.2, 1.1), (.1, .3)):
            with self.assertRaises(ValueError):
                study.validate_thresholds(values)

    def test_threshold_isolated_from_original_module(self):
        self.pipeline.MIN_IN_PLANE_PROJECTION_RATIO = .30
        self.assertEqual(original.MIN_IN_PLANE_PROJECTION_RATIO, .20)
        self.assertIsNot(self.pipeline.build_angle_rows, original.build_angle_rows)

    def test_baseline_values_and_common_angles(self):
        rows = study.analyze_pose(self.pipeline, self.pose, study.THRESHOLDS)
        self.assertEqual(len(rows), 75)
        self.assertTrue(all(r["common_angle_difference_deg"] == 0 for r in rows))
        self.assertEqual(self.pipeline.MIN_IN_PLANE_PROJECTION_RATIO, .20)
        self.assertEqual(original.MIN_IN_PLANE_PROJECTION_RATIO, .20)
        totals, per_dof = study.summarize(rows, study.THRESHOLDS)
        self.assertEqual(len(per_dof), 75)
        self.assertTrue(all(r["retained"] + r["excluded"] == 15 for r in totals))

    def test_full_ratio_catches_child_hidden_by_default_early_return(self):
        normal, _, _ = original.palm_frame(self.points, "right")
        in_plane = original._unit(original._project(self.points[7] - self.points[6], normal))
        parent = .15 * in_plane + math.sqrt(1 - .15**2) * normal
        self.points[7] = self.points[6] + 23 * parent
        axis = original.hinge_axis(parent, normal)
        child = .05 * normal + math.sqrt(1 - .05**2) * axis
        self.points[8] = self.points[7] + 18 * child
        key = ("index_dip", "fe")
        self.assertAlmostEqual(original.angle_observability_ratio(self.points, "right", key), .15)
        ratio, error = study.full_projection_ratios(self.pipeline, self.points, "right")[key]
        self.assertIsNone(error)
        self.assertAlmostEqual(ratio, .05)
        rows = study.analyze_pose(self.pipeline, self.pose, study.THRESHOLDS)
        self.assertTrue(all(not r["retained"] for r in rows if (r["joint"], r["movement"]) == key))

    def test_projection_threshold_equality_is_included(self):
        normal = np.array([0., 0., 1.])
        parent = np.array([.2, 0., math.sqrt(.96)])
        child = np.array([1., 0., 0.])
        ratio = self.pipeline.in_plane_projection_ratio(parent, normal)
        self.pipeline.MIN_IN_PLANE_PROJECTION_RATIO = ratio
        self.assertIsNotNone(self.pipeline.mcp_abduction_adduction_deg(parent, child, normal))
        self.pipeline.MIN_IN_PLANE_PROJECTION_RATIO = np.nextafter(ratio, math.inf)
        self.assertIsNone(self.pipeline.mcp_abduction_adduction_deg(parent, child, normal))

    def test_degenerate_projection_is_never_promoted(self):
        normal, _, _ = original.palm_frame(self.points, "right")
        child = self.points[8] - self.points[7]
        self.points[7] = self.points[6] + 23 * normal
        self.points[8] = self.points[7] + child
        rows = study.analyze_pose(self.pipeline, self.pose, study.THRESHOLDS)
        self.assertTrue(all(not r["retained"] for r in rows if r["joint"] == "index_dip"))

    def test_isolated_threshold_restored_on_error(self):
        with patch.object(self.pipeline, "build_angle_rows", side_effect=RuntimeError("test")):
            with self.assertRaises(RuntimeError):
                study.analyze_pose(self.pipeline, self.pose, study.THRESHOLDS)
        self.assertEqual(self.pipeline.MIN_IN_PLANE_PROJECTION_RATIO, .20)
        self.assertEqual(original.MIN_IN_PLANE_PROJECTION_RATIO, .20)


if __name__ == "__main__":
    unittest.main()
