"""Focused tests for decomposition, original-pipeline reuse and witness rejection."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from validation.activation_cancellation import Activation_cancellation_audit as audit


class CancellationAuditTests(unittest.TestCase):
    def test_opposing_changes_cross_threshold(self):
        result = audit.decompose({"mcp": 10., "pip": 5., "dip": -12.}, 5.)
        self.assertEqual([result[k] for k in ("flexion_deg", "extension_deg", "signed_activation_deg", "excursion_deg")], [15., 12., 3., 27.])
        self.assertTrue(result["cancellation_crosses_threshold"])

    def test_extension_alone_is_not_cancellation(self):
        result = audit.decompose({"mcp": -10., "pip": -2.}, 5.)
        self.assertFalse(result["opposing_changes"])
        self.assertFalse(result["cancellation_crosses_threshold"])
        self.assertEqual(result["excursion_deg"], 12.)

    def test_strict_threshold(self):
        result = audit.decompose({"mcp": 6., "pip": -1.}, 5.)
        self.assertFalse(result["above_threshold"])
        self.assertEqual(result["signed_margin_deg"], 0.)

    def test_missing_joint_does_not_become_zero(self):
        result = audit.decompose({"mcp": 10., "dip": float("nan")}, 5.)
        self.assertFalse(result["observable"])
        self.assertIsNone(result["signed_activation_deg"])
        self.assertIsNone(result["flexion_deg"])
        self.assertEqual(result["missing_joints"], "dip")

    def test_original_nominal_metrics(self):
        original = audit.original
        with patch.object(original, "analyze_pose", side_effect=AssertionError("Must not calibrate")):
            for code in original.FINGER_ORDER:
                n = original.POSES["N"].points
                t = original.POSES[code].points
                row, _ = audit.evaluate(code, n, t, "nominal")
                if row["observable"]:
                    self.assertEqual(row["signed_activation_deg"], original.directional_changes(n, t)[code])
                    self.assertEqual(row["excursion_deg"], original.excursion_changes(n, t)[code])
                    self.assertTrue(row["above_threshold"])
                    self.assertFalse(row["cancellation_crosses_threshold"])
                else:
                    self.assertEqual(code, "L")

    def test_circular_difference(self):
        self.assertEqual(audit.original.circular_difference(-179., 179.), 2.)

    def witness_input(self):
        original = audit.original
        row, _ = audit.evaluate("I", original.POSES["N"].points, original.POSES["I"].points, "nominal")
        record = {"pose_target": "I", "finger": "I", "nominal_state": True,
                  "threshold_deg": 5., "admissible_radius_mm": 2.,
                  "neutral_delta": np.zeros((21, 3)).tolist(),
                  "target_delta": np.zeros((21, 3)).tolist(),
                  "exact_change_deg": row["signed_activation_deg"]}
        return record, {"I": row}

    def test_zero_displacement_is_not_a_witness(self):
        record, nominal = self.witness_input()
        with self.assertRaisesRegex(ValueError, "revalidation"):
            audit.validate_record(record, nominal)

    def test_invalid_witness_inputs(self):
        for key, value in (("threshold_deg", float("nan")), ("admissible_radius_mm", 3.),
                           ("nominal_state", False), ("target_delta", [[0.]*3])):
            record, nominal = self.witness_input()
            record[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.validate_record(record, nominal)

    def test_incompatible_registry_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "registry.json"
            path.write_text(json.dumps({"metadata": {}, "witnesses": []}))
            with self.assertRaisesRegex(RuntimeError, "stale"):
                audit.original._load_witness_registry(path)


if __name__ == "__main__":
    unittest.main()
