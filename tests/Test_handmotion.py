"""Regression checks for the small public interface and result explanations."""

import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

import handmotion
from certification import api
from certification.records import proof_record
from hand_kinematics import Angle_calculation as angle
from project_paths import ROOT


class HandmotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pose = handmotion.load_pose(ROOT / "examples/representative.json")
        cls.neutral = handmotion.load_pose(ROOT / "examples/paired/N.json")
        cls.target = handmotion.load_pose(ROOT / "examples/paired/I.json")
        cls.joint_record = handmotion.certify_joint(cls.pose, "index_mcp", max_nodes=1)

    def test_angle_rows_match_original_calculation(self):
        points, handedness = api.validate_pose(self.pose)
        expected = angle.calculate_raw_angles(points, handedness)
        rows = handmotion.calculate_angles(self.pose)
        self.assertEqual(len(rows), 15)
        for row in rows:
            key = row["joint"], row["movement"]
            self.assertEqual(row["angle_deg"], expected[key])
            self.assertEqual(row["rom_deg"], list(angle.rom_interval(*key)))

    def test_unobservable_angle_is_not_zero(self):
        pose = handmotion.load_pose(ROOT / "examples/paired/L.json")
        rows = handmotion.calculate_angles(pose)
        unavailable = [row for row in rows if row["status"] == "UNOBSERVABLE"]
        self.assertTrue(unavailable)
        self.assertTrue(all(row["angle_deg"] is None for row in unavailable))

    def test_joint_result_matches_lower_level_api(self):
        inputs = api.make_rom_input(self.pose, "index_mcp", "fe", "0.25")
        result, coverage = api.certify_rom(inputs, max_nodes=1)
        self.assertEqual(self.joint_record["inputs"], inputs)
        self.assertEqual(self.joint_record["result"], result)
        self.assertEqual(self.joint_record["coverage_check"], coverage)
        self.assertEqual(result["status"], "CERTIFIED")

    def test_activation_result_matches_lower_level_api(self):
        record = handmotion.certify_activation(self.neutral, self.target, "I", max_nodes=1)
        task = api.make_paired_input(self.neutral, self.target, "I", "TARGET_ACTIVATION", "0.25")
        result, coverage = api.certify_extension(task, max_nodes=1)
        self.assertEqual(record["inputs"], task)
        self.assertEqual(record["result"], result)
        self.assertEqual(record["coverage_check"], coverage)
        self.assertEqual(result["status"], "CERTIFIED")

    def test_whole_hand_result_matches_lower_level_api(self):
        record = handmotion.certify_whole_hand(self.pose, max_nodes=1)
        task = api.make_whole_hand_input(self.pose, "0.5", "1", 3)
        result, coverage = api.certify_extension(task, max_nodes=1)
        self.assertEqual(record["inputs"], task)
        self.assertEqual(record["result"], result)
        self.assertEqual(record["coverage_check"], coverage)

    def test_co_movement_matches_lower_level_api(self):
        target = handmotion.load_pose(ROOT / "examples/paired/T.json")
        record = handmotion.certify_co_movement(self.neutral, target, "I", max_nodes=1)
        task = api.make_paired_input(self.neutral, target, "I", "OFF_TARGET_COMOVEMENT", "0.25")
        result, coverage = api.certify_extension(task, max_nodes=1)
        self.assertEqual(record["inputs"], task)
        self.assertEqual(record["result"], result)
        self.assertEqual(record["coverage_check"], coverage)

    def test_thumb_co_movement_not_classified(self):
        with self.assertRaises(ValueError):
            handmotion.certify_co_movement(self.neutral, self.target, "T")

    def test_invalid_pose_files(self):
        invalid = [[], {}, {"points_mm": [[0, 0, 0]], "handedness": "right"}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pose.json"
            for value in invalid:
                path.write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    handmotion.load_pose(path)

    def test_new_interface_preserves_budget_checks(self):
        with self.assertRaises(ValueError):
            handmotion.certify_joint(self.pose, "index_mcp", max_nodes=0)
        with self.assertRaises(ValueError):
            handmotion.certify_joint(self.pose, "index_mcp", precision_bits=16)

    def test_save_replay_and_output_preservation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "joint.json"
            handmotion.save_certificate(self.joint_record, path)
            self.assertTrue(handmotion.verify_certificate(path)["exact_replay_passed"])
            with self.assertRaises(FileExistsError):
                handmotion.save_certificate(self.joint_record, path)
            record = json.loads(path.read_text())
            record["source_sha256"] = {}
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                handmotion.verify_certificate(path)

    def test_source_hashes_cover_public_interface(self):
        self.assertIn("handmotion/joint.py", self.joint_record["source_sha256"])

    def test_unknown_record_kind_rejected(self):
        with self.assertRaises(ValueError):
            proof_record({}, "TYPO", 1, 80, "balanced")

    def test_printing_does_not_claim_unresolved_is_certified(self):
        record = copy.deepcopy(self.joint_record)
        record["result"]["status"] = "UNRESOLVED"
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            handmotion.print_certificate_summary(record)
        self.assertIn("remains unresolved", stream.getvalue())
        self.assertIn("not evidence of a classification reversal", stream.getvalue())
        self.assertNotIn("property holds throughout", stream.getvalue())

    def test_summary_distinguishes_weaker_whole_hand_bound(self):
        # Display-only fixture: a requested bound can be unresolved while a
        # different, weaker upper bound has been certified.
        record = {
            "kind": "EXTENSION",
            "inputs": {
                "kind": "WHOLE_HAND", "upper_bound": 3,
                "inputs": [[{"radius_mm": "1/2"}]],
            },
            "result": {
                "status": "UNRESOLVED", "nodes_visited": 1, "max_nodes": 1,
                "certified_whole_hand_upper": 4,
            },
        }
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            handmotion.print_certificate_summary(record)
        self.assertIn("Certified upper bound: 4", stream.getvalue())
        self.assertIn("remains unresolved", stream.getvalue())
        self.assertIn("does not establish", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
