"""Bound simultaneous violations and check a neutral-to-target activation.

Run: python -m examples.shared_certificates
Optional: --output-dir results/another-shared-run
Each calculation uses shared landmarks within a pose. Neutral and target
landmarks may vary independently of each other in the paired calculation.
"""

import argparse
from pathlib import Path
from handmotion import (
    certify_activation, certify_whole_hand, load_pose,
    print_certificate_summary, save_certificate, verify_certificate,
)
from project_paths import ROOT

WHOLE_HAND_POSE = ROOT / "examples" / "representative.json"
NEUTRAL_POSE = ROOT / "examples" / "paired" / "N.json"
TARGET_POSE = ROOT / "examples" / "paired" / "I.json"
WHOLE_HAND_RADIUS_MM = "0.5"
PAIRED_RADIUS_MM = "0.25"
MAX_NODES = 31


def save_and_check(record, path):
    print_certificate_summary(record)
    save_certificate(record, path)
    verification = verify_certificate(path)
    print(f"Exact replay passed: {verification['exact_replay_passed']}")
    print(f"Saved: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/shared-example"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    pose = load_pose(WHOLE_HAND_POSE)
    whole_hand = certify_whole_hand(
        pose, radius_mm=WHOLE_HAND_RADIUS_MM, upper_bound=3, max_nodes=MAX_NODES,
    )
    save_and_check(whole_hand, args.output_dir / "whole_hand.json")

    neutral = load_pose(NEUTRAL_POSE)
    target = load_pose(TARGET_POSE)
    activation = certify_activation(
        neutral, target, finger="I",
        radius_mm=PAIRED_RADIUS_MM, threshold_deg=5.0, max_nodes=MAX_NODES,
    )
    save_and_check(activation, args.output_dir / "activation.json")


if __name__ == "__main__":
    main()
