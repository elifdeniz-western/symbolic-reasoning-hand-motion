"""Try to certify one joint's ROM classification under bounded uncertainty.

Run: python -m examples.joint_certificate
Optional: --output-dir results/another-joint-run
The output directory must be new, so earlier results cannot be overwritten.
"""

import argparse
from pathlib import Path
from handmotion import (
    certify_joint, load_pose, print_certificate_summary,
    save_certificate, verify_certificate,
)
from project_paths import ROOT

# Settings to change for another calculation. Lengths are in millimetres.
POSE_FILE = ROOT / "examples" / "representative.json"
JOINT = "index_mcp"
MOVEMENT = "fe"  # fe = flexion/extension; aa = abduction/adduction
RADIUS_MM = "0.25"
EDGE_TOLERANCE_MM = "1"
MAX_NODES = 31  # Subdivision budget, not the number of random samples.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/joint-example"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    pose = load_pose(POSE_FILE)
    record = certify_joint(
        pose, JOINT, MOVEMENT,
        radius_mm=RADIUS_MM,
        edge_tolerance_mm=EDGE_TOLERANCE_MM,
        max_nodes=MAX_NODES,
    )
    print_certificate_summary(record)

    # Keep the full record, including exact inputs and source-version hashes.
    output = args.output_dir / "joint.json"
    save_certificate(record, output)
    verification = verify_certificate(output)
    print(f"Exact replay passed: {verification['exact_replay_passed']}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
