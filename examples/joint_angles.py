"""Read a pose and display its nominal joint angles.

Run: python -m examples.joint_angles
Change POSE_FILE below to use another pose with the same landmark convention.
This example does not check stability under landmark uncertainty.
"""

from handmotion import calculate_angles, load_pose
from project_paths import ROOT

POSE_FILE = ROOT / "examples" / "representative.json"


def main():
    pose = load_pose(POSE_FILE)
    angles = calculate_angles(pose)

    for row in angles:
        value = row["angle_deg"]
        display = "not observable" if value is None else f"{value:.2f} degrees"
        print(f"{row['joint']:12s} {row['movement']:2s}: {display:22s} {row['status']}")


if __name__ == "__main__":
    main()
