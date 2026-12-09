"""Load and validate ordinary landmark data, before any angle calculation."""

from pathlib import Path
from certification.json_files import load
from certification.input_validation import validate_pose


def load_pose(path: str | Path) -> dict:
    """Return a pose with 21 finite 3D points and explicit handedness.

    JSON keys:
        points_mm: 21 lists of [x, y, z], measured in millimetres.
        handedness: "left" or "right".

    Validation catches missing coordinates, invalid values and unknown handedness.
    It does not establish that the sensor measurements are accurate.
    """
    pose = load(path)
    if not isinstance(pose, dict):
        raise ValueError("A pose must be a JSON object")
    if "points_mm" not in pose or "handedness" not in pose:
        raise ValueError("A pose requires points_mm and handedness")
    validate_pose(pose)
    return pose
