"""Compute nominal angles and classify them against configured ROM limits."""

from hand_kinematics import Angle_calculation as geometry
from certification.input_validation import validate_pose


def calculate_angles(pose: dict) -> list[dict]:
    """Return one row for each of the 15 selected joint/movement combinations.

    Each row contains joint, movement, angle_deg, rom_deg and status.
    angle_deg is None if the required angle is not geometrically observable.
    These are nominal classifications: no perturbation search or proof is run.
    """
    points, handedness = validate_pose(pose)
    raw_angles = geometry.calculate_raw_angles(points, handedness)
    rows = []

    for joint, movement in geometry.VERIFIED_DOF_KEYS:
        angle_deg = raw_angles[joint, movement]
        lower_deg, upper_deg = geometry.rom_interval(joint, movement)

        if angle_deg is None:
            status = "UNOBSERVABLE"
        elif lower_deg <= angle_deg <= upper_deg:
            status = "WITHIN ROM"
        else:
            status = "OUTSIDE ROM"

        rows.append({
            "joint": joint,
            "movement": movement,
            "angle_deg": angle_deg,
            "rom_deg": [lower_deg, upper_deg],
            "status": status,
        })

    return rows
