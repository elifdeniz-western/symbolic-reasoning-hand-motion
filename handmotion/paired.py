"""Check activation or co-movement between a neutral and target pose."""

from certification.input_builders import make_paired_input
from certification.records import proof_record


def _certify_score(
    neutral_pose, target_pose, finger, kind, radius_mm, edge_tolerance_mm,
    threshold_deg, max_nodes, precision_bits, strategy,
):
    """Common implementation: build a paired task, then run/check its proof."""
    task = make_paired_input(
        neutral_pose,
        target_pose,
        finger,
        kind,
        radius=radius_mm,
        edge_tolerance=edge_tolerance_mm,
        threshold=threshold_deg,
    )
    return proof_record(task, "EXTENSION", max_nodes, precision_bits, strategy)


def certify_activation(
    neutral_pose: dict,
    target_pose: dict,
    finger: str,
    *,
    radius_mm: str = "0.25",
    edge_tolerance_mm: str = "1",
    threshold_deg: float = 5.0,
    max_nodes: int = 31,
    precision_bits: int = 80,
) -> dict:
    """Check stability of a finger's signed net-flexion threshold classification.

    Finger codes: T=thumb, I=index, M=middle, R=ring, L=little.
    Flexion and extension contributions can cancel in this score. Activation
    describes endpoint kinematics, not muscle activity. The positive class
    requires score > threshold_deg, not score >= threshold_deg.
    """
    return _certify_score(
        neutral_pose, target_pose, finger, "TARGET_ACTIVATION",
        radius_mm, edge_tolerance_mm, threshold_deg,
        max_nodes, precision_bits, "balanced",
    )


def certify_co_movement(
    neutral_pose: dict,
    target_pose: dict,
    finger: str,
    *,
    radius_mm: str = "0.25",
    edge_tolerance_mm: str = "1",
    threshold_deg: float = 5.0,
    max_nodes: int = 31,
    precision_bits: int = 80,
    strategy: str = "balanced",
) -> dict:
    """Check an off-target long finger's absolute-excursion classification.

    Choose I, M, R or L for the finger being assessed. The caller must know
    which finger was intended to move; this function does not infer intent.
    Absolute circular angle changes are summed, so opposing changes do not
    cancel. This endpoint score does not establish temporal coordination.
    strategy="focused" changes split selection, not acceptance conditions.
    """
    if finger not in ("I", "M", "R", "L"):
        raise ValueError("Co-movement classification uses a non-target long finger: I, M, R or L")
    return _certify_score(
        neutral_pose, target_pose, finger, "OFF_TARGET_COMOVEMENT",
        radius_mm, edge_tolerance_mm, threshold_deg,
        max_nodes, precision_bits, strategy,
    )
