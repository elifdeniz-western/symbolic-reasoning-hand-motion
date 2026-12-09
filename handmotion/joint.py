"""Check whether one joint's ROM classification is stable under uncertainty."""

from certification.input_builders import make_rom_input
from certification.records import proof_record


def certify_joint(
    pose: dict,
    joint: str,
    movement: str = "fe",
    *,
    radius_mm: str = "0.25",
    edge_tolerance_mm: str = "1",
    rom_deg: tuple | None = None,
    max_nodes: int = 31,
    precision_bits: int = 80,
) -> dict:
    """Return a complete certificate record, including unresolved outcomes.

    joint: e.g. "index_mcp"; movement: "fe" or supported "aa".
    radius_mm: maximum Euclidean displacement of EACH landmark, in millimetres.
    edge_tolerance_mm: allowed segment-length change, in millimetres.
    rom_deg: optional (lower, upper) limits; otherwise use configured limits.
    max_nodes: subdivision budget, not a number of random samples.

    Decimal strings keep settings explicit, e.g. radius_mm="0.25". A larger
    budget may resolve a difficult case, but success is not guaranteed.
    """
    # Step 1: freeze the ordinary input as an exact-valued mathematical task.
    task = make_rom_input(
        pose,
        joint,
        movement,
        radius=radius_mm,
        edge_tolerance=edge_tolerance_mm,
        rom=rom_deg,
    )

    # Step 2: bound the nonlinear calculations and check complete tree coverage.
    return proof_record(task, "ROM", max_nodes, precision_bits, "balanced")
