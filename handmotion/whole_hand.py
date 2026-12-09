"""Bound simultaneous violations under one shared landmark perturbation."""

from certification.input_builders import make_whole_hand_input
from certification.records import proof_record


def certify_whole_hand(
    pose: dict,
    *,
    radius_mm: str = "0.5",
    edge_tolerance_mm: str = "1",
    upper_bound: int = 3,
    max_nodes: int = 31,
    precision_bits: int = 80,
) -> dict:
    """Try to prove that at most upper_bound of the 15 angles violate ROM.

    All joint angles use the SAME perturbed configuration. The upper bound
    does not assert that this many violations can actually occur together.
    Read result.certified_whole_hand_upper separately: sometimes a weaker
    upper bound is proved even when the requested upper_bound is unresolved.
    """
    task = make_whole_hand_input(
        pose,
        radius=radius_mm,
        edge_tolerance=edge_tolerance_mm,
        upper_bound=upper_bound,
    )
    return proof_record(task, "EXTENSION", max_nodes, precision_bits, "balanced")
