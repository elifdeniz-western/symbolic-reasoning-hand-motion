"""Save, verify and explain results without confusing different evidence types."""

from pathlib import Path
from certification.json_files import load, save
from certification.records import replay


def save_certificate(record: dict, path: str | Path) -> None:
    """Save a complete record to a NEW JSON file; do not discard exact inputs."""
    save(path, record)


def verify_certificate(path: str | Path) -> dict:
    """Load a saved record and check its source version, tree and enclosures.

    A successful replay of an unresolved record still means UNRESOLVED.
    """
    return replay(load(path))


def print_certificate_summary(record: dict) -> None:
    """Display a short explanation of an already-generated record.

    Display is not verification. Use verify_certificate on a saved file when
    checking its validity; never infer validity from a printed status alone.
    """
    result = record["result"]
    task = record["inputs"]
    print(f"Status: {result['status']}")
    print(f"Subdivision nodes: {result['nodes_visited']} / {result['max_nodes']}")

    if record["kind"] == "ROM":
        print(f"Joint: {task['joint']} ({task['movement']})")
        print(f"Per-landmark radius: {task['radius_mm']} mm")
    elif task["kind"] == "WHOLE_HAND":
        print(f"Requested upper bound: {task['upper_bound']} simultaneous violations")
        proved_bound = result["certified_whole_hand_upper"]
        if proved_bound is None:
            print("No nonlinear whole-hand upper bound was established.")
        else:
            print(f"Certified upper bound: {proved_bound} simultaneous violations")
            print("This does not establish that the upper bound is attainable.")
        print(f"Per-landmark radius: {task['inputs'][0][0]['radius_mm']} mm")
    else:
        property_settings = task["property"]
        print(f"Score: {property_settings['kind']} ({property_settings['finger']})")
        print(f"Threshold: {property_settings['threshold']} degrees (strict > for the positive class)")
        print(f"Per-landmark radius in each pose: {task['inputs'][0][0]['radius_mm']} mm")

    if result["status"] == "CERTIFIED":
        print("The requested property holds throughout the stated model region.")
    else:
        print("The requested property remains unresolved within this computation budget.")
        print("This is not evidence of a classification reversal.")
