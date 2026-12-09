"""Build certificate records and replay them using the recorded computation.

A record combines the exact inputs, result tree, coverage check and source
fingerprints. Saving the result alone would lose the information needed to replay
it. Fingerprints detect code changes; they are not a proof of code correctness.
"""

from datetime import datetime, timezone
import platform

from project_paths import ROOT
from . import api
from .json_files import sha


def source_hashes() -> dict[str, str]:
    """Fingerprint all modules that prepare or check a direct certificate."""
    files = [ROOT / "project_paths.py"]
    source_folders = (
        "certification",
        "hand_kinematics",
        "validation/remainder",
        "analyses/neutral_to_target",
        "handmotion",
    )
    for folder in source_folders:
        files.extend((ROOT / folder).rglob("*.py"))
    return {str(path.relative_to(ROOT)): sha(path) for path in sorted(files)}


def proof_record(
    inputs: dict,
    kind: str,
    max_nodes: int,
    bits: int,
    strategy: str,
) -> dict:
    """Run one task and return all information required to check it later.

    kind is ROM for a single joint, or EXTENSION for a whole-hand/paired task.
    max_nodes limits subdivision work; bits controls interval precision.
    An exhausted budget is UNRESOLVED, not a classification reversal.
    """
    if kind == "ROM":
        result, coverage = api.certify_rom(inputs, max_nodes, bits)
    elif kind == "EXTENSION":
        result, coverage = api.certify_extension(inputs, max_nodes, bits, strategy)
    else:
        raise ValueError("Certificate kind must be ROM or EXTENSION")

    return {
        "schema_version": 1,
        "kind": kind,
        "inputs": inputs,
        "result": result,
        "coverage_check": coverage,
        "strategy": strategy,
        "source_sha256": source_hashes(),
        "python": platform.python_version(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "Exact-real nonlinear model within the recorded region. Trusted "
            "interval implementation; not tracking accuracy or a proof-assistant theorem."
        ),
    }


def replay(record: dict) -> dict:
    """Recompute a record and reject changed code, bounds or coverage checks.

    The exact source version is required. If the code has changed, regenerate
    the certificate or replay it with its matching version; do not edit hashes.
    Replaying an UNRESOLVED record confirms its computation, not robustness.
    """
    if record.get("schema_version") != 1:
        raise ValueError("Unsupported certificate record version")
    if record.get("kind") not in ("ROM", "EXTENSION"):
        raise ValueError("Unsupported certificate record kind")
    if record["source_sha256"] != source_hashes():
        raise ValueError(
            "Source hashes differ; use the exact source version that created the record"
        )

    saved_result = record["result"]
    max_nodes = saved_result["max_nodes"]
    bits = saved_result["bits"]
    if record["kind"] == "ROM":
        rebuilt, coverage = api.certify_rom(record["inputs"], max_nodes, bits)
    else:
        rebuilt, coverage = api.certify_extension(
            record["inputs"], max_nodes, bits, record["strategy"]
        )

    if rebuilt != saved_result or coverage != record["coverage_check"]:
        raise ValueError("Certificate or coverage record failed exact replay")
    return {
        "exact_replay_passed": True,
        "status": rebuilt["status"],
        "coverage_check": coverage,
    }
