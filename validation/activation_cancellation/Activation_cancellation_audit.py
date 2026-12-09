"""Explain signed target activation without changing its definition or running Z3.

Run: .venv/bin/python -m validation.activation_cancellation.Activation_cancellation_audit
Optional: --witness-registry /path/to/neutral_target_validated_witnesses.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from project_paths import ROOT, DATA_DIR, source_path, source_matches
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))
from analyses.neutral_to_target import Neutral_target_activation_final as original


def decompose(changes, threshold):
    """Keep missing aggregates unavailable, rather than summing partial data."""
    missing = [key for key, value in changes.items() if not math.isfinite(value)]
    result = {"missing_joints": ", ".join(missing), "observable": not missing}
    fields = ("flexion_deg", "extension_deg", "signed_activation_deg",
              "excursion_deg", "signed_margin_deg", "above_threshold",
              "opposing_changes", "cancellation_crosses_threshold")
    if missing:
        return {**result, **dict.fromkeys(fields)}
    flexion = sum(max(value, 0.0) for value in changes.values())
    extension = sum(max(-value, 0.0) for value in changes.values())
    # Preserve the original summation order and strict threshold comparison.
    signed = float(sum(changes.values()))
    excursion = float(sum(abs(value) for value in changes.values()))
    if not (math.isclose(signed, flexion - extension, abs_tol=1e-10)
            and math.isclose(excursion, flexion + extension, abs_tol=1e-10)):
        raise ValueError("Inconsistent activation decomposition")
    return {**result, "flexion_deg": flexion, "extension_deg": extension,
            "signed_activation_deg": signed, "excursion_deg": excursion,
            "signed_margin_deg": signed - threshold,
            "above_threshold": original.property_state(signed, threshold),
            "opposing_changes": flexion > 0 and extension > 0,
            "cancellation_crosses_threshold": flexion > threshold and signed <= threshold}


def evaluate(code, neutral_points, target_points, case):
    """Use the original nonlinear angle and circular-difference calculations."""
    changes = original.joint_changes(neutral_points, target_points)[code]
    threshold = original.activation_threshold(code)
    row = {"case": case, "target": original.FINGER_NAMES[code],
           "frame": original.POSES[code].frame_id, "threshold_deg": threshold,
           **decompose(changes, threshold)}
    joints = [{"case": case, "target": row["target"], "joint": key,
               "change_deg": value if math.isfinite(value) else None,
               "observable": math.isfinite(value)} for key, value in changes.items()]
    return row, joints


def validate_record(record, nominal):
    """Recheck stored activation witnesses with the original acceptance routine."""
    code = record.get("pose_target")
    if code not in original.FINGER_ORDER or record.get("finger") != code:
        raise ValueError("Activation witness must refer to its intended finger")
    baseline = nominal[code]
    if not baseline["observable"]:
        raise ValueError("Cannot verify a reversal of an unavailable nominal activation")
    if not isinstance(record.get("nominal_state"), bool):
        raise ValueError("Witness nominal state must be a Boolean")
    if record["nominal_state"] != baseline["above_threshold"]:
        raise ValueError("Witness nominal state does not match the recomputed state")
    threshold = float(record["threshold_deg"])
    if not math.isfinite(threshold) or abs(threshold - baseline["threshold_deg"]) > 1e-12:
        raise ValueError("Witness threshold mismatch")
    radius = float(record.get("admissible_radius_mm", original.FULL_RADIUS_MM))
    if not math.isfinite(radius) or not 0 < radius <= original.FULL_RADIUS_MM:
        raise ValueError("Witness radius outside the original uncertainty model")
    nd = np.asarray(record["neutral_delta"], dtype=float)
    td = np.asarray(record["target_delta"], dtype=float)
    if any(delta.shape != (21, 3) or not np.isfinite(delta).all() for delta in (nd, td)):
        raise ValueError("Witness displacements must be finite 21-by-3 arrays")
    # make_witness needs only the pose field. No Jacobian or calibration is run.
    neutral = original.PoseAnalysis(original.POSES["N"], {}, {}, {})
    target = original.PoseAnalysis(original.POSES[code], {}, {}, {})
    witness = original.make_witness(
        neutral, target, code, "TARGET_ACTIVATION", code,
        baseline["above_threshold"], threshold, nd, td,
        "CANCELLATION_AUDIT_REPLAY", radius)
    if witness is None:
        raise ValueError("Stored witness failed nonlinear or geometric revalidation")
    expected = float(record["exact_change_deg"])
    if not math.isfinite(expected) or abs(expected - witness.exact_change_deg) > 1e-6:
        raise ValueError("Stored witness activation differs from recomputed activation")
    return code, neutral.pose.points + nd, target.pose.points + td, witness


def write_csv(path, rows, fields=None):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def number(value):
    return "--" if value is None else f"{value:.2f}"


def run(args):
    nominal, details = {}, []
    for code in original.FINGER_ORDER:
        row, joints = evaluate(code, original.POSES["N"].points,
                               original.POSES[code].points, "nominal")
        nominal[code] = row
        details.extend(joints)
    witnesses = []
    ignored = 0
    if args.witness_registry is not None:
        # The original loader also rejects incompatible registry metadata.
        for index, record in enumerate(original._load_witness_registry(args.witness_registry)):
            if record.get("property_kind") != "TARGET_ACTIVATION":
                ignored += 1
                continue
            code, npoints, tpoints, witness = validate_record(record, nominal)
            row, joints = evaluate(code, npoints, tpoints, f"witness_{index + 1}")
            row["witness_radius_mm"] = witness.witness_radius_mm
            row["registry_record_index"] = index
            witnesses.append(row)
            details.extend(joints)

    output = args.output_dir / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output.mkdir(parents=True, exist_ok=False)
    rows = list(nominal.values())
    write_csv(output / "nominal_cancellation.csv", rows)
    write_csv(output / "joint_changes.csv", details)
    write_csv(output / "witness_cancellation.csv", witnesses,
              list(rows[0]) + ["witness_radius_mm", "registry_record_index"])
    state = ("not_run_no_registry" if args.witness_registry is None else
             "revalidated" if witnesses else "no_activation_records_in_registry")
    summary = {"nominal": rows, "witnesses": witnesses, "witness_audit_status": state,
               "ignored_nonactivation_records": ignored, "z3_queries_run": 0,
               "nominal_opposing_motion_targets": [r["target"] for r in rows if r["opposing_changes"]],
               "nominal_cancellation_crosses_threshold": sum(bool(r["cancellation_crosses_threshold"]) for r in rows)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    report = ["INTENDED-FINGER ACTIVATION CANCELLATION AUDIT", "",
              "All values are degrees. Extension is reported as a positive magnitude.",
              "Signed activation = flexion - extension. Excursion = flexion + extension.",
              "The original classification uses signed activation strictly greater than 5 degrees.", "",
              "Target     Flexion   Extension   Signed   Excursion   Signed margin to threshold"]
    for row in rows:
        report.append(f"{row['target']:<10} " + "   ".join(number(row[key]) for key in
                      ("flexion_deg", "extension_deg", "signed_activation_deg", "excursion_deg", "signed_margin_deg")))
        if not row["observable"]:
            report.append("  Unavailable required joint(s): " + row["missing_joints"])
    report.extend(["", f"Saved activation witnesses revalidated: {len(witnesses)}",
                   f"Witness audit status: {state}",
                   "A below-threshold signed score does not imply absence of angular movement.",
                   "This audit describes endpoint kinematics, not muscle activation or motion paths.",
                   "It does not establish robustness under landmark uncertainty.",
                   "No Z3 searches or remainder calibration were run."])
    (output / "summary.txt").write_text("\n".join(report) + "\n")
    tex = [r"\begin{table}[t]", r"\centering", r"\caption{Decomposition of intended-finger activation.}",
           r"\label{tab:activation_cancellation}", r"\begin{tabular}{lrrrr}", r"\hline",
           r"Target & Flexion ($^\circ$) & Extension ($^\circ$) & Signed ($^\circ$) & Excursion ($^\circ$) \\", r"\hline"]
    for row in rows:
        tex.append(row["target"] + " & " + " & ".join(number(row[key]) for key in
                   ("flexion_deg", "extension_deg", "signed_activation_deg", "excursion_deg")) + r" \\")
    tex.extend([r"\hline", r"\end{tabular}", r"\end{table}"])
    (output / "nominal_cancellation.tex").write_text("\n".join(tex) + "\n")
    sources = [Path(__file__), source_path("Neutral_target_activation_final.py"), source_path("Angle_calculation.py")]
    if args.witness_registry:
        sources.append(args.witness_registry.resolve())
    metadata = {"python": platform.python_version(), "numpy": np.__version__,
                "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
                "model_settings": original._witness_registry_metadata(),
                "input_poses": {code: pose.points.tolist() for code, pose in original.POSES.items()},
                "witness_registry": str(args.witness_registry) if args.witness_registry else None}
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print("\n".join(report))
    print(f"Results: {output.resolve()}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--witness-registry", type=Path, help="Explicitly selected original witness registry; no automatic reuse")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/validation/activation_cancellation")
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f"Audit failed: {error}\n")


if __name__ == "__main__":
    main()
