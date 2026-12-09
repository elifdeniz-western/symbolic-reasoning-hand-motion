"""Diagnose outer-UNSAT sensitivity for saved admissible remainder exceedances.

Run: python -m validation.remainder.Remainder_allowance_diagnostic

Reads an existing audit, revalidates its saved error examples, and changes ONLY
the angle-error allowance in a reconstructed outer query. Nominal angles,
Jacobians, radii, and geometric constraints remain fixed. Enlarged allowances
are post-hoc diagnostic settings, not independently validated replacements.
No original code, calibration, or result files are modified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from hand_kinematics import Angle_calculation as angle

from project_paths import ROOT, DATA_DIR, source_path, source_matches
DEFAULT_AUDIT = None


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def diagnose(path, metadata, output, args):
    data = json.loads(path.read_text())
    case = data["summary"]
    settings = metadata["reference_settings"]
    key = tuple(case["case_id"].split("__")[1:])
    points = angle.validate_points(np.asarray(data["input_points_mm"], dtype=float))
    gradient = np.asarray(data["frozen_gradient"], dtype=float)
    nominal = float(data["frozen_nominal_angle_deg"])
    radius = float(case["radius_mm"])
    original_allowance = float(case["frozen_allowance_deg"])
    segment_tolerance = float(settings["segment_tolerance_mm"])
    lower, upper = angle.rom_interval(*key)
    question = "VIOLATION_EXISTS" if lower <= nominal <= upper else "VALID_REALIZATION_EXISTS"

    recomputed = {(r.joint, r.movement): r.angle_deg
                  for r in angle.build_angle_rows(points, case["handedness"])}[key]
    if recomputed is None or abs(recomputed - nominal) > 1e-9:
        raise ValueError("Nominal angle does not reproduce the saved model.")
    recomputed_gradient = angle.numerical_angle_jacobian(
        points, case["handedness"], [key], settings["fd_step_mm"])[key]
    if not np.allclose(gradient, recomputed_gradient, rtol=0, atol=1e-10):
        raise ValueError("Jacobian does not reproduce the saved model.")

    # Recheck the admissible perturbation against the original scalar code.
    candidate = data["validated_candidates"]["worst_admissible"]
    delta = np.asarray(candidate["delta_mm"], dtype=float)
    value = angle._exact_angle_if_valid(points, case["handedness"], key, delta, radius, segment_tolerance)
    if value is None:
        raise ValueError("Saved exceedance is not a valid observable perturbation.")
    residual = abs(angle._circular_difference_deg(value, nominal + float(np.sum(gradient * delta))))
    if abs(residual - candidate["scalar_residual_deg"]) > 1e-9 or residual <= original_allowance + 1e-7:
        raise ValueError("Saved allowance exceedance did not reproduce.")

    base, theta, _ = angle.build_shared_solver_smt2(
        points, {key: nominal}, {key: gradient}, radius, segment_tolerance, args.timeout_ms, "outer")
    (output / f"{case['case_id']}_base.smt2").write_text(base + "\n", encoding="utf-8")
    solver = angle.SharedZ3Solver(base, case["case_id"])
    queries = []

    def query(label, allowance):
        predicate = angle._surrogate_predicate(question, theta[key], lower, upper, float(allowance))
        status, _ = solver.check(predicate, [])
        queries.append({"case_id": case["case_id"], "label": label,
                        "allowance_deg": allowance, "outer_z3": status,
                        "reason_unknown": solver.last_reason_unknown, "predicate_smt2": predicate})
        return status

    try:
        # These illustrative enlargements reuse audit errors and are NOT a new calibration.
        ball_error = float(case["max_ball_residual_deg"])
        settings_to_test = [
            ("original", original_allowance),
            ("admissible_audit_error_plus_0.05_deg", residual + 0.05),
            ("ball_audit_error_plus_0.05_deg", ball_error + 0.05),
            ("reference_safety_margin_on_ball_audit_error",
             settings["remainder_safety_factor"] * ball_error + settings["remainder_floor_deg"]),
            ("double_original_allowance", 2 * original_allowance),
        ]
        tested = [{"setting": label, "allowance_deg": allowance, "outer_z3": query(label, allowance)}
                  for label, allowance in settings_to_test]
        if tested[0]["outer_z3"] != "UNSAT":
            raise RuntimeError(f"Baseline UNSAT did not reproduce: {tested[0]['outer_z3']}")

        # Increasing the allowance weakens the exclusion query monotonically.
        # Report only an actual UNSAT/SAT bracket. UNKNOWN never updates it.
        low, high = original_allowance, None
        probe = max(2 * low, 1.0)
        search_status = "NO_SAT_BRACKET"
        for _ in range(16):
            status = query("expand_transition_search", probe)
            if status == "SAT":
                high = probe
                break
            if status == "UNKNOWN":
                search_status = "UNKNOWN_DURING_EXPANSION"
                break
            low = probe
            if probe >= 360:
                break
            probe = min(360.0, 2 * probe)
        if high is not None:
            search_status = "BRACKETED"
            for _ in range(24):
                if high - low <= args.bracket_width_deg:
                    break
                midpoint = (low + high) / 2
                status = query("bisect_transition", midpoint)
                if status == "UNKNOWN":
                    search_status = "BRACKETED_WITH_UNKNOWN"
                    break
                if status == "UNSAT":
                    low = midpoint
                else:
                    high = midpoint
        result = {
            "case_id": case["case_id"], "dof": case["dof"], "pose": case["pose"],
            "radius_mm": radius, "original_final_evidence": case["original_evidence"],
            "original_allowance_deg": original_allowance, "validated_admissible_error_deg": residual,
            "admissible_exceedance_reverses_classification": angle._confirmed(question, value, lower, upper),
            "largest_ball_error_found_deg": ball_error, "diagnostic_settings": tested,
            "transition_search": search_status, "unsat_endpoint_deg": low,
            "sat_endpoint_deg": high, "bracket_width_deg": None if high is None else high - low,
            "unsat_endpoint_divided_by_original_allowance": low / original_allowance,
            "unsat_endpoint_divided_by_admissible_audit_error": low / residual,
            "certified_nonlinear_robustness": False,
        }
        write_json(output / f"{case['case_id']}.json", result)
        return result, queries
    finally:
        solver.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/validation/remainder/allowance_diagnostic")
    parser.add_argument("--timeout-ms", type=int, default=3000)
    parser.add_argument("--bracket-width-deg", type=float, default=0.001)
    args = parser.parse_args()
    if args.timeout_ms <= 0 or not math.isfinite(args.bracket_width_deg) or args.bracket_width_deg <= 0:
        parser.error("Timeout and bracket width must be finite and positive.")
    metadata = json.loads((args.audit_dir / "run_metadata.json").read_text())
    if sha256(source_path("Angle_calculation.py")) != metadata["source_sha256"]["Angle_calculation.py"]:
        parser.error("Angle source differs from the audited implementation.")
    paths = [path for path in sorted((args.audit_dir / "cases").glob("*.json"))
             if json.loads(path.read_text())["summary"]["admissible_allowance_exceeded"]
             and json.loads(path.read_text())["summary"]["original_outer_z3"] == "UNSAT"]
    if not paths:
        parser.error("No admissible remainder exceedances with original outer UNSAT found.")
    output = args.output_dir / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run_metadata.json", {
        "audit_directory": str(args.audit_dir.resolve()), "input_sha256": {p.name: sha256(p) for p in paths},
        "source_sha256": {name: sha256(source_path(name)) for name in [Path(__file__).name, "Angle_calculation.py"]},
        "timeout_ms": args.timeout_ms, "requested_bracket_width_deg": args.bracket_width_deg,
        "post_hoc_diagnostic_only": True,
    })
    results, all_queries, errors = [], [], []
    for path in paths:
        print(f"Diagnosing {path.stem}...", flush=True)
        try:
            result, queries = diagnose(path, metadata, output, args)
            results.append(result)
            all_queries.extend(queries)
        except Exception as error:
            errors.append({"case": path.stem, "error": repr(error)})
    write_json(output / "errors.json", errors)
    write_csv(output / "queries.csv", all_queries)
    write_csv(output / "tested_allowances.csv", [
        {"case_id": result["case_id"], "radius_mm": result["radius_mm"], **row}
        for result in results for row in result["diagnostic_settings"]])
    report = ["ALLOWANCE-DEPENDENCE DIAGNOSTIC", ""]
    for result in results:
        report.extend([
            result["case_id"],
            f"Local radius: {result['radius_mm']} mm",
            f"Original allowance: {result['original_allowance_deg']:.9f} deg",
            f"Validated admissible audit error: {result['validated_admissible_error_deg']:.9f} deg",
            f"Transition bracket: UNSAT at {result['unsat_endpoint_deg']:.9f} deg; SAT at {result['sat_endpoint_deg']} deg",
            f"Search status: {result['transition_search']}", "",
        ])
    report.extend([
        f"Processing errors: {len(errors)}",
        "All results concern the fixed encoded outer model, not a certified nonlinear bound.",
        "Diagnostic allowances reuse the audit findings; they are not independently validated replacements.",
        "An encoded SAT result is not a nonlinear classification-reversal witness.",
        "Original files and results remain unchanged.", f"Results: {output.resolve()}",
    ])
    (output / "summary.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
