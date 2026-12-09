"""Two-case calibration/validation pilot, separate from the main pipeline.

Run: python -m validation.remainder.Strengthened_remainder_pilot

Calibration includes known audit candidates and fresh targeted searches.
The new empirical allowance is then written to disk and frozen BEFORE
independent validation runs. Validation never increases that allowance.
Results remain empirical and apply only to the selected cases and radii.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from hand_kinematics import Angle_calculation as angle
from validation.remainder import Empirical_remainder_audit as audit

from project_paths import ROOT, DATA_DIR, source_path, source_matches
DEFAULT_AUDIT = None


def run_search(data, settings, allowance, seed, samples, args, include_known):
    case = data["summary"]
    points = np.asarray(data["input_points_mm"], dtype=float)
    gradient = np.asarray(data["frozen_gradient"], dtype=float)
    nominal = float(data["frozen_nominal_angle_deg"])
    key = tuple(case["case_id"].split("__")[1:])
    search = audit.ResidualSearch(
        points, case["handedness"], key, nominal, gradient, case["radius_mm"],
        allowance, settings["segment_tolerance_mm"], args.exceedance_tolerance_deg)
    identity = int.from_bytes(hashlib.sha256(case["case_id"].encode()).digest()[:4], "little")
    rng = np.random.default_rng(np.random.SeedSequence([seed, identity]))
    candidates = audit.random_displacements(rng, samples, search.radius)
    scores = search.evaluate(candidates, "fresh_boundary_and_volume_samples")
    repaired = search.contract_to_geometry(candidates)
    repaired_scores = search.evaluate(repaired, "geometry_repaired_search_seeds", True)

    # Known failures belong to calibration only. Never seed validation from them.
    known = []
    if include_known:
        known = [np.asarray(record["delta_mm"], dtype=float)
                 for record in data["validated_candidates"].values()]
        if known:
            search.evaluate(np.stack(known), "known_audit_regression_points")

    for constrained, pool, values in [(False, candidates, scores), (True, repaired, repaired_scores)]:
        finite = np.flatnonzero(np.isfinite(values))
        ranked = finite[np.argsort(values[finite])[::-1]]
        starts = [pool[index].copy() for index in ranked[:args.starts]]
        starts += [np.zeros((21, 3)) for _ in range(args.starts - len(starts))]
        if include_known:
            for point in known:
                if not constrained or search.geometry(point[None])[0][0]:
                    starts.append(point.copy())
        audit.multistart_search(search, rng, starts, args, constrained)

    search.validate_evidence()
    ball = search.evidence.get("worst_ball")
    admissible = search.evidence.get("worst_admissible")
    if ball is None or admissible is None:
        raise RuntimeError("No observable candidates available for assessing the allowance.")
    nonfinite = sum(row["unobservable_or_nonfinite"] for row in search.stats)
    result = {
        "seed": seed, "case_seed_component": identity, "allowance_tested_deg": allowance,
        "fresh_random_samples": samples, "known_audit_points_included": include_known,
        "evaluations_including_repeated_search_points": sum(row["evaluations"] for row in search.stats),
        "max_ball_residual_deg": ball["scalar_residual_deg"],
        "max_admissible_residual_deg": admissible["scalar_residual_deg"],
        "ball_allowance_exceeded": ball["allowance_exceeded"],
        "admissible_allowance_exceeded": admissible["allowance_exceeded"],
        "unobservable_or_nonfinite_evaluations": nonfinite,
        "admissible_unobservable_or_nonfinite_evaluations": sum(
            row["admissible_unobservable_or_nonfinite"] for row in search.stats),
        "validated_classification_reversal": search.evidence.get("admissible_reversal", {}).get("classification_reversed", False),
    }
    return {"summary": result, "validated_candidates": search.evidence, "evaluation_batches": search.stats}


def query_outer(data, settings, allowance, timeout_ms):
    case = data["summary"]
    points = np.asarray(data["input_points_mm"])
    key = tuple(case["case_id"].split("__")[1:])
    nominal = float(data["frozen_nominal_angle_deg"])
    gradient = np.asarray(data["frozen_gradient"])
    base, theta, _ = angle.build_shared_solver_smt2(
        points, {key: nominal}, {key: gradient}, case["radius_mm"],
        settings["segment_tolerance_mm"], timeout_ms, "outer")
    lower, upper = angle.rom_interval(*key)
    question = "VIOLATION_EXISTS" if lower <= nominal <= upper else "VALID_REALIZATION_EXISTS"
    predicate = angle._surrogate_predicate(question, theta[key], lower, upper, allowance)
    solver = angle.SharedZ3Solver(base, "strengthened_remainder_pilot")
    try:
        status, _ = solver.check(predicate, [])
        return {"outer_z3": status, "reason_unknown": solver.last_reason_unknown,
                "allowance_deg": allowance, "base_smt2": base, "predicate_smt2": predicate}
    finally:
        solver.close()


def validate_input(data, settings):
    case = data["summary"]
    points = angle.validate_points(np.asarray(data["input_points_mm"], dtype=float))
    key = tuple(case["case_id"].split("__")[1:])
    rows = {(row.joint, row.movement): row for row in angle.build_angle_rows(points, case["handedness"])}
    if rows[key].angle_deg is None or abs(rows[key].angle_deg - data["frozen_nominal_angle_deg"]) > 1e-9:
        raise ValueError("Saved nominal angle does not reproduce.")
    gradient = angle.numerical_angle_jacobian(points, case["handedness"], [key], settings["fd_step_mm"])[key]
    if not np.allclose(gradient, data["frozen_gradient"], rtol=0, atol=1e-10):
        raise ValueError("Saved Jacobian does not reproduce.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/validation/remainder/strengthened_pilot")
    parser.add_argument("--calibration-seed", type=int, default=2026102801)
    parser.add_argument("--validation-seeds", type=int, nargs="+", default=[2026102802, 2026102803, 2026102804])
    parser.add_argument("--calibration-samples", type=int, default=4096)
    parser.add_argument("--validation-samples", type=int, default=4096)
    parser.add_argument("--starts", type=int, default=4)
    parser.add_argument("--search-steps", type=int, default=24)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--timeout-ms", type=int, default=3000)
    parser.add_argument("--exceedance-tolerance-deg", type=float, default=1e-7)
    args = parser.parse_args()
    for name in ["calibration_samples", "validation_samples", "starts", "search_steps", "proposals", "timeout_ms"]:
        if getattr(args, name) < 1:
            parser.error(f"{name} must be positive")
    if not math.isfinite(args.exceedance_tolerance_deg) or args.exceedance_tolerance_deg < 0:
        parser.error("Exceedance tolerance must be finite and nonnegative.")

    metadata = json.loads((args.audit_dir / "run_metadata.json").read_text())
    settings = metadata["reference_settings"]
    for name in ["Angle_calculation.py", "Empirical_remainder_audit.py"]:
        if not source_matches(name, metadata["source_sha256"][name]):
            parser.error(f"{name} differs from the audited source.")
    old_seeds = set(settings["remainder_seeds"] + settings["heldout_seeds"] +
                    [settings["random_seed"], metadata["arguments"]["seed"]])
    new_seeds = [args.calibration_seed] + args.validation_seeds
    if any(seed < 0 for seed in new_seeds) or len(set(new_seeds)) != len(new_seeds) or set(new_seeds) & old_seeds:
        parser.error("Calibration and validation seeds must be distinct, nonnegative, and unused in the reference/audit runs.")
    inputs = [(path, json.loads(path.read_text())) for path in sorted((args.audit_dir / "cases").glob("*.json"))]
    inputs = [(path, data) for path, data in inputs if data["summary"]["admissible_allowance_exceeded"]
              and data["summary"]["original_outer_z3"] == "UNSAT"]
    if not inputs:
        parser.error("No affected outer-UNSAT cases found.")
    # Fixed protocol is recorded before either calibration or validation starts.
    output = args.output_dir / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output.mkdir(parents=True, exist_ok=False)
    audit.write_json(output / "protocol.json", {
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "source_sha256": {name: audit.file_hash(source_path(name)) for name in
                          [Path(__file__).name, "Angle_calculation.py", "Empirical_remainder_audit.py"]},
        "input_sha256": {path.name: audit.file_hash(path) for path, _ in inputs},
        "case_ids": [data["summary"]["case_id"] for _, data in inputs],
        "reference_settings": settings, "python_version": sys.version, "numpy_version": np.__version__,
        "z3_version": __import__("z3").get_version_string() if angle.Z3_BACKEND == "z3py" else angle.Z3_BACKEND,
        "allowance_rule": "Original safety factor * max(original calibration max, known audit errors, fresh calibration errors) + original floor",
        "validation_policy": "Fresh seeds and fresh optimization starts. No allowance/radius changes after validation.",
        "scope": "Targeted failure-case pilot, not a dataset-wide reevaluation or certified bound.",
    })

    rows, errors = [], []
    for path, data in inputs:
        case = data["summary"]
        case_output = output / case["case_id"]
        case_output.mkdir()
        try:
            validate_input(data, settings)
            print(f"{case['case_id']}: strengthened calibration", flush=True)
            calibration = run_search(data, settings, case["frozen_allowance_deg"],
                                     args.calibration_seed, args.calibration_samples, args, True)
            audit.write_json(case_output / "calibration.json", calibration)
            maximum = max(case["reconstructed_calibration_max_deg"], calibration["summary"]["max_ball_residual_deg"])
            allowance = settings["remainder_safety_factor"] * maximum + settings["remainder_floor_deg"]
            frozen = {
                "case_id": case["case_id"], "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                "radius_mm": case["radius_mm"], "original_allowance_deg": case["frozen_allowance_deg"],
                "strengthened_allowance_deg": allowance, "calibration_max_deg": maximum,
                "safety_factor": settings["remainder_safety_factor"], "floor_deg": settings["remainder_floor_deg"],
                "input_points_mm": data["input_points_mm"], "handedness": case["handedness"],
                "nominal_angle_deg": data["frozen_nominal_angle_deg"], "gradient": data["frozen_gradient"],
                "calibration_sha256": audit.file_hash(case_output / "calibration.json"),
                "validation_seeds": args.validation_seeds,
            }
            frozen_path = case_output / "frozen_model.json"
            audit.write_json(frozen_path, frozen)
            frozen_hash = audit.file_hash(frozen_path)
            query = query_outer(data, settings, allowance, args.timeout_ms)
            audit.write_json(case_output / "outer_query.json", query)

            validations = []
            for index, seed in enumerate(args.validation_seeds, 1):
                print(f"  Independent validation {index}/{len(args.validation_seeds)}", flush=True)
                validation = run_search(data, settings, allowance, seed, args.validation_samples, args, False)
                validation["frozen_model_sha256"] = frozen_hash
                audit.write_json(case_output / f"validation_{index}.json", validation)
                validations.append(validation["summary"])
                if audit.file_hash(frozen_path) != frozen_hash:
                    raise RuntimeError("Frozen model changed during validation.")

            validation_failed = any(v["ball_allowance_exceeded"] or v["unobservable_or_nonfinite_evaluations"]
                                    or v["validated_classification_reversal"] for v in validations)
            calibration_supported = not calibration["summary"]["unobservable_or_nonfinite_evaluations"]
            calibration_reversal = calibration["summary"]["validated_classification_reversal"]
            if not calibration_supported or calibration_reversal or validation_failed:
                outcome = "PILOT_REQUIRES_REVIEW"
            elif query["outer_z3"] == "UNSAT":
                outcome = "EMPIRICAL_CHECKS_PASSED_AND_OUTER_UNSAT"
            else:
                outcome = "EMPIRICAL_CHECKS_PASSED_BUT_NO_OUTER_EXCLUSION"
            row = {
                "case_id": case["case_id"], "original_final_evidence": case["original_evidence"],
                "radius_mm": case["radius_mm"], "original_allowance_deg": case["frozen_allowance_deg"],
                "calibration_max_deg": maximum, "strengthened_allowance_deg": allowance,
                "independent_validation_runs": len(validations),
                "max_validation_ball_error_deg": max(v["max_ball_residual_deg"] for v in validations),
                "max_validation_admissible_error_deg": max(v["max_admissible_residual_deg"] for v in validations),
                "validation_runs_exceeding_allowance": sum(v["ball_allowance_exceeded"] for v in validations),
                "validation_runs_with_admissible_exceedance": sum(v["admissible_allowance_exceeded"] for v in validations),
                "validation_unobservable_or_nonfinite_evaluations": sum(v["unobservable_or_nonfinite_evaluations"] for v in validations),
                "calibration_preserved_sampled_observability": calibration_supported,
                "calibration_found_reversal": calibration_reversal,
                "validation_runs_with_reversal": sum(v["validated_classification_reversal"] for v in validations),
                "strengthened_outer_z3": query["outer_z3"], "outcome": outcome,
                "frozen_model_sha256": frozen_hash,
            }
            rows.append(row)
            audit.write_json(case_output / "summary.json", row)
        except Exception as error:
            errors.append({"case_id": case["case_id"], "error": repr(error)})
            print(f"  ERROR: {error}", flush=True)
        audit.write_csv(output / "pilot_summary.csv", rows)
        audit.write_json(output / "errors.json", errors)

    report = ["STRENGTHENED REMAINDER: TWO-STAGE PILOT", ""]
    for row in rows:
        report.extend([row["case_id"], f"Outcome: {row['outcome']}",
                       f"Original / strengthened allowance: {row['original_allowance_deg']:.9f} / {row['strengthened_allowance_deg']:.9f} deg",
                       f"Largest independent validation error (ball domain): {row['max_validation_ball_error_deg']:.9f} deg",
                       f"Validation runs exceeding allowance: {row['validation_runs_exceeding_allowance']}",
                       f"Outer Z3 with strengthened allowance: {row['strengthened_outer_z3']}", ""])
    report.extend([f"Processing errors: {len(errors)}", "Known failures were used for calibration, not independent validation.",
                   "Each new allowance was frozen before validation and was not adjusted afterward.",
                   "Passing this pilot is empirical support, not a certified nonlinear bound.",
                   "No dataset-wide result counts or original files have been changed.", f"Results: {output.resolve()}"])
    (output / "summary.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
