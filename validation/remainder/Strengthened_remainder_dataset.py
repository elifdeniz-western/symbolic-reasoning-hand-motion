"""Reassess all saved outer-UNSAT cases using the frozen pilot procedure.

Run:
    python -m validation.remainder.Strengthened_remainder_dataset
Resume an interrupted run:
    python -m validation.remainder.Strengthened_remainder_dataset --resume /path/to/run

The scientific settings are read from the completed two-case pilot protocol.
No calibration, validation, or search-effort parameters can be tuned here.
Each case's allowance is frozen before three independent validation searches.
Original data, code, cached witnesses, and published results are not changed.
This produces revised empirical evidence, not mathematically certified bounds.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

# Prevent numerical libraries from starting extra thread pools in each worker.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
from hand_kinematics import Angle_calculation as angle
from validation.remainder import Empirical_remainder_audit as audit
from validation.remainder import Strengthened_remainder_pilot as pilot

from project_paths import ROOT, DATA_DIR, source_path, source_matches
DEFAULT_PILOT = None
WITNESS = "VALIDATED CLASSIFICATION REVERSAL"
ROBUST = "LOCALLY ROBUST (EMPIRICAL)"
INCONCLUSIVE = "INCONCLUSIVE"


def digest_object(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save_json(path, value):
    """Atomic checkpoint replacement within the new run directory only."""
    temporary = path.with_name(path.name + ".partial")
    audit.write_json(temporary, value)
    temporary.replace(path)


def case_id(row):
    return f"{row['pose']}__{row['joint']}__{row['movement']}"


def revised_category(original_category, found_witness, supported, outer_status):
    # A new local audit must never erase an existing nonlinear witness.
    if original_category == WITNESS or found_witness:
        return WITNESS
    if supported and outer_status == "UNSAT":
        return ROBUST
    return INCONCLUSIVE


def checked_phase(path, context_hash, factory):
    if path.exists():
        record = json.loads(path.read_text())
        if record.get("context_sha256") != context_hash:
            raise ValueError(f"Incompatible checkpoint: {path}")
        return record["result"]
    result = factory()
    save_json(path, {"context_sha256": context_hash, "result": result})
    return result


def process_case(job):
    """One independent worker. All writes stay in its own case directory."""
    original, pose, known, settings, frozen_args, protocol_hash, run_directory = job
    identifier = case_id(original)
    output = Path(run_directory) / "cases" / identifier
    output.mkdir(parents=True, exist_ok=True)
    context_hash = digest_object({"protocol": protocol_hash, "case": identifier})
    args = SimpleNamespace(**frozen_args)
    try:
        points = angle.validate_points(np.asarray(pose["points"], dtype=float))
        key = original["joint"], original["movement"]
        nominal = {(r.joint, r.movement): r.angle_deg
                   for r in angle.build_angle_rows(points, pose["handedness"])}[key]
        if nominal is None or abs(nominal - original["nominal_angle_deg"]) > 1e-9:
            raise ValueError("Nominal angle does not reproduce original result.")
        gradient = angle.numerical_angle_jacobian(points, pose["handedness"], [key], settings["fd_step_mm"])[key]
        old_allowance = float(original["empirical_remainder_deg"])
        old_max = (old_allowance - settings["remainder_floor_deg"]) / settings["remainder_safety_factor"]
        if old_max < -1e-10:
            raise ValueError("Invalid original empirical allowance.")
        data = {
            "summary": {"case_id": identifier, "handedness": pose["handedness"],
                        "radius_mm": original["selected_local_radius_mm"]},
            "input_points_mm": points.tolist(), "frozen_gradient": gradient.tolist(),
            "frozen_nominal_angle_deg": nominal,
            "validated_candidates": known.get("validated_candidates", {}),
        }
        if known:
            if not np.array_equal(np.asarray(known["input_points_mm"]), points):
                raise ValueError("Known audit points do not match the dataset input.")
            if not np.allclose(known["frozen_gradient"], gradient, rtol=0, atol=1e-10):
                raise ValueError("Known audit Jacobian does not reproduce.")
        calibration = checked_phase(output / "calibration.json", context_hash, lambda:
            pilot.run_search(data, settings, old_allowance, args.calibration_seed,
                             args.calibration_samples, args, True))
        maximum = max(0.0, old_max, calibration["summary"]["max_ball_residual_deg"])
        allowance = settings["remainder_safety_factor"] * maximum + settings["remainder_floor_deg"]

        frozen_path = output / "frozen_model.json"
        frozen = {
            "context_sha256": context_hash, "case_id": identifier,
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
            "original_allowance_deg": old_allowance, "strengthened_allowance_deg": allowance,
            "calibration_max_deg": maximum, "radius_mm": original["selected_local_radius_mm"],
            "handedness": pose["handedness"], "input_points_mm": points.tolist(),
            "nominal_angle_deg": nominal, "gradient": gradient.tolist(),
            "calibration_sha256": audit.file_hash(output / "calibration.json"),
            "validation_seeds": args.validation_seeds,
        }
        if frozen_path.exists():
            existing = json.loads(frozen_path.read_text())
            for name in frozen:
                if name != "frozen_at_utc" and existing.get(name) != frozen[name]:
                    raise ValueError(f"Frozen model checkpoint mismatch: {name}")
        else:
            save_json(frozen_path, frozen)
        frozen_hash = audit.file_hash(frozen_path)
        query = checked_phase(output / "outer_query.json", frozen_hash, lambda:
            pilot.query_outer(data, settings, allowance, args.timeout_ms))

        validations = []
        for index, seed in enumerate(args.validation_seeds, 1):
            phase_hash = digest_object({"model_sha256": frozen_hash, "seed": seed})
            validation = checked_phase(output / f"validation_{index}.json", phase_hash, lambda seed=seed:
                pilot.run_search(data, settings, allowance, seed, args.validation_samples, args, False))
            if validation["summary"]["known_audit_points_included"]:
                raise ValueError("Validation must not reuse known audit seeds.")
            if validation["summary"]["allowance_tested_deg"] != allowance:
                raise ValueError("Validation used a different allowance.")
            validations.append(validation["summary"])
            if audit.file_hash(frozen_path) != frozen_hash:
                raise ValueError("Frozen allowance was changed during validation.")

        c = calibration["summary"]
        found_witness = c["validated_classification_reversal"] or any(v["validated_classification_reversal"] for v in validations)
        calibration_supported = not c["unobservable_or_nonfinite_evaluations"]
        validation_failed = any(v["ball_allowance_exceeded"] or v["unobservable_or_nonfinite_evaluations"]
                                or v["validated_classification_reversal"] for v in validations)
        supported = calibration_supported and not found_witness and not validation_failed
        category = revised_category(original["verification_category"], found_witness, supported, query["outer_z3"])
        new_ball_max = max(v["max_ball_residual_deg"] for v in validations)
        new_admissible_max = max(v["max_admissible_residual_deg"] for v in validations)
        row = {
            "case_id": identifier, "pose": original["pose"], "dof": original["dof"],
            "handedness": pose["handedness"], "nominal_status": original["nominal_status"],
            "radius_mm": original["selected_local_radius_mm"],
            "original_final_evidence": original["verification_category"], "revised_final_evidence": category,
            "original_allowance_deg": old_allowance, "strengthened_allowance_deg": allowance,
            "calibration_max_deg": maximum, "max_validation_ball_error_deg": new_ball_max,
            "max_validation_admissible_error_deg": new_admissible_max,
            "original_allowance_exceeded_in_ball": max(c["max_ball_residual_deg"], new_ball_max) > old_allowance + args.exceedance_tolerance_deg,
            "original_allowance_exceeded_admissibly": max(c["max_admissible_residual_deg"], new_admissible_max) > old_allowance + args.exceedance_tolerance_deg,
            "validation_runs": len(validations),
            "validation_runs_exceeding_allowance": sum(v["ball_allowance_exceeded"] for v in validations),
            "validation_runs_with_admissible_exceedance": sum(v["admissible_allowance_exceeded"] for v in validations),
            "calibration_preserved_sampled_observability": calibration_supported,
            "validation_unobservable_or_nonfinite_evaluations": sum(v["unobservable_or_nonfinite_evaluations"] for v in validations),
            "empirical_checks_supported": supported, "new_local_witness_found": found_witness,
            "strengthened_outer_z3": query["outer_z3"], "reason_unknown": query["reason_unknown"],
            "new_unsat_contradicted_by_local_witness": bool(found_witness and query["outer_z3"] == "UNSAT"),
            "frozen_model_sha256": frozen_hash,
            "known_audit_candidates_used_in_calibration": len(data["validated_candidates"]),
        }
        files = [output / "calibration.json", frozen_path, output / "outer_query.json"]
        files += [output / f"validation_{i}.json" for i in range(1, len(args.validation_seeds) + 1)]
        save_json(output / "completion.json", {"context_sha256": context_hash, "summary": row,
                  "artifact_sha256": {p.name: audit.file_hash(p) for p in files}})
        return {"case_id": identifier, "summary": row}
    except Exception as error:
        result = {"case_id": identifier, "error": repr(error)}
        save_json(output / "last_error.json", result)
        return result


def read_completed(output, identifier, protocol_hash):
    path = output / "cases" / identifier / "completion.json"
    if not path.exists():
        return None
    saved = json.loads(path.read_text())
    expected = digest_object({"protocol": protocol_hash, "case": identifier})
    if saved["context_sha256"] != expected:
        raise ValueError(f"Incompatible completion: {identifier}")
    for filename, digest in saved["artifact_sha256"].items():
        if audit.file_hash(path.parent / filename) != digest:
            raise ValueError(f"Changed checkpoint artifact: {identifier}/{filename}")
    return saved["summary"]


def write_reports(output, originals, selected, completed, errors, elapsed):
    targeted = {case_id(r) for r in selected}
    rows = [completed[k] for k in sorted(completed)]
    audit.write_csv(output / "case_results.csv", rows)
    save_json(output / "errors.json", list(errors.values()))
    combined = []
    for original in originals:
        identifier = case_id(original)
        prior = original["verification_category"]
        if identifier in completed:
            state, revised = "REASSESSED", completed[identifier]["revised_final_evidence"]
        elif identifier in targeted:
            state, revised = ("PROCESSING_ERROR" if identifier in errors else "PENDING"), "NOT_YET_REASSESSED"
        else:
            state, revised = "OUTSIDE_REASSESSMENT_SCOPE_UNCHANGED", prior
        combined.append({"case_id": identifier, "pose": original["pose"], "dof": original["dof"],
                         "nominal_status": original["nominal_status"], "original_evidence": prior,
                         "revised_evidence": revised, "reassessment_state": state})
    audit.write_csv(output / "dataset_evidence.csv", combined)
    prior_counts = Counter(r["original_evidence"] for r in combined)
    revised_counts = Counter(r["revised_evidence"] for r in combined)
    comparison = [{"evidence": category, "original_count": prior_counts[category],
                   "revised_count": revised_counts[category]} for category in sorted(set(prior_counts) | set(revised_counts))]
    audit.write_csv(output / "dataset_comparison.csv", comparison)
    transitions = Counter((r["original_final_evidence"], r["revised_final_evidence"]) for r in rows)
    audit.write_csv(output / "evidence_transitions.csv", [
        {"original_evidence": before, "revised_evidence": after, "count": count}
        for (before, after), count in sorted(transitions.items())])
    summary = {
        "complete": len(completed) == len(selected) and not errors,
        "targeted_outer_unsat_cases": len(selected), "completed_cases": len(completed),
        "remaining_cases": len(selected) - len(completed), "errors": len(errors),
        "elapsed_seconds_this_session": elapsed, "observable_dataset_instances": len(originals),
        "original_dataset_counts": dict(prior_counts), "revised_dataset_counts": dict(revised_counts),
        "strengthened_outer_counts": dict(Counter(r["strengthened_outer_z3"] for r in rows)),
        "original_allowance_exceeded_in_ball": sum(r["original_allowance_exceeded_in_ball"] for r in rows),
        "original_allowance_exceeded_admissibly": sum(r["original_allowance_exceeded_admissibly"] for r in rows),
        "cases_with_independent_allowance_exceedance": sum(r["validation_runs_exceeding_allowance"] > 0 for r in rows),
        "cases_with_independent_admissible_exceedance": sum(r["validation_runs_with_admissible_exceedance"] > 0 for r in rows),
        "cases_with_calibration_observability_issue": sum(not r["calibration_preserved_sampled_observability"] for r in rows),
        "cases_with_validation_observability_issue": sum(r["validation_unobservable_or_nonfinite_evaluations"] > 0 for r in rows),
        "empirical_checks_supported_cases": sum(r["empirical_checks_supported"] for r in rows),
        "new_local_witness_cases": sum(r["new_local_witness_found"] for r in rows),
        "new_unsat_contradicted_cases": sum(r["new_unsat_contradicted_by_local_witness"] for r in rows),
        "original_witness_cases_preserved": sum(r["original_final_evidence"] == WITNESS and r["revised_final_evidence"] == WITNESS for r in rows),
    }
    save_json(output / "summary.json", summary)
    report = ["DATASET REASSESSMENT OF EMPIRICAL LOCAL ROBUSTNESS",
              f"Status: {'COMPLETE' if summary['complete'] else 'INCOMPLETE - do not use as final dataset results'}",
              f"Completed original outer-UNSAT cases: {len(completed)}/{len(selected)}",
              f"Processing errors: {len(errors)}", "", "Original -> revised observable-instance evidence:"]
    report += [f"{r['evidence']}: {r['original_count']} -> {r['revised_count']}" for r in comparison]
    report += ["", f"Original allowances exceeded by admissible perturbations: {summary['original_allowance_exceeded_admissibly']} cases",
               f"Strengthened allowances exceeded in independent ball-domain validation: {summary['cases_with_independent_allowance_exceedance']} cases",
               f"New same-local-radius nonlinear witnesses: {summary['new_local_witness_cases']} cases",
               f"Strengthened outer Z3: {summary['strengthened_outer_counts']}", "",
               "Calibration/search settings were frozen from the pilot before this dataset run.",
               "Failed validation does not trigger allowance enlargement or radius reduction.",
               "Existing validated witnesses are retained; unsupported local exclusions become inconclusive.",
               "Original outer-SAT and not-run cases are outside this reassessment and remain unchanged.",
               "Robustness remains conditional on an empirical remainder model; this is not certification.",
               "Existing inputs and results have not been overwritten.", f"Results: {output.resolve()}"]
    (output / "summary.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "results/analyses/dataset_102")
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/validation/remainder/strengthened_dataset")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= (os.cpu_count() or 1):
        parser.error("Workers must be between 1 and the available CPU count.")
    pilot_protocol = json.loads((args.pilot_dir / "protocol.json").read_text())
    frozen_names = ["calibration_seed", "validation_seeds", "calibration_samples", "validation_samples",
                    "starts", "search_steps", "proposals", "timeout_ms", "exceedance_tolerance_deg"]
    frozen_args = {name: pilot_protocol["arguments"][name] for name in frozen_names}
    for name in ["Angle_calculation.py", "Empirical_remainder_audit.py", "Strengthened_remainder_pilot.py"]:
        if not source_matches(name, pilot_protocol["source_sha256"][name]):
            parser.error(f"Source differs from the frozen pilot: {name}")
    args.seed = frozen_args["calibration_seed"]
    cases, poses, metadata, cache_hashes = audit.read_reference(args)
    if metadata["scientific_settings"] != pilot_protocol["reference_settings"]:
        parser.error("Reference settings differ from the frozen pilot.")
    selected = sorted((r for r in cases if r["outer_z3"] == "UNSAT"), key=case_id)
    originals = [r for path in sorted((args.reference_dir / "cache/per_dof").glob("*.json"))
                 for r in json.loads(path.read_text())["result"]["verification"]]
    if sum(r["outer_z3"] == "UNSAT" for r in originals) != len(selected):
        parser.error("Some original UNSAT cases lack the required saved models.")
    known_paths = sorted((args.audit_dir / "cases").glob("*.json"))
    known = {path.stem: json.loads(path.read_text()) for path in known_paths}
    audit_metadata = json.loads((args.audit_dir / "run_metadata.json").read_text())
    if audit_metadata["dataset_sha256"] != metadata["dataset_sha256"]:
        parser.error("Known audit candidates belong to a different dataset.")
    used = metadata["scientific_settings"]["remainder_seeds"] + metadata["scientific_settings"]["heldout_seeds"]
    used += [metadata["scientific_settings"]["random_seed"], audit_metadata["arguments"]["seed"]]
    seeds = [frozen_args["calibration_seed"]] + frozen_args["validation_seeds"]
    if len(set(seeds)) != len(seeds) or set(seeds) & set(used):
        parser.error("Frozen seeds are not independent of the original calibration/audit seeds.")
    identity = {
        "scientific_protocol": frozen_args, "reference_settings": metadata["scientific_settings"],
        "dataset_sha256": metadata["dataset_sha256"], "reference_cache_sha256": cache_hashes,
        "pilot_protocol_sha256": audit.file_hash(args.pilot_dir / "protocol.json"),
        "known_audit_sha256": {path.name: audit.file_hash(path) for path in known_paths},
        "source_sha256": {name: audit.file_hash(source_path(name)) for name in
                          [Path(__file__).name, "Angle_calculation.py", "102final.py", "Empirical_remainder_audit.py", "Strengthened_remainder_pilot.py"]},
        "case_ids": [case_id(r) for r in selected],
        "rules": "Keep original radius; freeze new allowance before validation; no tuning after failure; preserve witnesses; unsupported robustness becomes inconclusive.",
        "validation_scope": "Both independent volume/boundary sampling and fresh multistart searches, not rigorous certification.",
    }
    protocol_hash = digest_object(identity)
    if args.resume:
        output = args.resume
        saved = json.loads((output / "protocol.json").read_text())
        if saved["protocol_sha256"] != protocol_hash:
            parser.error("Resume refused: scientific settings, inputs, or source files changed.")
    else:
        output = args.output_dir / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        (output / "cases").mkdir(parents=True, exist_ok=False)
        save_json(output / "protocol.json", {"protocol_sha256": protocol_hash, "identity": identity,
                  "created_utc": datetime.now(timezone.utc).isoformat(), "initial_workers": args.workers,
                  "python_version": sys.version, "numpy_version": np.__version__,
                  "z3_version": __import__("z3").get_version_string() if angle.Z3_BACKEND == "z3py" else angle.Z3_BACKEND})
        audit.write_csv(output / "targeted_cases.csv", selected)
    completed, pending, errors = {}, [], {}
    for row in selected:
        identifier = case_id(row)
        cached = read_completed(output, identifier, protocol_hash)
        if cached is not None:
            completed[identifier] = cached
        else:
            pending.append((row, poses[row["pose"]], known.get(identifier, {}), metadata["scientific_settings"],
                            frozen_args, protocol_hash, str(output)))
    started = time.monotonic()
    write_reports(output, originals, selected, completed, errors, 0)
    print(f"Frozen protocol: {len(selected)} original outer-UNSAT cases across {len(poses)} poses.", flush=True)
    print(f"Already completed: {len(completed)}; pending: {len(pending)}; workers: {args.workers}", flush=True)
    print(f"Results: {output.resolve()}", flush=True)
    print(f"Resume with: python -m validation.remainder.Strengthened_remainder_dataset --resume '{output.resolve()}'", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(process_case, job): case_id(job[0]) for job in pending}
        last_report = time.monotonic()
        for future in concurrent.futures.as_completed(futures):
            identifier = futures[future]
            try:
                result = future.result()
            except Exception as error:
                result = {"case_id": identifier, "error": repr(error)}
            if "error" in result:
                errors[identifier] = result
                print(f"ERROR {identifier}: {result['error']}", flush=True)
            else:
                completed[identifier] = result["summary"]
            elapsed = time.monotonic() - started
            if len(completed) % 10 == 0 or time.monotonic() - last_report >= 30 or "error" in result:
                summary = write_reports(output, originals, selected, completed, errors, elapsed)
                print(f"Completed {len(completed)}/{len(selected)}; errors {len(errors)}; independent allowance failures {summary['cases_with_independent_allowance_exceedance']}; elapsed {elapsed:.0f}s", flush=True)
                last_report = time.monotonic()
    summary = write_reports(output, originals, selected, completed, errors, time.monotonic() - started)
    print((output / "summary.txt").read_text(), flush=True)
    return 0 if summary["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
