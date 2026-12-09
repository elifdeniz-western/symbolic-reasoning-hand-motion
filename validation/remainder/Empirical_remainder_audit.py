"""Independent audit of frozen empirical angle remainders.

Run: python -m validation.remainder.Empirical_remainder_audit
Use --help to adjust the deterministic subset, evaluation effort, and timeouts.

The script reads the original 102-pose results, reconstructs their affine
models, and NEVER recalibrates their allowances using the audit observations.
It searches for large residuals using independent samples and multistart
derivative-free local search. It also reruns outer Z3 queries at fixed radii
over a safety-factor/floor grid. SAT is not a validated nonlinear reversal.
Failure to find an exceedance is not a mathematical certificate.

Original code, caches, and results are read-only. Each run has a new folder.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from hand_kinematics import Angle_calculation as angle

from project_paths import ROOT, DATA_DIR, source_path, source_matches


# 1. Provenance checks and deterministic case selection

def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_reference(args):
    spec = importlib.util.spec_from_file_location("audit_dataset_loader", source_path("102final.py"))
    loader = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = loader
    spec.loader.exec_module(loader)
    metadata = json.loads((args.reference_dir / "summary/run_metadata.json").read_text())
    settings = metadata["scientific_settings"]
    if file_hash(source_path("Angle_calculation.py")) != settings["angle_source_sha256"]:
        raise ValueError("Angle source differs from the reference analysis. Audit aborted.")
    poses = loader.load_dataset(args.data_dir, "right", None)
    if loader.dataset_digest(poses) != metadata["dataset_sha256"]:
        raise ValueError("Dataset differs from the reference analysis. Audit aborted.")
    if args.seed in settings["remainder_seeds"] + settings["heldout_seeds"] + [settings["random_seed"]]:
        raise ValueError("Audit seed must differ from the original analysis seeds.")
    pose_by_name = {str(pose["name"]): pose for pose in poses}
    cases, cache_hashes = [], {}
    for path in sorted((args.reference_dir / "cache/per_dof").glob("*.json")):
        saved = json.loads(path.read_text())
        pose = pose_by_name[saved["result"]["pose"]["name"]]
        if saved["settings"] != settings:
            raise ValueError(f"Inconsistent settings in {path.name}")
        if saved["fingerprint"] != loader.pose_fingerprint(pose, settings):
            raise ValueError(f"Cache fingerprint mismatch: {path.name}")
        cache_hashes[path.name] = file_hash(path)
        for row in saved["result"]["verification"]:
            if row["selected_local_radius_mm"] is not None and row["empirical_remainder_deg"] is not None:
                cases.append(dict(row))
    if len(cache_hashes) != len(poses):
        raise ValueError("Reference cache does not cover every dataset pose.")
    if not cases:
        raise ValueError("No frozen local models found.")
    return cases, pose_by_name, metadata, cache_hashes


def select_cases(cases, count):
    """Greedy coverage before any new residual evaluations; deterministic ties.

    Cover DOF, radius, handedness, original evidence category, nominal status,
    and outer status. Prefer outer-UNSAT cases when coverage scores tie.
    This is a targeted audit, NOT a representative prevalence estimate.
    """
    fields = {"dof": 5, "selected_local_radius_mm": 3, "handedness": 2,
              "verification_category": 2, "nominal_status": 1, "outer_z3": 2}
    remaining = sorted(cases, key=lambda r: (r["pose"], r["joint"], r["movement"]))
    selected, seen = [], set()
    while remaining and len(selected) < count:
        def score(row):
            coverage = sum(weight for field, weight in fields.items() if (field, row[field]) not in seen)
            return coverage, row["outer_z3"] == "UNSAT"
        choice = max(range(len(remaining)), key=lambda index: score(remaining[index]))
        row = remaining.pop(choice)
        selected.append(row)
        seen.update((field, row[field]) for field in fields)
    return selected


# 2. Independent residual evaluation with exact geometric checks

def random_displacements(rng, count, radius):
    directions = rng.normal(size=(count, 21, 3))
    directions /= np.maximum(np.linalg.norm(directions, axis=2, keepdims=True), 1e-30)
    magnitudes = np.cbrt(rng.random((count, 21, 1)))
    magnitudes[::2] = 1.0  # Half boundary, half volume samples, as recorded.
    return directions * magnitudes * radius


def clip_to_landmark_balls(deltas, radius):
    lengths = np.linalg.norm(deltas, axis=2, keepdims=True)
    return deltas * np.minimum(1.0, radius / np.maximum(lengths, 1e-30))


class ResidualSearch:
    def __init__(self, points, handedness, key, nominal, gradient, radius, allowance, segment_tolerance, tolerance):
        self.points, self.handedness, self.key = points, handedness, key
        self.nominal, self.gradient = nominal, gradient
        self.radius, self.allowance = radius, allowance
        self.segment_tolerance, self.tolerance = segment_tolerance, tolerance
        self.edges = [(a, b) for _, a, b in angle.GEOMETRY_SEGMENTS]
        self.lengths = np.array([np.linalg.norm(points[b] - points[a]) for a, b in self.edges])
        self.lower, self.upper = angle.rom_interval(*key)
        self.nominal_inside = self.lower <= nominal <= self.upper
        self.stats, self.evidence = [], {}

    def geometry(self, deltas):
        moved = self.points[None, :, :] + deltas
        changes = np.stack([np.linalg.norm(moved[:, b] - moved[:, a], axis=1) - length
                            for (a, b), length in zip(self.edges, self.lengths)], axis=1)
        maximum = np.max(np.abs(changes), axis=1)
        radii = np.max(np.linalg.norm(deltas, axis=2), axis=1)
        valid = (maximum <= self.segment_tolerance + 1e-9) & (radii <= self.radius + 1e-9)
        return valid, maximum, radii

    def contract_to_geometry(self, deltas):
        """Heuristic repair toward nominal pose, followed by exact length checks.

        Repaired search proposals are NOT described as uniform random samples.
        """
        repaired = deltas.copy()
        for _ in range(24):
            valid, _, _ = self.geometry(repaired)
            if valid.all():
                break
            repaired[~valid] *= 0.7
        return repaired

    def evaluate(self, deltas, phase, constrained=False):
        with np.errstate(invalid="ignore", divide="ignore"):
            values = angle._verified_angles_batch(self.points[None, :, :] + deltas, self.handedness)[self.key]
        affine = self.nominal + np.einsum("nij,ij->n", deltas, self.gradient)
        residuals = np.abs((values - affine + 180) % 360 - 180)
        observable = np.isfinite(values) & np.isfinite(residuals)
        valid, _, _ = self.geometry(deltas)
        reversals = observable & valid & (((values >= self.lower) & (values <= self.upper)) != self.nominal_inside)
        exceed = observable & (residuals > self.allowance + self.tolerance)
        self.stats.append({
            "phase": phase, "evaluations": len(deltas),
            "unobservable_or_nonfinite": int((~observable).sum()),
            "geometry_admissible": int(valid.sum()),
            "admissible_unobservable_or_nonfinite": int((valid & ~observable).sum()),
            "batch_allowance_exceedances": int(exceed.sum()),
            "batch_admissible_exceedances": int((valid & exceed).sum()),
        })
        for label, mask in [("worst_ball", observable), ("worst_admissible", observable & valid)]:
            if mask.any():
                index = int(np.argmax(np.where(mask, residuals, -np.inf)))
                previous = self.evidence.get(label)
                if previous is None or residuals[index] > previous["batch_residual_deg"]:
                    self.evidence[label] = {"delta_mm": deltas[index].tolist(), "phase": phase,
                                            "batch_residual_deg": float(residuals[index])}
        for label, mask in [("admissible_reversal", reversals),
                            ("admissible_observability_loss", valid & ~observable)]:
            if mask.any() and label not in self.evidence:
                index = int(np.flatnonzero(mask)[0])
                self.evidence[label] = {"delta_mm": deltas[index].tolist(), "phase": phase}
        return np.where(observable & (valid if constrained else True), residuals, -np.inf)

    def validate_evidence(self):
        """Re-evaluate saved candidates using the original scalar pipeline."""
        for candidate in self.evidence.values():
            delta = np.asarray(candidate["delta_mm"])
            valid, length_change, radius = self.geometry(delta[None])
            try:
                value = angle.calculate_raw_angles(self.points + delta, self.handedness).get(self.key)
            except ValueError as error:
                value = None
                candidate["scalar_geometry_error"] = str(error)
            observable = value is not None and math.isfinite(value)
            residual = None
            if observable:
                affine = self.nominal + float(np.sum(self.gradient * delta))
                residual = abs(angle._circular_difference_deg(float(value), affine))
                if "batch_residual_deg" in candidate and abs(residual - candidate["batch_residual_deg"]) > 1e-7:
                    raise RuntimeError("Scalar and batch residual calculations disagree.")
            candidate.update({
                "scalar_angle_deg": float(value) if observable else None,
                "scalar_residual_deg": residual, "geometrically_admissible": bool(valid[0]),
                "max_segment_change_mm": float(length_change[0]), "radius_mm": float(radius[0]),
                "allowance_exceeded": bool(observable and residual > self.allowance + self.tolerance),
                "classification_reversed": bool(observable and valid[0] and
                    ((self.lower <= value <= self.upper) != self.nominal_inside)),
            })


def multistart_search(search, rng, starts, args, constrained):
    domain = "admissible" if constrained else "ball"
    for start_index, start in enumerate(starts):
        current = start.copy()
        score = search.evaluate(current[None], f"{domain}_start", constrained)[0]
        for iteration in range(args.search_steps):
            step = search.radius * 0.5 * (0.75 ** (iteration // 3))
            proposals = current + random_displacements(rng, args.proposals, step)
            proposals = clip_to_landmark_balls(proposals, search.radius)
            if constrained:
                proposals = search.contract_to_geometry(proposals)
            scores = search.evaluate(proposals, f"{domain}_optimization", constrained)
            best = int(np.argmax(scores))
            if scores[best] > score:
                current, score = proposals[best].copy(), scores[best]


# 3. Fixed-radius outer-Z3 sensitivity (not new final evidence categories)

def sensitivity_queries(case, points, key, nominal, gradient, settings, args):
    radius = float(case["selected_local_radius_mm"])
    baseline_allowance = float(case["empirical_remainder_deg"])
    factor, floor = settings["remainder_safety_factor"], settings["remainder_floor_deg"]
    observed = (baseline_allowance - floor) / factor
    if observed < -1e-10:
        raise ValueError("Saved allowance cannot be reconstructed from the reference settings.")
    observed = max(0.0, observed)
    base, theta, _ = angle.build_shared_solver_smt2(
        points, {key: nominal}, {key: gradient}, radius,
        settings["segment_tolerance_mm"], args.timeout_ms, "outer")
    solver = angle.SharedZ3Solver(base, "frozen_remainder_audit")
    lower, upper = angle.rom_interval(*key)
    inside = lower <= nominal <= upper
    question = "VIOLATION_EXISTS" if inside else "VALID_REALIZATION_EXISTS"
    records = []
    try:
        for safety_factor in sorted(set(args.factors + [factor])):
            for additive_floor in sorted(set(args.floors + [floor])):
                allowance = safety_factor * observed + additive_floor
                baseline = safety_factor == factor and additive_floor == floor
                if baseline:
                    allowance = baseline_allowance
                if inside and 2 * allowance >= upper - lower - 1e-12:
                    status, reason = "NOT_RUN_COLLAPSED", "Allowance spans the ROM interval."
                else:
                    predicate = angle._surrogate_predicate(question, theta[key], lower, upper, allowance)
                    status, _ = solver.check(predicate, [])
                    reason = solver.last_reason_unknown
                records.append({"safety_factor": safety_factor, "floor_deg": additive_floor,
                                "allowance_deg": allowance, "radius_mm": radius,
                                "baseline_setting": baseline, "outer_z3": status,
                                "reason_unknown_or_skip": reason})
    finally:
        solver.close()
    return records, observed


def audit_case(case, pose, settings, args):
    points = angle.validate_points(np.asarray(pose["points"], dtype=float))
    key = case["joint"], case["movement"]
    rows = {(row.joint, row.movement): row for row in angle.build_angle_rows(points, pose["handedness"])}
    nominal = float(rows[key].angle_deg)
    if abs(nominal - case["nominal_angle_deg"]) > 1e-9:
        raise ValueError("Recomputed nominal angle differs from saved result.")
    gradient = angle.numerical_angle_jacobian(points, pose["handedness"], [key], settings["fd_step_mm"])[key]
    search = ResidualSearch(points, pose["handedness"], key, nominal, gradient,
                            float(case["selected_local_radius_mm"]), float(case["empirical_remainder_deg"]),
                            settings["segment_tolerance_mm"], args.exceedance_tolerance_deg)
    case_id = f"{case['pose']}__{key[0]}__{key[1]}"
    case_seed = int.from_bytes(hashlib.sha256(case_id.encode()).digest()[:4], "little")
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, case_seed]))
    samples = random_displacements(rng, args.samples, search.radius)
    scores = search.evaluate(samples, "independent_ball_samples")
    repaired = search.contract_to_geometry(samples)
    repaired_scores = search.evaluate(repaired, "geometry_repaired_samples", True)
    for constrained, candidates, values in [(False, samples, scores), (True, repaired, repaired_scores)]:
        finite = np.flatnonzero(np.isfinite(values))
        order = finite[np.argsort(values[finite])[::-1]]
        starts = [candidates[i] for i in order[:args.starts]]
        if len(starts) < args.starts:
            starts.extend([np.zeros((21, 3))] * (args.starts - len(starts)))
        multistart_search(search, rng, starts, args, constrained)
    search.validate_evidence()
    sensitivities, observed = sensitivity_queries(case, points, key, nominal, gradient, settings, args)
    baseline = next(row["outer_z3"] for row in sensitivities if row["baseline_setting"])
    worst = search.evidence.get("worst_admissible", {})
    ball = search.evidence.get("worst_ball", {})
    reversal = search.evidence.get("admissible_reversal", {}).get("classification_reversed", False)
    loss = search.evidence.get("admissible_observability_loss", {})
    summary = {
        "case_id": case_id, "pose": case["pose"], "dof": case["dof"], "handedness": pose["handedness"],
        "radius_mm": search.radius, "frozen_allowance_deg": search.allowance,
        "reconstructed_calibration_max_deg": observed,
        "original_outer_z3": case["outer_z3"], "baseline_rerun_outer_z3": baseline,
        "original_evidence": case["verification_category"],
        "max_ball_residual_deg": ball.get("scalar_residual_deg"),
        "max_admissible_residual_deg": worst.get("scalar_residual_deg"),
        "ball_allowance_exceeded": ball.get("allowance_exceeded", False),
        "admissible_allowance_exceeded": worst.get("allowance_exceeded", False),
        "admissible_classification_reversal": reversal,
        "same_radius_unsat_contradicted": bool(case["outer_z3"] == "UNSAT" and reversal),
        "admissible_observability_loss": bool(loss and loss["scalar_angle_deg"] is None and loss["geometrically_admissible"]),
    }
    detail = {"summary": summary, "case_seed_component": case_seed, "frozen_gradient": gradient.tolist(),
              "frozen_nominal_angle_deg": nominal, "input_points_mm": points.tolist(),
              "evaluations_by_batch": search.stats, "validated_candidates": search.evidence,
              "sensitivity": sensitivities}
    return summary, detail, [{"case_id": case_id, **row} for row in sensitivities]


# 4. Outputs and command-line entry point

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "results/analyses/dataset_102")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/validation/remainder/empirical_audit")
    parser.add_argument("--cases", type=int, default=24)
    parser.add_argument("--samples", type=int, default=2048, help="Independent boundary/volume samples per selected case.")
    parser.add_argument("--starts", type=int, default=3, help="Optimization starts in each of two domains.")
    parser.add_argument("--search-steps", type=int, default=12)
    parser.add_argument("--proposals", type=int, default=24, help="Candidates evaluated at each optimization step.")
    parser.add_argument("--seed", type=int, default=2026102701)
    parser.add_argument("--timeout-ms", type=int, default=1000, help="Timeout per outer sensitivity query.")
    parser.add_argument("--factors", type=float, nargs="+", default=[1.0, 1.25, 1.5, 2.0])
    parser.add_argument("--floors", type=float, nargs="+", default=[0.0, 0.05, 0.1])
    parser.add_argument("--exceedance-tolerance-deg", type=float, default=1e-7)
    args = parser.parse_args()
    for name in ("cases", "samples", "starts", "search_steps", "proposals", "timeout_ms"):
        if getattr(args, name) < 1:
            parser.error(f"{name} must be positive")
    if args.seed < 0 or any(not math.isfinite(x) or x < 1 for x in args.factors):
        parser.error("Use a nonnegative seed and finite safety factors >= 1.")
    if any(not math.isfinite(x) or x < 0 for x in args.floors + [args.exceedance_tolerance_deg]):
        parser.error("Floors and exceedance tolerance must be finite and nonnegative.")
    began = time.monotonic()
    try:
        candidates, poses, metadata, cache_hashes = read_reference(args)
        selected = select_cases(candidates, args.cases)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        output = args.output_dir / stamp
        (output / "cases").mkdir(parents=True, exist_ok=False)
        write_csv(output / "selected_cases.csv", selected)
        write_json(output / "run_metadata.json", {
            "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "source_sha256": {name: file_hash(source_path(name)) for name in
                              [Path(__file__).name, "Angle_calculation.py", "102final.py"]},
            "dataset_sha256": metadata["dataset_sha256"], "reference_cache_sha256": cache_hashes,
            "reference_settings": metadata["scientific_settings"],
            "numpy_version": np.__version__, "python_version": sys.version,
            "z3_version": __import__("z3").get_version_string() if angle.Z3_BACKEND == "z3py" else angle.Z3_BACKEND,
            "eligible_cases": len(candidates), "selected_cases": len(selected),
            "selection": "Greedy coverage of DOF, radius, hand, evidence, nominal status, outer status; UNSAT tie preference.",
            "radius_policy": "Frozen. Original empirical stability selection does not depend on safety factor or floor.",
            "search_method": "Multistart stochastic hill climbing, not certified global optimization.",
            "certified_bound": False,
        })
        results, sensitivity, errors = [], [], []
        for index, case in enumerate(selected, 1):
            print(f"[{index}/{len(selected)}] {case['pose']} {case['dof']} r={case['selected_local_radius_mm']} mm", flush=True)
            try:
                row, detail, grid = audit_case(case, poses[case["pose"]], metadata["scientific_settings"], args)
                results.append(row)
                sensitivity.extend(grid)
                write_json(output / "cases" / f"{row['case_id']}.json", detail)
                if row["admissible_allowance_exceeded"] or row["same_radius_unsat_contradicted"]:
                    print(f"  REVIEW: allowance exceedance={row['admissible_allowance_exceeded']}, UNSAT contradiction={row['same_radius_unsat_contradicted']}", flush=True)
            except Exception as error:
                errors.append({"pose": case["pose"], "dof": case["dof"], "error": repr(error)})
                print(f"  ERROR: {error}", flush=True)
            write_csv(output / "audit_results.csv", results)
            write_csv(output / "sensitivity_results.csv", sensitivity)
            write_json(output / "errors.json", errors)

        grid_summary = []
        for factor, floor in sorted({(r["safety_factor"], r["floor_deg"]) for r in sensitivity}):
            counts = Counter(r["outer_z3"] for r in sensitivity if r["safety_factor"] == factor and r["floor_deg"] == floor)
            grid_summary.append({"safety_factor": factor, "floor_deg": floor,
                                 **{status: counts[status] for status in ["SAT", "UNSAT", "UNKNOWN", "NOT_RUN_COLLAPSED"]}})
        write_csv(output / "sensitivity_summary.csv", grid_summary)
        summary = {"selected_cases": len(selected), "completed_cases": len(results), "errors": len(errors),
                   "elapsed_seconds": time.monotonic() - began,
                   "original_outer_counts": dict(Counter(r["original_outer_z3"] for r in results)),
                   "baseline_rerun_counts": dict(Counter(r["baseline_rerun_outer_z3"] for r in results)),
                   "definite_baseline_status_mismatches": sum(r["original_outer_z3"] in ("SAT", "UNSAT") and
                       r["baseline_rerun_outer_z3"] in ("SAT", "UNSAT") and
                       r["original_outer_z3"] != r["baseline_rerun_outer_z3"] for r in results),
                   **{field: sum(r[field] for r in results) for field in ["ball_allowance_exceeded",
                      "admissible_allowance_exceeded", "admissible_classification_reversal",
                      "same_radius_unsat_contradicted", "admissible_observability_loss"]}}
        write_json(output / "summary.json", summary)
        report = ["FROZEN EMPIRICAL REMAINDER AUDIT", f"Completed: {len(results)}/{len(selected)} selected pose-DOF cases",
                  f"Ball-domain allowance exceedances: {summary['ball_allowance_exceeded']} cases",
                  f"Geometrically admissible allowance exceedances: {summary['admissible_allowance_exceeded']} cases",
                  f"Validated classification reversals: {summary['admissible_classification_reversal']} cases",
                  f"Same-radius reversals contradicting original outer UNSAT: {summary['same_radius_unsat_contradicted']} cases",
                  f"Admissible observability losses: {summary['admissible_observability_loss']} cases",
                  f"Processing errors: {len(errors)}", "",
                  "Exceedances challenge the allowance, not automatically the ROM classification.",
                  "SAT in the sensitivity grid does not establish a nonlinear reversal.",
                  "Searches provide empirical evidence, not a certified maximum or population frequency.",
                  "Sensitivity queries keep the original radii, nominal angles, and Jacobians fixed.",
                  "Original result files were not modified.", f"Results: {output.resolve()}"]
        (output / "summary.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
        print("\n".join(report))
        return 1 if errors or summary["definite_baseline_status_mismatches"] else 0
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Preflight error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
