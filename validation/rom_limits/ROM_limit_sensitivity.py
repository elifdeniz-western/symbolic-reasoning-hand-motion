"""Paired ROM-limit sensitivity for thumb MCP abduction/adduction.

Run with the workspace Python interpreter:
    .venv/bin/python -m validation.rom_limits.ROM_limit_sensitivity

Only this comparison's timestamped output directory is written. The original
angle pipeline, ROM_MAXIMA, dataset, and published result files are unchanged.
The six default intervals are EXPLORATORY parameter variations, not proposed
clinical limits. Equal-width shifted intervals isolate the effect of symmetry.

We hold each pose's local radius, Jacobian, and strengthened empirical remainder
fixed across intervals. Previously strengthened models are reused after hash
checks. Missing models undergo the SAME frozen calibration/validation protocol.
Z3 queries are rerun with each interval's nominal classification. Nonlinear
candidate searches and checks use the original angle and geometry calculations.
Candidates from all intervals form one shared pool per pose to avoid discarding
a valid reversal simply because another interval's search found it first.

This is a focused threshold-dependence study, not participant-specific ROM
validation, a new population study, or a certified nonlinear robustness proof.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import multiprocessing
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np

from hand_kinematics import Angle_calculation as angle
from validation.remainder import Empirical_remainder_audit as audit
from validation.remainder import Strengthened_remainder_pilot as pilot

from project_paths import ROOT, DATA_DIR, source_path, source_matches
KEY = ("thumb_mcp", "aa")
DEFAULT_STRENGTHENED = None
SOURCE_NAMES = ("ROM_limit_sensitivity.py", "Angle_calculation.py", "102final.py",
                "Empirical_remainder_audit.py", "Strengthened_remainder_pilot.py")
GEOMETRY_TOLERANCE_MM = 1e-7
REMAINDER_TOLERANCE_DEG = 1e-7
WITNESS = "VALIDATED_REVERSAL"
ROBUST = "LOCAL_ROBUSTNESS_EMPIRICAL"
INCONCLUSIVE = "INCONCLUSIVE"
UNKNOWN = "SOLVER_UNKNOWN"
ALARM = "EMPIRICAL_MODEL_CONTRADICTED"


# 1. Explicit comparison intervals and reproducibility checks

def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def make_intervals(custom=None):
    lower, upper = angle.rom_interval(*KEY)
    if (lower, upper) != (-5.0, 5.0):
        raise ValueError("This focused protocol expects the original thumb MCP AA interval [-5, 5].")
    specifications = custom if custom else [
        ("narrower", -2.5, 2.5), ("wider_1", -7.5, 7.5),
        ("wider_2", -10.0, 10.0), ("shift_positive", -2.5, 7.5),
        ("shift_negative", -7.5, 2.5),
    ]
    intervals = [{"name": "baseline", "lower_deg": lower, "upper_deg": upper,
                  "role": "Original configured reference, not individualized ROM"}]
    for name, lo, hi in specifications:
        lo, hi = float(lo), float(hi)
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise ValueError("Interval names must use lowercase letters, digits and underscores.")
        if name in {entry["name"] for entry in intervals}:
            raise ValueError(f"Duplicate interval name: {name}")
        if not (math.isfinite(lo) and math.isfinite(hi) and -180 < lo < hi < 180):
            raise ValueError("Require finite limits with -180 < lower < upper < 180 degrees.")
        intervals.append({"name": name, "lower_deg": lo, "upper_deg": hi,
                          "role": "Exploratory sensitivity setting, not an anatomical recommendation"})
    return intervals


def within_rom(value, lower, upper):
    """The reference model treats both ROM endpoints as inside the interval."""
    return lower <= value <= upper


def reversal_question(nominal, lower, upper):
    return "VIOLATION_EXISTS" if within_rom(nominal, lower, upper) else "VALID_REALIZATION_EXISTS"


def phase_supports_remainder(phase, validation):
    """A reversal is NOT a remainder failure. Only error/observability matters."""
    summary = phase["summary"]
    return (summary["unobservable_or_nonfinite_evaluations"] == 0
            and (not validation or not summary["ball_allowance_exceeded"]))


def load_inputs(args):
    originals, poses, metadata, cache_hashes = audit.read_reference(args)
    source_protocol = json.loads((args.strengthened_dir / "protocol.json").read_text())
    identity = source_protocol["identity"]
    if object_hash(identity) != source_protocol["protocol_sha256"]:
        raise ValueError("Strengthened protocol checksum does not match.")
    if identity["dataset_sha256"] != metadata["dataset_sha256"]:
        raise ValueError("Strengthened models and comparison dataset differ.")
    if identity["reference_settings"] != metadata["scientific_settings"]:
        raise ValueError("Strengthened models use different reference settings.")
    if identity["reference_cache_sha256"] != cache_hashes:
        raise ValueError("Original result cache differs from the strengthened run.")
    for name, digest in identity["source_sha256"].items():
        if not source_matches(name, digest):
            raise ValueError(f"Source changed since the strengthened run: {name}")
    selected = sorted((r for r in originals if (r["joint"], r["movement"]) == KEY),
                      key=lambda row: row["pose"])
    # Do not silently drop unobservable angles or poses lacking a local model.
    if len(selected) != len(poses) or {r["pose"] for r in selected} != set(poses):
        raise ValueError("This protocol requires one observable, locally modeled thumb MCP AA case per pose.")
    if args.max_poses is not None:
        selected = selected[:args.max_poses]
    return selected, poses, metadata, cache_hashes, source_protocol


# 2. One fixed remainder model per pose, before any interval-specific queries

def prepare_model(original, pose, settings, scientific, source_dir, output):
    identifier = f"{original['pose']}__{KEY[0]}__{KEY[1]}"
    points = angle.validate_points(np.asarray(pose["points"], dtype=float))
    handedness = pose["handedness"]
    nominal = angle.calculate_raw_angles(points, handedness)[KEY]
    if nominal is None or abs(nominal - original["nominal_angle_deg"]) > 1e-9:
        raise ValueError("Original nominal angle does not reproduce.")
    gradient = angle.numerical_angle_jacobian(points, handedness, [KEY], settings["fd_step_mm"])[KEY]
    radius = float(original["selected_local_radius_mm"])
    source = Path(source_dir) / "cases" / identifier
    phases = []
    if (source / "completion.json").exists():
        completion = json.loads((source / "completion.json").read_text())
        for name, digest in completion["artifact_sha256"].items():
            if audit.file_hash(source / name) != digest:
                raise ValueError(f"Changed strengthened artifact: {source / name}")
        frozen = json.loads((source / "frozen_model.json").read_text())
        if (frozen["case_id"] != identifier or frozen["handedness"] != handedness
                or frozen["radius_mm"] != radius
                or not np.array_equal(frozen["input_points_mm"], points)
                or abs(frozen["nominal_angle_deg"] - nominal) > 1e-9
                or not np.allclose(frozen["gradient"], gradient, atol=1e-10, rtol=0)):
            raise ValueError("Strengthened model does not reproduce from the input pose.")
        allowance = float(frozen["strengthened_allowance_deg"])
        for name in ["calibration.json"] + [f"validation_{i}.json" for i in range(1, 4)]:
            phase = json.loads((source / name).read_text())["result"]
            phases.append(phase)
            audit.write_json(output / name, phase)
        origin = "REUSED_STRENGTHENED_MODEL"
        provenance = {"completion_sha256": audit.file_hash(source / "completion.json"),
                      "frozen_model_sha256": audit.file_hash(source / "frozen_model.json")}
    else:
        data = {"summary": {"case_id": identifier, "handedness": handedness, "radius_mm": radius},
                "input_points_mm": points.tolist(), "frozen_gradient": gradient.tolist(),
                "frozen_nominal_angle_deg": nominal, "validated_candidates": {}}
        options = SimpleNamespace(**scientific)
        old_allowance = float(original["empirical_remainder_deg"])
        calibration = pilot.run_search(data, settings, old_allowance, options.calibration_seed,
                                       options.calibration_samples, options, True)
        audit.write_json(output / "calibration.json", calibration)
        original_maximum = (old_allowance - settings["remainder_floor_deg"]) / settings["remainder_safety_factor"]
        if original_maximum < -1e-10:
            raise ValueError("Invalid original remainder allowance.")
        maximum = max(0., original_maximum, calibration["summary"]["max_ball_residual_deg"])
        allowance = settings["remainder_safety_factor"] * maximum + settings["remainder_floor_deg"]
        # This file fixes the allowance before the independent validation runs.
        audit.write_json(output / "allowance_frozen_before_validation.json", {
            "allowance_deg": allowance, "calibration_maximum_deg": maximum,
            "radius_mm": radius, "gradient": gradient.tolist(), "nominal_angle_deg": nominal,
            "input_points_mm": points.tolist(), "created_utc": datetime.now(timezone.utc).isoformat(),
            "validation_seeds": options.validation_seeds,
        })
        phases = [calibration]
        for index, seed in enumerate(options.validation_seeds, 1):
            phase = pilot.run_search(data, settings, allowance, seed, options.validation_samples,
                                     options, False)
            phases.append(phase)
            audit.write_json(output / f"validation_{index}.json", phase)
        origin = "NEW_MODEL_SAME_STRENGTHENED_PROTOCOL"
        provenance = {}
    if len(phases) != 4:
        raise ValueError("Expected calibration and three independent validation runs.")
    for phase, seed in zip(phases[1:], scientific["validation_seeds"]):
        if (phase["summary"]["seed"] != seed
                or phase["summary"]["allowance_tested_deg"] != allowance
                or phase["summary"]["known_audit_points_included"]):
            raise ValueError("Invalid independent validation record.")
    supported = all(phase_supports_remainder(phase, index > 0)
                    for index, phase in enumerate(phases))
    model = {"case_id": identifier, "pose": original["pose"], "handedness": handedness,
             "input_points_mm": points.tolist(), "nominal_angle_deg": float(nominal),
             "gradient": gradient.tolist(), "radius_mm": radius, "allowance_deg": allowance,
             "origin": origin, "empirical_validation_supported": supported,
             "source_provenance": provenance}
    audit.write_json(output / "comparison_model.json", model)
    candidates = [(f"remainder_phase_{index}_{label}", np.asarray(candidate["delta_mm"]))
                  for index, phase in enumerate(phases)
                  for label, candidate in phase["validated_candidates"].items()]
    return model, candidates


# 3. New Z3 questions and independent nonlinear/geometry checks

def evaluate_candidate(model, delta, source, full_radius, segment_tolerance):
    points = np.asarray(model["input_points_mm"])
    delta = np.asarray(delta, dtype=float)
    if delta.shape != (21, 3) or not np.isfinite(delta).all():
        raise ValueError("A candidate must be a finite 21-by-3 displacement array.")
    radius = float(np.linalg.norm(delta, axis=1).max())
    length_change = max(abs(change) for change in angle.segment_length_changes(points, delta).values())
    try:
        value = angle.calculate_raw_angles(points + delta, model["handedness"])[KEY]
    except ValueError:
        value = None
    observable = value is not None and math.isfinite(value)
    geometric = radius <= full_radius + GEOMETRY_TOLERANCE_MM and length_change <= segment_tolerance + GEOMETRY_TOLERANCE_MM
    local_ball = radius <= model["radius_mm"] + GEOMETRY_TOLERANCE_MM
    affine = model["nominal_angle_deg"] + float(np.sum(np.asarray(model["gradient"]) * delta))
    residual = abs(angle._circular_difference_deg(value, affine)) if observable else None
    return {"source": source, "delta_mm": delta.tolist(), "angle_deg": value,
            "radius_mm": radius, "max_segment_change_mm": length_change,
            "observable": observable, "geometrically_admissible": geometric,
            "within_local_ball": local_ball, "residual_deg": residual,
            "local_model_issue": bool(local_ball and (not observable or residual > model["allowance_deg"] + REMAINDER_TOLERANCE_DEG))}


def classify_evidence(outer, empirical_supported, local_witness, any_witness):
    if outer == "UNSAT" and local_witness:
        return ALARM
    if any_witness:
        return WITNESS
    if outer == "UNSAT" and empirical_supported:
        return ROBUST
    if outer == "UNKNOWN":
        return UNKNOWN
    return INCONCLUSIVE


def query_interval(model, interval, settings, timeout, output):
    points, gradient = np.asarray(model["input_points_mm"]), np.asarray(model["gradient"])
    nominal, radius, allowance = (model[k] for k in ("nominal_angle_deg", "radius_mm", "allowance_deg"))
    lo, hi = interval["lower_deg"], interval["upper_deg"]
    question = reversal_question(nominal, lo, hi)
    candidates, records = [], {}
    inner_radius = min(radius, angle.maximum_inner_geometry_radius(
        points, settings["segment_tolerance_mm"], radius))
    queries = [("outer", radius, allowance), ("inner", inner_radius, allowance),
               ("inner_raw", inner_radius, 0.)]
    for label, query_radius, margin in queries:
        if label != "outer" and records["outer"]["status"] == "UNSAT":
            continue
        kind = "outer" if label == "outer" else "inner"
        base, theta, names = angle.build_shared_solver_smt2(
            points, {KEY: nominal}, {KEY: gradient}, query_radius,
            settings["segment_tolerance_mm"], timeout, kind)
        predicate = (angle._surrogate_predicate if label == "outer" else angle._witness_predicate)(
            question, theta[KEY], lo, hi, margin)
        script = base + f"\n(assert {predicate})\n(check-sat)\n"
        (output / f"{interval['name']}_{label}.smt2").write_text(script, encoding="utf-8")
        solver = angle.SharedZ3Solver(base, "rom_sensitivity")
        try:
            status, values = solver.check(predicate, names)
            records[label] = {"status": status, "reason_unknown": solver.last_reason_unknown,
                              "radius_mm": query_radius}
            if status == "SAT":
                candidates.append((f"{interval['name']}_{label}", angle._values_to_delta(values)))
        finally:
            solver.close()
    return records, candidates


def process_pose(job):
    original, pose, settings, scientific, intervals, options, run_dir = job
    case_dir = Path(run_dir) / "cases" / original["pose"]
    case_dir.mkdir(parents=True, exist_ok=False)
    try:
        model, proposed = prepare_model(original, pose, settings, scientific,
                                         options["strengthened_dir"], case_dir)
        full_radius, segment_tolerance = settings["landmark_radius_mm"], settings["segment_tolerance_mm"]
        points, gradient = np.asarray(model["input_points_mm"]), np.asarray(model["gradient"])
        geometry = angle.geometry_matrix(points)
        # Identical nonlinear search effort for every interval, with pose-specific
        # deterministic seeds. Search both directions regardless of nominal state.
        identity = int.from_bytes(hashlib.sha256(original["pose"].encode()).digest()[:4], "little")
        for radius in sorted({model["radius_mm"], full_radius}):
            for direction in (-1., 1.):
                seed = options["seed"] + identity + (97 if direction > 0 else 0)
                for delta in angle._nonlinear_candidates(gradient, geometry, radius, segment_tolerance,
                                                        direction, options["search_samples"], seed):
                    proposed.append((f"shared_nonlinear_search_r{radius:g}_{direction:g}", delta))
        queries = {}
        for interval in intervals:
            records, candidates = query_interval(model, interval, settings, options["timeout_ms"], case_dir)
            queries[interval["name"]] = records
            proposed.extend(candidates)
        pool, seen = [], set()
        for source, delta in proposed:
            identifier = np.asarray(delta, dtype=np.float64).tobytes()
            if identifier in seen:
                continue
            seen.add(identifier)
            pool.append(evaluate_candidate(model, delta, source, full_radius, segment_tolerance))
        empirical_supported = model["empirical_validation_supported"] and not any(c["local_model_issue"] for c in pool)
        rows, evidence = [], {}
        baseline_inside = within_rom(model["nominal_angle_deg"], *angle.rom_interval(*KEY))
        for interval in intervals:
            name, lo, hi = (interval[k] for k in ("name", "lower_deg", "upper_deg"))
            nominal_inside = within_rom(model["nominal_angle_deg"], lo, hi)
            witnesses = [c for c in pool if c["geometrically_admissible"] and c["observable"]
                         and within_rom(c["angle_deg"], lo, hi) != nominal_inside]
            local = [c for c in witnesses if c["within_local_ball"]]
            witness = min(witnesses, key=lambda c: c["radius_mm"]) if witnesses else None
            outer = queries[name]["outer"]["status"]
            final = classify_evidence(outer, empirical_supported, bool(local), bool(witnesses))
            if witness:
                evidence[name] = witness
            rows.append({
                "pose": original["pose"], "handedness": model["handedness"], "interval": name,
                "lower_deg": lo, "upper_deg": hi, "nominal_angle_deg": model["nominal_angle_deg"],
                "nominal_within_rom": nominal_inside, "nominal_changed_from_baseline": nominal_inside != baseline_inside,
                "local_radius_mm": model["radius_mm"], "full_radius_mm": full_radius,
                "remainder_deg": model["allowance_deg"], "model_origin": model["origin"],
                "empirical_checks_supported": empirical_supported, "outer_z3": outer,
                "inner_z3": queries[name].get("inner", {}).get("status", "NOT_RUN"),
                "inner_raw_z3": queries[name].get("inner_raw", {}).get("status", "NOT_RUN"),
                "local_witness": bool(local), "witness_any_tested_radius": bool(witnesses),
                "local_robustness_supported": outer == "UNSAT" and empirical_supported and not local,
                "final_evidence": final,
                "witness_angle_deg": witness["angle_deg"] if witness else None,
                "witness_radius_mm": witness["radius_mm"] if witness else None,
                "witness_source": witness["source"] if witness else "",
            })
        baseline = rows[0]
        for row in rows:
            row["outer_changed_from_baseline"] = row["outer_z3"] != baseline["outer_z3"]
            row["evidence_changed_from_baseline"] = row["final_evidence"] != baseline["final_evidence"]
        audit.write_json(case_dir / "candidate_pool.json", pool)
        audit.write_json(case_dir / "queries.json", queries)
        audit.write_json(case_dir / "witnesses.json", evidence)
        audit.write_json(case_dir / "results.json", rows)
        audit.write_json(case_dir / "artifact_manifest.json", {
            p.name: audit.file_hash(p) for p in sorted(case_dir.iterdir()) if p.is_file()})
        return {"pose": original["pose"], "rows": rows}
    except Exception as error:
        audit.write_json(case_dir / "error.json", {"error": repr(error)})
        return {"pose": original["pose"], "error": repr(error)}


# 4. Paired summaries, an editable table, and a compact figure

def summarize(rows, intervals):
    summaries = []
    for interval in intervals:
        subset = [r for r in rows if r["interval"] == interval["name"]]
        final = Counter(r["final_evidence"] for r in subset)
        outer = Counter(r["outer_z3"] for r in subset)
        summaries.append({
            "interval": interval["name"], "lower_deg": interval["lower_deg"], "upper_deg": interval["upper_deg"],
            "poses": len(subset), "within_rom": sum(r["nominal_within_rom"] for r in subset),
            "outside_rom": sum(not r["nominal_within_rom"] for r in subset),
            "nominal_changes": sum(r["nominal_changed_from_baseline"] for r in subset),
            "outer_sat": outer["SAT"], "outer_unsat": outer["UNSAT"], "outer_unknown": outer["UNKNOWN"],
            "validated_reversals": final[WITNESS], "local_witnesses": sum(r["local_witness"] for r in subset),
            "larger_radius_only_witnesses": sum(r["witness_any_tested_radius"] and not r["local_witness"] for r in subset),
            "local_robustness_only": final[ROBUST], "inconclusive": final[INCONCLUSIVE],
            "solver_unknown": final[UNKNOWN], "alarms": final[ALARM],
            "local_exclusions_including_larger_radius_witnesses": sum(r["local_robustness_supported"] for r in subset),
            "unsupported_empirical_models": sum(not r["empirical_checks_supported"] for r in subset),
            "outer_changes": sum(r["outer_changed_from_baseline"] for r in subset),
            "evidence_changes": sum(r["evidence_changed_from_baseline"] for r in subset),
        })
    return summaries


def write_reports(output, rows, intervals, errors, pose_count):
    summaries = summarize(rows, intervals)
    audit.write_csv(output / "tables/interval_summary.csv", summaries)
    audit.write_csv(output / "data/pose_interval_results.csv", rows)
    baseline = {r["pose"]: r for r in rows if r["interval"] == "baseline"}
    transitions = Counter((r["interval"], baseline[r["pose"]]["final_evidence"], r["final_evidence"]) for r in rows)
    audit.write_csv(output / "tables/evidence_transitions.csv", [
        {"interval": name, "baseline_evidence": before, "alternative_evidence": after, "count": count}
        for (name, before, after), count in sorted(transitions.items())])
    audit.write_json(output / "errors.json", errors)
    complete = not errors and len(baseline) == pose_count
    audit.write_json(output / "summary.json", {"complete": complete, "targeted_poses": pose_count,
                    "completed_poses": len(baseline), "intervals": summaries,
                    "model_origins": dict(Counter(r["model_origin"] for r in baseline.values())),
                    "scope": "Exploratory thumb MCP AA threshold sensitivity, conditional empirical models"})
    table = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{Exploratory sensitivity to thumb MCP AA reference limits.}",
             r"\label{tab:rom_limit_sensitivity}", r"\begin{tabular}{lrrrrrr}", r"\hline",
             r"Interval ($^\circ$) & Within ROM & Changed & Witness & Local robust & Unresolved & Alarm \\", r"\hline"]
    for r in summaries:
        table.append(f"$[{r['lower_deg']:g}, {r['upper_deg']:g}]$ & {r['within_rom']} & {r['nominal_changes']} & "
                     f"{r['validated_reversals']} & {r['local_robustness_only']} & "
                     f"{r['inconclusive'] + r['solver_unknown']} & {r['alarms']} " + r"\\")
    table += [r"\hline", r"\end{tabular}", r"\par\smallskip\footnotesize",
              "Changed counts nominal differences from the original $[-5,5]^\\circ$ interval. "
              "Witnesses are validated within 2 mm. Local robustness applies only at each selected "
              "radius under the empirical remainder model. Alternatives are sensitivity settings, not clinical limits.",
              r"\end{table}"]
    (output / "tables/rom_sensitivity_table.tex").write_text("\n".join(table) + "\n", encoding="utf-8")
    report = ["ROM-LIMIT SENSITIVITY: THUMB MCP ABDUCTION/ADDUCTION",
              f"Complete: {complete}; poses: {len(baseline)}/{pose_count}; intervals: {len(intervals)}", "",
              "Interval (deg) | Within | Outside | Changed | Outer SAT/UNSAT/? | Witness | Local robust only | Inconclusive | Unknown | Alarm"]
    for r in summaries:
        report.append(f"[{r['lower_deg']:g}, {r['upper_deg']:g}] | {r['within_rom']} | {r['outside_rom']} | "
                      f"{r['nominal_changes']} | {r['outer_sat']}/{r['outer_unsat']}/{r['outer_unknown']} | "
                      f"{r['validated_reversals']} | {r['local_robustness_only']} | {r['inconclusive']} | "
                      f"{r['solver_unknown']} | {r['alarms']}")
    report += ["", "HOW TO READ THIS COMPARISON",
               "Only the ROM interval changes within each paired pose comparison.",
               "A changed nominal classification compares the original angle with different limits; it is not itself a landmark-uncertainty witness.",
               "A validated witness is an admissible landmark perturbation that reverses the classification under that row's limits.",
               "Outer SAT alone is not a validated nonlinear reversal. UNSAT remains conditional on the empirical remainder model.",
               "A local exclusion and a larger-radius witness can coexist. The detailed CSV records both.",
               "The baseline is rerun with strengthened models and a common candidate pool. It is not a copy of the original published counts.",
               "The alternative limits are controlled parameter variations, not individualized or literature-validated anatomical limits.",
               "This analysis does not validate the original +/-5 degree threshold. Its anatomical source and angle-definition compatibility still need justification.",
               "No source files, original ROM settings, or original result folders were changed.",
               f"Results: {output}"]
    (output / "summary.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report), flush=True)
    return complete, summaries


def plot_results(output, summaries):
    os.environ.setdefault("MPLCONFIGDIR", str(output / "plot_cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [f"[{r['lower_deg']:g}, {r['upper_deg']:g}]" for r in summaries]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    panels = [([("within_rom", "Within ROM", "#3274a1"), ("outside_rom", "Outside ROM", "#e1812c")], "Nominal classifications"),
              ([("validated_reversals", "Validated reversal", "#3274a1"), ("local_robustness_only", "Local robustness (empirical)", "#3a923a"),
                ("inconclusive", "Inconclusive", "#999999"), ("solver_unknown", "Solver unknown", "#d8b365"),
                ("alarms", "Model contradicted", "#c44e52")], "Verification outcomes")]
    for ax, (categories, title) in zip(axes, panels):
        left = np.zeros(len(summaries))
        for field, label, color in categories:
            values = np.array([r[field] for r in summaries])
            if not values.any():
                continue
            ax.barh(labels, values, left=left, label=label, color=color, height=.65)
            for i, count in enumerate(values):
                if count >= 4:
                    ax.text(left[i] + count / 2, i, str(count), ha="center", va="center", color="white", fontsize=9)
            left += values
        ax.set_title(title)
        ax.set_xlabel("Number of poses")
        ax.set_xlim(0, max((r["poses"] for r in summaries), default=1))
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.20), frameon=False, fontsize=8, ncol=2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Configured interval (degrees)")
    axes[0].invert_yaxis()
    fig.suptitle("Thumb MCP AA: exploratory ROM-limit sensitivity", fontsize=12)
    fig.tight_layout(rect=(0, .06, 1, .95))
    fig.savefig(output / "figures/rom_limit_sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "results/analyses/dataset_102")
    parser.add_argument("--strengthened-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/validation/rom_limits")
    parser.add_argument("--interval", nargs=3, action="append", metavar=("NAME", "LOWER", "UPPER"),
                        help="Override exploratory alternatives. The original baseline is always included.")
    parser.add_argument("--max-poses", type=int, help="Optional deterministic subset for smoke tests.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout-ms", type=int, default=3000)
    parser.add_argument("--search-samples", type=int, default=32, help="Nonlinear candidates per direction and radius.")
    parser.add_argument("--seed", type=int, default=2026102901)
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= (os.cpu_count() or 1) or args.timeout_ms < 1 or args.search_samples < 0:
        parser.error("Require available positive worker count, positive timeout, and nonnegative search samples.")
    if args.seed < 0 or (args.max_poses is not None and args.max_poses < 1):
        parser.error("Seed must be nonnegative and max-poses positive.")
    try:
        intervals = make_intervals(args.interval)
        selected, poses, metadata, hashes, source_protocol = load_inputs(args)
        scientific = source_protocol["identity"]["scientific_protocol"]
        if len(scientific["validation_seeds"]) != 3:
            raise ValueError("Expected the frozen three-run validation protocol.")
        output = args.output_dir.resolve() / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        for directory in ["cases", "data", "tables", "figures"]:
            (output / directory).mkdir(parents=True, exist_ok=False)
        source_hashes = {name: audit.file_hash(source_path(name)) for name in SOURCE_NAMES}
        audit.write_json(output / "protocol.json", {
            "created_utc": datetime.now(timezone.utc).isoformat(), "key": list(KEY), "intervals": intervals,
            "selected_poses": [r["pose"] for r in selected], "dataset_sha256": metadata["dataset_sha256"],
            "reference_cache_sha256": hashes, "source_sha256": source_hashes,
            "strengthened_protocol_sha256": audit.file_hash(args.strengthened_dir / "protocol.json"),
            "remainder_protocol": scientific, "reference_settings": metadata["scientific_settings"],
            "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "python_version": sys.version, "numpy_version": np.__version__,
            "z3_version": __import__("z3").get_version_string(),
            "scope": "Exploratory paired threshold comparison; no individualized anatomical claims",
        })
        options = {"strengthened_dir": str(args.strengthened_dir), "timeout_ms": args.timeout_ms,
                   "search_samples": args.search_samples, "seed": args.seed}
        jobs = [(r, poses[r["pose"]], metadata["scientific_settings"], scientific, intervals, options, str(output)) for r in selected]
        print(f"Comparing {len(intervals)} intervals across {len(jobs)} poses. Results: {output}", flush=True)
        rows, errors = [], []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,
                mp_context=multiprocessing.get_context("spawn")) as executor:
            futures = [executor.submit(process_pose, job) for job in jobs]
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                result = future.result()
                if "error" in result:
                    errors.append(result)
                    print(f"ERROR: {result}", flush=True)
                else:
                    rows.extend(result["rows"])
                print(f"Completed {index}/{len(jobs)} poses", flush=True)
        order = {r["name"]: index for index, r in enumerate(intervals)}
        rows.sort(key=lambda r: (r["pose"], order[r["interval"]]))
        for name, digest in source_hashes.items():
            if audit.file_hash(source_path(name)) != digest:
                raise ValueError(f"Source changed during comparison: {name}")
        complete, summaries = write_reports(output, rows, intervals, errors, len(jobs))
        if complete and not args.no_figure:
            plot_results(output, summaries)
        return 0 if complete else 1
    except (ValueError, OSError) as error:
        parser.exit(2, f"Comparison stopped: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
