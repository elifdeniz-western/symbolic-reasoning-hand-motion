"""Nominal observability-threshold sensitivity across the existing 102 poses.

Run: .venv/bin/python -B -m validation.observability.Observability_threshold_sensitivity

Reuses the original dataset parser and angle pipeline. Thresholds change only
in an isolated, in-memory copy of Angle_calculation.py. Original files, module
settings, and results are not modified. No perturbation or Z3 analysis runs.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import sys

import numpy as np
from hand_kinematics import Angle_calculation as original


# 1. Inputs and isolated copies of the original implementation

from project_paths import ROOT, DATA_DIR, source_path, source_matches
THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30)
BASELINE = 0.20
SOURCES = (Path(__file__).name, "Angle_calculation.py", "102final.py")


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(filename, name):
    spec = importlib.util.spec_from_file_location(name, source_path(filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def isolated_pipeline():
    return load_module("Angle_calculation.py", "observability_angle_copy")


def dof_label(key):
    joint, movement = key
    finger, joint_name = joint.split("_", 1)
    return f"{finger.capitalize()} {joint_name.upper()} {movement.upper()}"


def validate_thresholds(values):
    values = tuple(sorted(set(float(v) for v in values)))
    if not values or any(not math.isfinite(v) or not 0 < v <= 1 for v in values):
        raise ValueError("Thresholds must be finite and in (0, 1].")
    if BASELINE not in values:
        raise ValueError("Include 0.20 so comparisons use the original baseline.")
    return values


def full_projection_ratios(pipeline, points, handedness):
    """Evaluate both relevant projections instead of using a threshold-shortened ratio.

    The original helper returns early if the parent ratio fails its threshold.
    Zero here disables that early threshold exit only for ratio diagnostics.
    Numerical degeneracy safeguards remain unchanged. It is never used as an
    angle-retention threshold in the experiment.
    """
    previous = pipeline.MIN_IN_PLANE_PROJECTION_RATIO
    pipeline.MIN_IN_PLANE_PROJECTION_RATIO = 0.0
    ratios = {}
    try:
        for key in pipeline.VERIFIED_DOF_KEYS:
            try:
                ratio = pipeline.angle_observability_ratio(points, handedness, key)
                if ratio is None or not math.isfinite(ratio):
                    raise ValueError("Missing or nonfinite projection ratio")
                ratios[key] = (float(ratio), None)
            except ValueError as error:
                ratios[key] = (None, str(error))
    finally:
        pipeline.MIN_IN_PLANE_PROJECTION_RATIO = previous
    return ratios


def analyze_pose(pipeline, pose, thresholds):
    points = pipeline.validate_points(np.asarray(pose["points"], dtype=float))
    handedness = str(pose["handedness"])
    baseline_rows = {(r.joint, r.movement): r for r in original.build_angle_rows(points, handedness)}
    ratios = full_projection_ratios(pipeline, points, handedness)
    records = []
    previous = pipeline.MIN_IN_PLANE_PROJECTION_RATIO
    try:
        for threshold in thresholds:
            pipeline.MIN_IN_PLANE_PROJECTION_RATIO = threshold
            current = {(r.joint, r.movement): r for r in pipeline.build_angle_rows(points, handedness)}
            for key in pipeline.VERIFIED_DOF_KEYS:
                row, baseline = current[key], baseline_rows[key]
                retained, baseline_retained = bool(row.z3_eligible), bool(baseline.z3_eligible)
                ratio, ratio_error = ratios[key]
                if ratio is not None and retained != (ratio >= threshold):
                    raise RuntimeError(f"Projection test and original pipeline disagree: {pose['name']} {key} {threshold}")
                if retained and (row.angle_deg is None or not math.isfinite(row.angle_deg)):
                    raise RuntimeError("Retained angle is nonfinite.")
                difference = None
                if retained and baseline_retained:
                    difference = abs(original._circular_difference_deg(row.angle_deg, baseline.angle_deg))
                    if difference > 1e-10:
                        raise RuntimeError("Threshold change modified a commonly retained angle.")
                if threshold == BASELINE and (retained != baseline_retained or row.angle_deg != baseline.angle_deg):
                    raise RuntimeError("The isolated pipeline does not reproduce the original baseline.")
                change = "UNCHANGED"
                if retained and not baseline_retained:
                    change = "NEWLY_RETAINED"
                elif baseline_retained and not retained:
                    change = "NEWLY_EXCLUDED"
                records.append({"pose": str(pose["name"]), "frame": str(pose["frame"]),
                                "hand_id": str(pose["hand_id"]), "handedness": handedness,
                                "joint": key[0], "movement": key[1], "dof": dof_label(key),
                                "threshold": threshold, "retained": retained, "angle_deg": row.angle_deg,
                                "full_projection_ratio": ratio, "ratio_diagnostic_error": ratio_error,
                                "baseline_retained": baseline_retained, "baseline_angle_deg": baseline.angle_deg,
                                "change_from_baseline": change, "common_angle_difference_deg": difference})
    finally:
        pipeline.MIN_IN_PLANE_PROJECTION_RATIO = previous
    # Increasing the threshold cannot add an observable angle.
    for key in pipeline.VERIFIED_DOF_KEYS:
        states = [r["retained"] for r in records if (r["joint"], r["movement"]) == key]
        if any(not a and b for a, b in zip(states, states[1:])):
            raise RuntimeError("Nonmonotone retention across increasing thresholds.")
    return records


# 2. Aggregate coverage without reusing verification outcomes at new thresholds

def counts(rows):
    n = len(rows)
    retained = sum(r["retained"] for r in rows)
    return {"total": n, "retained": retained, "excluded": n - retained,
            "retained_percent": 100 * retained / n if n else 0.0,
            "newly_retained_vs_0_20": sum(r["change_from_baseline"] == "NEWLY_RETAINED" for r in rows),
            "newly_excluded_vs_0_20": sum(r["change_from_baseline"] == "NEWLY_EXCLUDED" for r in rows),
            "poses_with_excluded_angles": len({r["pose"] for r in rows if not r["retained"]}),
            "poses_with_changed_retention": len({r["pose"] for r in rows if r["change_from_baseline"] != "UNCHANGED"}),
            "max_common_angle_difference_deg": max((r["common_angle_difference_deg"] for r in rows
                                                      if r["common_angle_difference_deg"] is not None), default=None)}


def summarize(records, thresholds):
    totals, by_dof = [], []
    for threshold in thresholds:
        selected = [r for r in records if r["threshold"] == threshold]
        totals.append({"threshold": threshold, **counts(selected)})
        for key in original.VERIFIED_DOF_KEYS:
            rows = [r for r in selected if (r["joint"], r["movement"]) == key]
            by_dof.append({"threshold": threshold, "joint": key[0], "movement": key[1],
                           "dof": dof_label(key), **counts(rows)})
    return totals, by_dof


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


# 3. Editable tables and a figure showing coverage and joint-specific changes

def write_tables(output, totals, by_dof, thresholds):
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{Nominal angle retention across observability thresholds.}",
             r"\label{tab:observability_thresholds}", r"\begin{tabular}{rrrr}", r"\hline",
             r"Threshold & Retained & Excluded & Retained (\%) \\", r"\hline"]
    for row in totals:
        lines.append(f"{row['threshold']:.2f} & {row['retained']} & {row['excluded']} & {row['retained_percent']:.1f} " + r"\\")
    lines += [r"\hline", r"\end{tabular}", r"\par\smallskip\footnotesize Counts concern the 15 selected DOFs at the measured poses. Z3 outcomes were not recomputed.", r"\end{table}"]
    (output / "tables" / "threshold_summary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines = [r"\begin{table}[t]", r"\centering\small", r"\caption{Excluded angle instances by joint and observability threshold.}",
             r"\label{tab:observability_joint_sensitivity}", r"\begin{tabular}{l" + "r" * len(thresholds) + "}",
             r"\hline", "DOF & " + " & ".join(f"{t:.2f}" for t in thresholds) + r" \\", r"\hline"]
    for key in original.VERIFIED_DOF_KEYS:
        values = [next(r["excluded"] for r in by_dof if r["threshold"] == t and (r["joint"], r["movement"]) == key)
                  for t in thresholds]
        lines.append(dof_label(key) + " & " + " & ".join(map(str, values)) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (output / "tables" / "excluded_by_joint.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_figure(output, totals, by_dof, thresholds):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 6.4), layout="constrained", gridspec_kw={"width_ratios": (1, 1.5)})
    left.plot(thresholds, [r["excluded"] for r in totals], "o-", color="#cc6600", linewidth=2)
    for row in totals:
        left.annotate(str(row["excluded"]), (row["threshold"], row["excluded"]),
                      xytext=(0, 8), textcoords="offset points", ha="center", fontsize=11)
    left.axvline(BASELINE, color="#555555", linestyle="--", label="Current threshold (0.20)")
    left.set(xticks=thresholds, xticklabels=[f"{t:.2f}" for t in thresholds],
             ylim=(0, max(r["excluded"] for r in totals) * 1.2 + 1),
             xlabel="Observability threshold", ylabel="Excluded pose–DOF instances",
             title=f"A. Exclusions out of {totals[0]['total']:,} instances")
    left.grid(axis="y", alpha=.2)
    left.legend(loc="upper left", fontsize=9)
    matrix = np.array([[next(r["excluded"] for r in by_dof if r["threshold"] == t and
                             (r["joint"], r["movement"]) == key) for t in thresholds]
                       for key in original.VERIFIED_DOF_KEYS])
    picture = right.imshow(matrix, cmap="Oranges", vmin=0, vmax=max(1, int(matrix.max())), aspect="auto")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            right.text(j, i, str(matrix[i, j]), ha="center", va="center",
                       color="white" if matrix[i, j] > .65 * matrix.max() else "black", fontsize=10)
    right.set(xticks=range(len(thresholds)), xticklabels=[f"{t:.2f}" for t in thresholds],
              yticks=range(len(original.VERIFIED_DOF_KEYS)),
              yticklabels=[dof_label(key) for key in original.VERIFIED_DOF_KEYS],
              xlabel="Observability threshold", title="B. Exclusions by joint (counts)")
    fig.colorbar(picture, ax=right, shrink=.75, label="Excluded instances")
    for ext in ("png", "svg"):
        fig.savefig(output / "figures" / f"observability_threshold_sensitivity.{ext}", dpi=300)
    plt.close(fig)


# 4. Full dataset run with baseline/source checks and timestamped outputs

def run(args):
    thresholds = validate_thresholds(args.thresholds)
    if original.MIN_IN_PLANE_PROJECTION_RATIO != BASELINE:
        raise ValueError("The original threshold is no longer 0.20. Review the baseline before running.")
    loader = load_module("102final.py", "observability_dataset_loader")
    poses = loader.load_dataset(args.data_dir, "right", None)
    metadata_path = args.reference_dir / "summary" / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    if len(poses) != 102 or loader.dataset_digest(poses) != metadata["dataset_sha256"]:
        raise ValueError("Input data do not match the original 102-pose evaluation.")
    if file_hash(source_path("Angle_calculation.py")) != metadata["scientific_settings"]["angle_source_sha256"]:
        raise ValueError("The angle implementation differs from the original results.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output_dir.resolve() / stamp
    output.mkdir(parents=True, exist_ok=False)
    for name in ("data", "tables", "figures"):
        (output / name).mkdir()
    hashes = {name: file_hash(source_path(name)) for name in SOURCES}
    protocol = {"created_utc": stamp, "thresholds": thresholds, "baseline": BASELINE,
                "pose_count": len(poses), "dofs_per_pose": len(original.VERIFIED_DOF_KEYS),
                "dataset_sha256": loader.dataset_digest(poses), "source_sha256": hashes,
                "reference_metadata_sha256": file_hash(metadata_path), "python": platform.python_version(),
                "numpy": np.__version__, "data_dir": str(args.data_dir.resolve()),
                "scope": "Nominal observability/angle eligibility only. No Z3, perturbation, remainder, or camera-condition analysis.",
                "method": "Recompute original angle rows at each threshold in an isolated in-memory module. Evaluate complete projection ratios separately without the threshold early exit."}
    write_json(output / "protocol.json", protocol)
    pipeline = isolated_pipeline()
    records = []
    for index, pose in enumerate(poses, 1):
        records.extend(analyze_pose(pipeline, pose, thresholds))
        if index % 25 == 0 or index == len(poses):
            print(f"Processed {index}/{len(poses)} poses", flush=True)
    totals, by_dof = summarize(records, thresholds)
    if next(r for r in totals if r["threshold"] == BASELINE)["retained"] != 1491:
        raise RuntimeError("The original 1,491 observable instances were not reproduced.")
    published = list(csv.DictReader((args.reference_dir / "data/summaries/observability_by_dof.csv").open()))
    for row in published:
        actual = next(r for r in by_dof if r["dof"] == row["dof"] and r["threshold"] == BASELINE)
        if actual["excluded"] != int(row["below_0_20_primary"]):
            raise RuntimeError(f"Original per-DOF observability count differs: {row['dof']}")
    unchanged = all(file_hash(source_path(name)) == digest for name, digest in hashes.items())
    if not unchanged or original.MIN_IN_PLANE_PROJECTION_RATIO != BASELINE:
        raise RuntimeError("An original source or setting changed during analysis.")
    write_csv(output / "data/pose_dof_threshold_results.csv", records)
    write_json(output / "data/pose_dof_threshold_results.json", records)
    write_csv(output / "data/changed_cases.csv", [r for r in records if r["change_from_baseline"] != "UNCHANGED"])
    write_csv(output / "tables/threshold_summary.csv", totals)
    write_csv(output / "tables/observability_by_dof.csv", by_dof)
    write_tables(output, totals, by_dof, thresholds)
    make_figure(output, totals, by_dof, thresholds)
    summary = {"pose_count": len(poses), "candidate_instances": len(poses) * len(original.VERIFIED_DOF_KEYS),
               "threshold_evaluations": len(records), "baseline_reproduced": True,
               "source_files_unchanged": unchanged, "original_threshold_unchanged": True,
               "solver_queries_run": False, "summary_by_threshold": totals,
               "affected_dofs": [dof_label(k) for k in original.VERIFIED_DOF_KEYS if any(
                   (r["joint"], r["movement"]) == k and r["change_from_baseline"] != "UNCHANGED" for r in records)]}
    write_json(output / "summary.json", summary)
    report = ["NOMINAL OBSERVABILITY-THRESHOLD SENSITIVITY", f"Poses: {len(poses)}; candidate pose-DOF instances: {summary['candidate_instances']}",
              "Threshold | Retained | Excluded | Newly retained / excluded versus 0.20"]
    for row in totals:
        report.append(f"{row['threshold']:.2f} | {row['retained']} | {row['excluded']} | "
                      f"{row['newly_retained_vs_0_20']} / {row['newly_excluded_vs_0_20']}")
    report += ["Original baseline reproduced: 1,491 retained, 39 excluded.",
               "Commonly retained angle values are unchanged across thresholds.",
               "This comparison does not rerun Z3 or establish threshold-insensitive robustness outcomes.",
               f"Results: {output}"]
    (output / "summary.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    write_json(output / "artifact_manifest.json", {str(p.relative_to(output)): file_hash(p)
               for p in sorted(output.rglob("*")) if p.is_file()})
    print("\n".join(report))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "results/analyses/dataset_102")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/validation/observability")
    parser.add_argument("--thresholds", type=float, nargs="+", default=THRESHOLDS)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
