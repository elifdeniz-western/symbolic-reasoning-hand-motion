from __future__ import annotations

"""Fast, resumable analysis and reporting for the 102-pose hand dataset.

The numerical and Z3 routines are imported from Angle_calculation.py rather
than reimplemented here.  The default run performs the fast nominal dataset
analysis.  ``--full-z3`` adds the analysis per-DOF uncertainty pipeline;
completed poses are cached so subsequent runs resume safely.
"""

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from project_paths import ROOT, DATA_DIR, source_path, source_matches
from hand_kinematics import Angle_calculation as angle  # noqa: E402

# Plotting is loaded lazily in the parent process.  Z3 worker processes never
# pay Matplotlib import or font-cache costs.
plt = None
Line2D = None


def load_plotting() -> None:
    global plt, Line2D
    if plt is not None:
        return
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))
    os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as pyplot
    from matplotlib.lines import Line2D as MatplotlibLine2D
    plt = pyplot
    Line2D = MatplotlibLine2D


SCRIPT_VERSION = "2026-09-04-102FINAL-V3-FULL-ANGLE-OBSERVABILITY"
DEFAULT_DATA_DIR = DATA_DIR
DEFAULT_OUTPUT_DIR = ROOT / "results/analyses/dataset_102"
MARGIN_ORDER = (
    "Outside ROM",
    r"0--<2 deg",
    r"2--<5 deg",
    r"5--<10 deg",
    r">=10 deg",
)
VERIFICATION_ORDER = (
    "VALIDATED CLASSIFICATION REVERSAL",
    "LOCALLY ROBUST (EMPIRICAL)",
    "SOLVER UNKNOWN",
    "INCONCLUSIVE",
    "EMPIRICAL REMAINDER CONTRADICTED",
)
OUTER_STATUS_ORDER = ("SAT", "UNSAT", "UNKNOWN", "NOT_RUN")
VERIFICATION_COLORS = {
    "VALIDATED CLASSIFICATION REVERSAL": "#D97828",
    "LOCALLY ROBUST (EMPIRICAL)": "#2B7A78",
    "SOLVER UNKNOWN": "#7A6F9B",
    "INCONCLUSIVE": "#A7ADB4",
    "EMPIRICAL REMAINDER CONTRADICTED": "#B33A3A",
}


def prepare_output_layout(root: Path) -> Mapping[str, Path]:
    """Create a compact, GitHub-ready results package."""
    paths = {
        "root": root,
        "summary": root / "summary",
        "data_instances": root / "data" / "instances",
        "data_summaries": root / "data" / "summaries",
        "figures_main": root / "figures" / "main",
        "figures_supplementary": root / "figures" / "supplementary",
        "tables_main": root / "tables" / "main",
        "tables_supplementary": root / "tables" / "supplementary",
        "cache": root / "cache",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    (paths["cache"] / ".gitignore").write_text(
        "*\n!.gitignore\n", encoding="utf-8"
    )
    return paths


def natural_key(text: str):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", text)]


def safe_name(text: object) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_")
    return cleaned or "pose"


def handedness_from_text(text: str) -> Optional[str]:
    lowered = text.lower()
    if "left" in lowered and "right" not in lowered:
        return "left"
    if "right" in lowered and "left" not in lowered:
        return "right"
    return None


def parse_txt_pose(path: Path, default_handedness: str) -> Mapping[str, object]:
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0] if lines else ""
    pattern = re.compile(
        r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)"
    )
    points = []
    for line in lines[1:]:
        match = pattern.search(line)
        if match:
            points.append([float(value) for value in match.groups()])
    if len(points) != 21:
        raise ValueError(f"{path.name}: expected 21 landmarks, found {len(points)}")

    frame_match = re.search(r"frame\s*[:=]?\s*(\d+)", header, flags=re.I)
    hand_id_match = re.search(r"hand\s*id\s*[:=]?\s*(\d+)", header, flags=re.I)
    return {
        "name": path.stem,
        "frame": frame_match.group(1) if frame_match else path.stem,
        "hand_id": hand_id_match.group(1) if hand_id_match else "unknown",
        "handedness": handedness_from_text(header)
        or handedness_from_text(path.name)
        or default_handedness,
        "points": np.asarray(points, dtype=float),
        "source_path": str(path),
    }


def parse_npy_poses(path: Path, default_handedness: str) -> List[Mapping[str, object]]:
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.ndarray) and loaded.shape == () and isinstance(loaded.item(), dict):
        loaded = loaded.item()

    if isinstance(loaded, dict):
        if "points" not in loaded:
            raise ValueError(f"{path.name}: saved dictionary has no 'points' entry")
        points = np.asarray(loaded["points"], dtype=float)
        handedness = str(
            loaded.get("handedness")
            or handedness_from_text(path.name)
            or default_handedness
        ).lower()
        hand_id = str(loaded.get("hand_id", "unknown"))
        frame = loaded.get("frame", path.stem)
    else:
        points = np.asarray(loaded, dtype=float)
        handedness = handedness_from_text(path.name) or default_handedness
        hand_id = "unknown"
        frame = path.stem

    if points.shape == (21, 3):
        return [{
            "name": path.stem,
            "frame": frame,
            "hand_id": hand_id,
            "handedness": handedness,
            "points": points,
            "source_path": str(path),
        }]
    if points.ndim == 3 and points.shape[1:] == (21, 3):
        return [{
            "name": f"{path.stem}_frame{index}",
            "frame": index,
            "hand_id": hand_id,
            "handedness": handedness,
            "points": points[index],
            "source_path": str(path),
        } for index in range(len(points))]
    raise ValueError(f"{path.name}: unsupported landmark shape {points.shape}")


def load_dataset(
    data_dir: Path,
    default_handedness: str,
    max_poses: Optional[int],
) -> List[Mapping[str, object]]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")
    files = sorted(
        (path for path in data_dir.iterdir() if path.suffix.lower() in {".txt", ".npy", ".json"}),
        key=lambda path: natural_key(path.name),
    )
    poses: List[Mapping[str, object]] = []
    for path in files:
        if path.suffix.lower() == ".json":
            from certification.api import validate_pose
            saved = json.loads(path.read_text())
            points, handedness = validate_pose(saved)
            poses.append(dict(name=path.stem, frame=saved.get('frame',path.stem),
                              hand_id=saved.get('hand_id','unknown'),handedness=handedness,
                              points=points,source_path=str(path)))
        elif path.suffix.lower() == ".txt":
            poses.append(parse_txt_pose(path, default_handedness))
        else:
            poses.extend(parse_npy_poses(path, default_handedness))
    return poses if max_poses is None else poses[:max_poses]


def dof_label(joint: str, movement: str) -> str:
    finger, joint_name = joint.split("_", 1)
    movement_name = "FE" if movement == "fe" else "AA"
    return f"{finger.capitalize()} {joint_name.upper()} {movement_name}"


def signed_rom_margin(value: float, lower: float, upper: float) -> float:
    """Positive inside ROM, zero on a boundary, and negative outside ROM."""
    return min(float(value) - float(lower), float(upper) - float(value))


def margin_bin(margin: float) -> str:
    if margin < 0:
        return "Outside ROM"
    if margin < 2:
        return r"0--<2 deg"
    if margin < 5:
        return r"2--<5 deg"
    if margin < 10:
        return r"5--<10 deg"
    return r">=10 deg"


def nominal_measurements(pose: Mapping[str, object]):
    points = angle.validate_points(np.asarray(pose["points"], dtype=float))
    handedness = str(pose["handedness"]).lower()
    rows = angle.build_angle_rows(points, handedness)
    row_by_key = {
        (row.joint, row.movement): row
        for row in rows
        if (row.joint, row.movement) in angle.VERIFIED_DOF_KEYS
    }
    measurements = []
    for joint, movement in angle.VERIFIED_DOF_KEYS:
        row = row_by_key.get((joint, movement))
        value = None if row is None or row.angle_deg is None else float(row.angle_deg)
        observability_ratio = angle.angle_observability_ratio(
            points, handedness, (joint, movement)
        )
        lower, upper = angle.rom_interval(joint, movement)
        margin = None if value is None else signed_rom_margin(value, lower, upper)
        measurements.append({
            "pose": str(pose["name"]),
            "frame": str(pose["frame"]),
            "hand_id": str(pose["hand_id"]),
            "handedness": handedness,
            "joint": joint,
            "movement": movement,
            "dof": dof_label(joint, movement),
            "angle_deg": value,
            "rom_lower_deg": float(lower),
            "rom_upper_deg": float(upper),
            "nominal_status": (
                "NOT COMPUTABLE"
                if value is None
                else ("WITHIN ROM" if lower <= value <= upper else "OUTSIDE ROM")
            ),
            "measurement_status": "NOT_OBSERVABLE" if row is None else row.measurement_status,
            "observability_ratio": observability_ratio,
            "observability_threshold": angle.MIN_IN_PLANE_PROJECTION_RATIO,
            "signed_rom_margin_deg": margin,
            "margin_bin": "Not computable" if margin is None else margin_bin(margin),
        })
    eligible_rows = [
        row for row in rows
        if row.z3_eligible
        and row.angle_deg is not None
        and (row.joint, row.movement) in angle.VERIFIED_DOF_KEYS
    ]
    return points, handedness, rows, eligible_rows, measurements


def verification_category(row: Mapping[str, object]) -> str:
    if bool(row.get("soundness_alarm")) or row.get("uncertainty_result") == "EMPIRICAL_REMAINDER_CONTRADICTED":
        return "EMPIRICAL REMAINDER CONTRADICTED"
    if row.get("uncertainty_result") == "EXACT_NONLINEAR_WITNESS_CONFIRMED":
        return "VALIDATED CLASSIFICATION REVERSAL"
    if row.get("uncertainty_result") == "SURROGATE_ROBUST_UNDER_EMPIRICAL_REMAINDER":
        return "LOCALLY ROBUST (EMPIRICAL)"
    if row.get("uncertainty_result") == "SOLVER_UNKNOWN":
        return "SOLVER UNKNOWN"
    return "INCONCLUSIVE"


def scientific_settings(include_whole_hand: bool) -> Mapping[str, object]:
    angle_hash = hashlib.sha256((source_path("Angle_calculation.py")).read_bytes()).hexdigest()
    return {
        "script_version": SCRIPT_VERSION,
        "angle_method_version": angle.METHOD_VERSION,
        "angle_source_sha256": angle_hash,
        "include_whole_hand": bool(include_whole_hand),
        "landmark_radius_mm": angle.DEFAULT_LANDMARK_RADIUS_MM,
        "fd_step_mm": angle.DEFAULT_FD_STEP_MM,
        "segment_tolerance_mm": angle.DEFAULT_SEGMENT_LENGTH_TOLERANCE_MM,
        "local_radii_mm": list(angle.DEFAULT_ADAPTIVE_SURROGATE_RADII_MM),
        "remainder_stages": list(angle.FULL_ANALYSIS_REMAINDER_STAGES),
        "remainder_seeds": list(angle.DEFAULT_REMAINDER_SEEDS),
        "heldout_samples": angle.FULL_ANALYSIS_HELDOUT_REMAINDER_SAMPLES,
        "heldout_seeds": list(angle.DEFAULT_HELDOUT_SEEDS),
        "remainder_safety_factor": angle.DEFAULT_REMAINDER_SAFETY_FACTOR,
        "remainder_floor_deg": angle.DEFAULT_REMAINDER_FLOOR_DEG,
        "inner_witness_margin_scale": angle.DEFAULT_INNER_WITNESS_MARGIN_SCALE,
        "minimum_in_plane_projection_ratio": angle.MIN_IN_PLANE_PROJECTION_RATIO,
        "aa_sign_convention": angle.AA_SIGN_CONVENTION,
        "remainder_stability_rel": angle.DEFAULT_REMAINDER_STABILITY_REL,
        "remainder_stability_abs_deg": angle.DEFAULT_REMAINDER_STABILITY_ABS_DEG,
        "per_dof_timeout_ms": angle.FULL_ANALYSIS_TIMEOUT_MS,
        "per_dof_refinement_samples": 32,
        "global_timeout_ms": angle.FULL_ANALYSIS_GLOBAL_TIMEOUT_MS,
        "global_boundary_timeout_ms": angle.FULL_ANALYSIS_GLOBAL_BOUNDARY_TIMEOUT_MS,
        "global_max_queries": angle.FULL_ANALYSIS_GLOBAL_MAX_QUERIES,
        "global_refinement_samples": angle.DEFAULT_GLOBAL_REFINEMENT_SAMPLES,
        "random_seed": angle.DEFAULT_RANDOM_SEED,
    }


def pose_fingerprint(pose: Mapping[str, object], settings: Mapping[str, object]) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(pose["points"], dtype=np.float64).tobytes())
    digest.update(str(pose["handedness"]).encode("utf-8"))
    digest.update(json.dumps(settings, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def analyze_full_pose(
    pose: Mapping[str, object],
    include_whole_hand: bool,
) -> Mapping[str, object]:
    points, handedness, all_rows, eligible_rows, measurements = nominal_measurements(pose)
    nominal = {
        (row.joint, row.movement): float(row.angle_deg)
        for row in eligible_rows
    }
    skipped: List[str] = []
    try:
        gradients = angle.numerical_angle_jacobian(
            points, handedness, list(nominal), angle.DEFAULT_FD_STEP_MM
        )
    except ValueError:
        gradients = {}
        for key in list(nominal):
            try:
                gradients.update(angle.numerical_angle_jacobian(
                    points, handedness, [key], angle.DEFAULT_FD_STEP_MM
                ))
            except ValueError as exc:
                skipped.append(f"{key[0]}:{key[1]} ({exc})")

    nominal = {key: value for key, value in nominal.items() if key in gradients}
    verification_angle_rows = [
        row for row in eligible_rows
        if (row.joint, row.movement) in nominal
    ]
    if not nominal:
        return {
            "pose": {key: pose[key] for key in ("name", "frame", "hand_id", "handedness", "source_path")},
            "measurements": measurements,
            "verification": [],
            "skipped_z3_dofs": skipped,
            "whole_hand": None,
        }

    selected_radius, selected_remainder, audit = angle.adaptive_local_remainder_analysis(
        points,
        handedness,
        nominal,
        gradients,
        angle.DEFAULT_LANDMARK_RADIUS_MM,
        angle.DEFAULT_ADAPTIVE_SURROGATE_RADII_MM,
        angle.FULL_ANALYSIS_REMAINDER_STAGES,
        angle.DEFAULT_REMAINDER_SEEDS,
        angle.FULL_ANALYSIS_HELDOUT_REMAINDER_SAMPLES,
        angle.DEFAULT_HELDOUT_SEEDS,
        angle.DEFAULT_REMAINDER_SAFETY_FACTOR,
        angle.DEFAULT_REMAINDER_FLOOR_DEG,
        angle.DEFAULT_REMAINDER_STABILITY_REL,
        angle.DEFAULT_REMAINDER_STABILITY_ABS_DEG,
    )
    verification_rows = angle.verify_all_dofs(
        points,
        handedness,
        verification_angle_rows,
        nominal,
        gradients,
        selected_radius,
        selected_remainder,
        angle.DEFAULT_LANDMARK_RADIUS_MM,
        angle.DEFAULT_SEGMENT_LENGTH_TOLERANCE_MM,
        angle.FULL_ANALYSIS_TIMEOUT_MS,
        32,
        angle.DEFAULT_RANDOM_SEED,
        angle.DEFAULT_INNER_WITNESS_MARGIN_SCALE,
    )

    verification = []
    measurement_by_key = {(row["joint"], row["movement"]): row for row in measurements}
    for row in verification_rows:
        base = measurement_by_key[(row.joint, row.movement)]
        record = {
            "pose": str(pose["name"]),
            "frame": str(pose["frame"]),
            "hand_id": str(pose["hand_id"]),
            "handedness": handedness,
            "joint": row.joint,
            "movement": row.movement,
            "dof": base["dof"],
            "nominal_angle_deg": float(row.nominal_angle),
            "rom_lower_deg": base["rom_lower_deg"],
            "rom_upper_deg": base["rom_upper_deg"],
            "nominal_status": "WITHIN ROM" if row.nominal_result == "WITHIN_ROM_MAXIMA" else "OUTSIDE ROM",
            "signed_rom_margin_deg": base["signed_rom_margin_deg"],
            "margin_bin": base["margin_bin"],
            "selected_local_radius_mm": row.selected_local_radius_mm,
            "empirical_remainder_deg": row.empirical_remainder,
            "outer_z3": row.outer_solver_result,
            "inner_z3": row.inner_solver_result,
            "evidence_source": row.evidence_source,
            "uncertainty_result": row.uncertainty_result,
            "verification_category": "",
            "exact_witness_angle_deg": row.exact_witness_angle,
            "exact_witness_radius_mm": row.exact_witness_radius_mm,
            "nominal_observability_ratio": row.nominal_observability_ratio,
            "exact_witness_observability_ratio": row.exact_witness_observability_ratio,
            "soundness_alarm": bool(row.soundness_alarm),
        }
        record["verification_category"] = verification_category(record)
        verification.append(record)

    whole_hand = None
    if include_whole_hand:
        global_result = angle.run_global_cardinality_analysis(
            points,
            handedness,
            nominal,
            gradients,
            audit,
            angle.DEFAULT_LANDMARK_RADIUS_MM,
            angle.DEFAULT_SEGMENT_LENGTH_TOLERANCE_MM,
            angle.FULL_ANALYSIS_GLOBAL_TIMEOUT_MS,
            angle.FULL_ANALYSIS_GLOBAL_BOUNDARY_TIMEOUT_MS,
            angle.FULL_ANALYSIS_GLOBAL_MAX_QUERIES,
            angle.DEFAULT_GLOBAL_REFINEMENT_SAMPLES,
            angle.DEFAULT_RANDOM_SEED,
        )
        whole_hand = {
            "common_surrogate_radius_mm": global_result.common_surrogate_radius_mm,
            "nominal_violation_keys": list(global_result.nominal_violation_keys),
            "local_surrogate_largest_sat": global_result.local_surrogate_largest_sat,
            "local_surrogate_upper_bound": global_result.local_surrogate_upper_bound,
            "local_surrogate_exact_maximum": global_result.local_surrogate_exact_maximum,
            "z3_seeded_exact_lower_bound": global_result.z3_seeded_exact_lower_bound,
            "z3_seeded_violation_keys": list(global_result.z3_seeded_violation_keys),
            "full_radius_exact_lower_bound": global_result.full_radius_exact_lower_bound,
            "full_radius_violation_keys": list(global_result.full_radius_violation_keys),
            "unknown_query_ids": list(global_result.unknown_query_ids),
        }

    return {
        "pose": {key: pose[key] for key in ("name", "frame", "hand_id", "handedness", "source_path")},
        "measurements": measurements,
        "verification": verification,
        "skipped_z3_dofs": skipped,
        "whole_hand": whole_hand,
    }


def process_full_pose_job(job):
    index, pose, include_whole_hand, cache_dir_text, settings, force = job
    started = time.perf_counter()
    cache_dir = Path(cache_dir_text)
    fingerprint = pose_fingerprint(pose, settings)
    cache_name = f"{safe_name(pose['name'])}__{safe_name(pose['frame'])}.json"
    cache_path = cache_dir / cache_name
    try:
        if cache_path.exists() and not force:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("fingerprint") == fingerprint:
                return index, cached["result"], None, time.perf_counter() - started, True

        result = analyze_full_pose(pose, include_whole_hand)
        payload = {
            "fingerprint": fingerprint,
            "settings": settings,
            "result": _jsonable(result),
        }
        temporary = cache_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(cache_path)
        return index, payload["result"], None, time.perf_counter() - started, False
    except Exception as exc:
        return index, None, f"{pose['name']}: {type(exc).__name__}: {exc}", time.perf_counter() - started, False


def write_csv(path: Path, rows: Sequence[Mapping[str, object]], columns: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def summarize_dofs(measurements: Sequence[Mapping[str, object]]):
    grouped: Dict[Tuple[str, str], List[Mapping[str, object]]] = defaultdict(list)
    for row in measurements:
        grouped[(str(row["joint"]), str(row["movement"]))].append(row)
    summary = []
    for joint, movement in angle.VERIFIED_DOF_KEYS:
        rows = grouped[(joint, movement)]
        values = np.asarray([float(row["angle_deg"]) for row in rows if row["angle_deg"] is not None])
        within = sum(row["nominal_status"] == "WITHIN ROM" for row in rows)
        outside = sum(row["nominal_status"] == "OUTSIDE ROM" for row in rows)
        missing = len(rows) - len(values)
        summary.append({
            "joint": joint,
            "movement": movement,
            "dof": dof_label(joint, movement),
            "n_poses": len(rows),
            "n_computable": len(values),
            "n_missing": missing,
            "median_deg": float(np.median(values)) if len(values) else None,
            "q1_deg": float(np.percentile(values, 25)) if len(values) else None,
            "q3_deg": float(np.percentile(values, 75)) if len(values) else None,
            "min_deg": float(np.min(values)) if len(values) else None,
            "max_deg": float(np.max(values)) if len(values) else None,
            "within_rom": within,
            "outside_rom": outside,
            "within_rom_pct": 100.0 * within / len(values) if len(values) else None,
            "outside_rom_pct": 100.0 * outside / len(values) if len(values) else None,
        })
    return summary


def summarize_observability(measurements: Sequence[Mapping[str, object]]):
    """Summarize the geometric quality criterion used before verification."""
    grouped: Dict[str, List[float]] = defaultdict(list)
    for row in measurements:
        ratio = row.get("observability_ratio")
        if ratio not in (None, ""):
            grouped[str(row["dof"])].append(float(ratio))
    output = []
    for joint, movement in angle.VERIFIED_DOF_KEYS:
        label = dof_label(joint, movement)
        values = np.asarray(grouped[label], dtype=float)
        output.append({
            "dof": label,
            "n": len(values),
            "minimum_ratio": float(np.min(values)) if len(values) else None,
            "median_ratio": float(np.median(values)) if len(values) else None,
            "below_0_10": int(np.sum(values < 0.10)),
            "below_0_20_primary": int(np.sum(values < angle.MIN_IN_PLANE_PROJECTION_RATIO)),
            "below_0_30": int(np.sum(values < 0.30)),
        })
    return output


def summarize_margin_bins(measurements: Sequence[Mapping[str, object]]):
    computable = [row for row in measurements if row["angle_deg"] is not None]
    counts = Counter(str(row["margin_bin"]) for row in computable)
    total = len(computable)
    return [{
        "margin_bin": label,
        "count": counts[label],
        "percentage": 100.0 * counts[label] / total if total else 0.0,
    } for label in MARGIN_ORDER]


def summarize_handedness(poses, measurements):
    rows = []
    for handedness in ("left", "right"):
        selected_poses = [pose for pose in poses if str(pose["handedness"]).lower() == handedness]
        selected = [row for row in measurements if row["handedness"] == handedness]
        computed = [row for row in selected if row["angle_deg"] is not None]
        within = sum(row["nominal_status"] == "WITHIN ROM" for row in computed)
        outside = sum(row["nominal_status"] == "OUTSIDE ROM" for row in computed)
        rows.append({
            "handedness": handedness.capitalize(),
            "pose_samples": len(selected_poses),
            "unique_hand_ids": len({str(pose["hand_id"]) for pose in selected_poses}),
            "computable_measurements": len(computed),
            "within_rom": within,
            "outside_rom": outside,
            "outside_rom_pct": 100.0 * outside / len(computed) if computed else 0.0,
        })
    return rows


def summarize_verification(verification: Sequence[Mapping[str, object]]):
    counts = Counter(str(row["verification_category"]) for row in verification)
    total = len(verification)
    return [{
        "verification_category": category,
        "count": counts[category],
        "percentage": 100.0 * counts[category] / total if total else 0.0,
    } for category in VERIFICATION_ORDER]


def summarize_verification_by_dof(verification: Sequence[Mapping[str, object]]):
    grouped: Dict[str, List[Mapping[str, object]]] = defaultdict(list)
    for row in verification:
        grouped[str(row["dof"])].append(row)
    output = []
    for joint, movement in angle.VERIFIED_DOF_KEYS:
        label = dof_label(joint, movement)
        rows = grouped[label]
        counts = Counter(str(row["verification_category"]) for row in rows)
        item = {"dof": label, "n": len(rows)}
        for category in VERIFICATION_ORDER:
            item[category] = counts[category]
        output.append(item)
    return output


def summarize_nominal_by_verification(verification: Sequence[Mapping[str, object]]):
    counts = Counter(
        (str(row["nominal_status"]), str(row["verification_category"]))
        for row in verification
    )
    output = []
    for nominal_status in ("WITHIN ROM", "OUTSIDE ROM"):
        total = sum(
            counts[(nominal_status, category)] for category in VERIFICATION_ORDER
        )
        for category in VERIFICATION_ORDER:
            output.append({
                "nominal_status": nominal_status,
                "verification_category": category,
                "count": counts[(nominal_status, category)],
                "total_in_nominal_status": total,
                "percentage_within_nominal_status": (
                    100.0 * counts[(nominal_status, category)] / total
                    if total else 0.0
                ),
            })
    return output


def summarize_outer_z3(verification: Sequence[Mapping[str, object]]):
    counts = Counter(str(row["outer_z3"]) for row in verification)
    total = len(verification)
    return [{
        "outer_z3": status,
        "count": counts[status],
        "percentage": 100.0 * counts[status] / total if total else 0.0,
    } for status in OUTER_STATUS_ORDER]


def summarize_verification_by_handedness(
    verification: Sequence[Mapping[str, object]],
):
    output = []
    for handedness in ("left", "right"):
        rows = [
            row for row in verification
            if str(row["handedness"]).lower() == handedness
        ]
        counts = Counter(str(row["verification_category"]) for row in rows)
        for category in VERIFICATION_ORDER:
            output.append({
                "handedness": handedness.capitalize(),
                "verification_category": category,
                "count": counts[category],
                "total_pose_dof_instances": len(rows),
                "percentage_within_handedness": (
                    100.0 * counts[category] / len(rows) if rows else 0.0
                ),
            })
    return output


def summarize_verification_scope(
    verification: Sequence[Mapping[str, object]],
    full_radius_mm: float,
):
    counts = Counter()
    for row in verification:
        category = str(row["verification_category"])
        radius_text = row.get("selected_local_radius_mm")
        radius = None if radius_text in (None, "") else float(radius_text)
        if category == "VALIDATED CLASSIFICATION REVERSAL":
            label = "VALIDATED NONLINEAR REVERSAL"
        elif category == "LOCALLY ROBUST (EMPIRICAL)":
            label = (
                "ROBUST AT FULL RADIUS (EMPIRICAL)"
                if radius is not None and abs(radius - full_radius_mm) <= 1e-9
                else "ROBUST AT SMALLER LOCAL RADIUS (EMPIRICAL)"
            )
        elif category == "SOLVER UNKNOWN":
            label = "SOLVER UNKNOWN"
        elif category == "EMPIRICAL REMAINDER CONTRADICTED":
            label = "EMPIRICAL REMAINDER CONTRADICTED"
        else:
            label = "INCONCLUSIVE"
        counts[label] += 1
    order = (
        "VALIDATED NONLINEAR REVERSAL",
        "ROBUST AT FULL RADIUS (EMPIRICAL)",
        "ROBUST AT SMALLER LOCAL RADIUS (EMPIRICAL)",
        "INCONCLUSIVE",
        "SOLVER UNKNOWN",
        "EMPIRICAL REMAINDER CONTRADICTED",
    )
    total = len(verification)
    return [{
        "verification_scope": label,
        "count": counts[label],
        "percentage": 100.0 * counts[label] / total if total else 0.0,
    } for label in order]


def distance_bin(distance_deg: float) -> str:
    if distance_deg < 2:
        return "[0, 2)"
    if distance_deg < 5:
        return "[2, 5)"
    if distance_deg < 10:
        return "[5, 10)"
    return ">=10"


def latex_escape(text: object) -> str:
    return str(text).replace("_", r"\_").replace("%", r"\%")


def fmt(value: object, digits: int = 2) -> str:
    if value is None or value == "":
        return "--"
    return f"{float(value):.{digits}f}"


def write_latex_dof_table(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Dataset-wide nominal kinematic coverage across the 102 poses. IQR denotes the interquartile range.}",
        r"\label{tab:dataset_kinematic_coverage}",
        r"\small",
        r"\begin{tabular}{lrrrrr}",
        r"\hline",
        r"\textbf{DOF} & \textbf{Median [IQR] ($^{\circ}$)} & \textbf{Range ($^{\circ}$)} & \textbf{Within ROM} & \textbf{Outside ROM} & \textbf{Missing} \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{latex_escape(row['dof'])} & "
            f"{fmt(row['median_deg'])} [{fmt(row['q1_deg'])}, {fmt(row['q3_deg'])}] & "
            f"[{fmt(row['min_deg'])}, {fmt(row['max_deg'])}] & "
            f"{row['within_rom']} & {row['outside_rom']} & {row['n_missing']} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", r"\end{table*}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex_observability_table(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Sensitivity of geometric observability to the minimum relevant-plane projection ratio across the two angle-defining segments. The primary analysis uses a ratio of 0.20; entries count pose--DOF instances below each candidate threshold.}",
        r"\label{tab:dataset_observability}",
        r"\small",
        r"\begin{tabular}{lrrrrr}",
        r"\hline",
        "\\textbf{DOF} & \\textbf{Minimum} & \\textbf{Median} & \\textbf{$<0.10$} & \\textbf{$<0.20$} & \\textbf{$<0.30$} \\\\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{latex_escape(row['dof'])} & {fmt(row['minimum_ratio'], 3)} & "
            f"{fmt(row['median_ratio'], 3)} & {row['below_0_10']} & "
            f"{row['below_0_20_primary']} & {row['below_0_30']} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", r"\end{table*}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex_margin_table(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    display = {
        "Outside ROM": r"Outside ROM ($m<0$)",
        r"0--<2 deg": r"$0\leq m<2^{\circ}$",
        r"2--<5 deg": r"$2^{\circ}\leq m<5^{\circ}$",
        r"5--<10 deg": r"$5^{\circ}\leq m<10^{\circ}$",
        r">=10 deg": r"$m\geq10^{\circ}$",
    }
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Distribution of the signed margin $m$ to the nearest configured ROM boundary. Negative values denote nominal ROM exceedances.}",
        r"\label{tab:dataset_rom_margins}",
        r"\small",
        r"\begin{tabular}{lrr}",
        r"\hline",
        r"\textbf{ROM-margin category} & \textbf{Measurements} & \textbf{Percentage} \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(f"{display[row['margin_bin']]} & {row['count']} & {row['percentage']:.1f}\\% \\\\ ")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex_verification_table(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    names = {
        "VALIDATED CLASSIFICATION REVERSAL": "Validated classification reversal",
        "LOCALLY ROBUST (EMPIRICAL)": "Locally robust (empirical)",
        "SOLVER UNKNOWN": "Solver unknown",
        "INCONCLUSIVE": "Inconclusive",
        "EMPIRICAL REMAINDER CONTRADICTED": "Empirical remainder contradicted",
    }
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Dataset-level uncertainty-verification outcomes. Categories are mutually exclusive and are separate from nominal ROM status.}",
        r"\label{tab:dataset_verification_outcomes}",
        r"\small",
        r"\begin{tabular}{lrr}",
        r"\hline",
        r"\textbf{Verification outcome} & \textbf{Pose--DOF instances} & \textbf{Percentage} \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(f"{names[row['verification_category']]} & {row['count']} & {row['percentage']:.1f}\\% \\\\ ")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex_outer_z3_table(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Status of the outer Z3 queries over all pose--DOF instances. SAT indicates that the local surrogate admitted a classification reversal, whereas UNSAT excludes a reversal at the selected local radius under the empirical remainder bound. SAT is not counted as a validated reversal unless confirmed in the nonlinear model. NOT RUN denotes instances without a stable or useful local remainder.}",
        r"\label{tab:dataset_outer_z3}",
        r"\small",
        r"\begin{tabular}{lrr}",
        r"\hline",
        r"\textbf{Outer Z3} & \textbf{Count} & \textbf{Percentage} \\",
        r"\hline",
    ]
    for row in rows:
        status = str(row["outer_z3"])
        lines.append(
            f"\\textsc{{{latex_escape(status.lower())}}} & {row['count']} & "
            f"{row['percentage']:.1f}\\% \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex_nominal_verification_table(
    path: Path,
    rows: Sequence[Mapping[str, object]],
) -> None:
    lookup = {
        (str(row["nominal_status"]), str(row["verification_category"])): row
        for row in rows
    }
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Uncertainty-verification outcomes stratified by nominal ROM status. Entries are counts with row percentages in parentheses. A validated reversal means an uncertainty-induced violation for a nominally within-ROM value and an admissible realization for a nominally outside-ROM value.}",
        r"\label{tab:dataset_nominal_by_verification}",
        r"\small",
        r"\begin{tabular}{lrrrrrr}",
        r"\hline",
        r"\textbf{Nominal status} & \textbf{$n$} & \textbf{Validated reversal} & \textbf{Locally robust} & \textbf{Inconclusive} & \textbf{Unknown} & \textbf{Alarm} \\",
        r"\hline",
    ]
    column_categories = (
        "VALIDATED CLASSIFICATION REVERSAL",
        "LOCALLY ROBUST (EMPIRICAL)",
        "INCONCLUSIVE",
        "SOLVER UNKNOWN",
        "EMPIRICAL REMAINDER CONTRADICTED",
    )
    for status in ("WITHIN ROM", "OUTSIDE ROM"):
        cells = []
        for category in column_categories:
            row = lookup[(status, category)]
            cells.append(
                f"{row['count']} ({row['percentage_within_nominal_status']:.1f}\\%)"
            )
        total = lookup[(status, column_categories[0])]["total_in_nominal_status"]
        lines.append(
            f"{latex_escape(status.title().replace('Rom', 'ROM'))} & {total} & "
            + " & ".join(cells)
            + r" \\"
        )
    lines += [r"\hline", r"\end{tabular}", r"\end{table*}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex_verification_by_dof_table(
    path: Path,
    rows: Sequence[Mapping[str, object]],
) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Uncertainty-verification outcomes by degree of freedom. The value $n$ is the number of geometrically observable instances retained from the 102 poses.}",
        r"\label{tab:dataset_verification_by_dof}",
        r"\small",
        r"\begin{tabular}{lrrrrrr}",
        r"\hline",
        r"\textbf{DOF} & \textbf{$n$} & \textbf{Validated reversal} & \textbf{Locally robust} & \textbf{Inconclusive} & \textbf{Unknown} & \textbf{Alarm} \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{latex_escape(row['dof'])} & {row['n']} & "
            f"{row['VALIDATED CLASSIFICATION REVERSAL']} & "
            f"{row['LOCALLY ROBUST (EMPIRICAL)']} & "
            f"{row['INCONCLUSIVE']} & {row['SOLVER UNKNOWN']} & "
            f"{row['EMPIRICAL REMAINDER CONTRADICTED']} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", r"\end{table*}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex_verification_scope_table(
    path: Path,
    rows: Sequence[Mapping[str, object]],
    full_radius_mm: float,
) -> None:
    display = {
        "VALIDATED NONLINEAR REVERSAL": "Validated nonlinear reversal",
        "ROBUST AT FULL RADIUS (EMPIRICAL)": (
            f"Robust at the full {full_radius_mm:g}-mm radius (empirical)"
        ),
        "ROBUST AT SMALLER LOCAL RADIUS (EMPIRICAL)": (
            f"Robust at a selected radius below {full_radius_mm:g} mm (empirical)"
        ),
        "INCONCLUSIVE": "Inconclusive",
        "SOLVER UNKNOWN": "Solver unknown",
        "EMPIRICAL REMAINDER CONTRADICTED": "Empirical remainder contradicted",
    }
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Scope-aware uncertainty-verification outcomes across all pose--DOF instances. Full-radius and smaller-radius robustness are reported separately to avoid overstating local conclusions.}",
        r"\label{tab:dataset_verification_scope}",
        r"\small",
        r"\begin{tabular}{p{8.2cm}rr}",
        r"\hline",
        r"\textbf{Outcome} & \textbf{Count} & \textbf{Percentage} \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{display[str(row['verification_scope'])]} & {row['count']} & "
            f"{row['percentage']:.1f}\\% \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", r"\end{table*}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_figure(fig, output_dir: Path, stem: str) -> None:
    load_plotting()
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_dof_distributions(measurements, output_dir: Path) -> None:
    load_plotting()
    labels = [dof_label(*key) for key in angle.VERIFIED_DOF_KEYS]
    grouped = defaultdict(list)
    for row in measurements:
        if row["angle_deg"] is not None:
            grouped[row["dof"]].append(float(row["angle_deg"]))
    data = [grouped[label] for label in labels]
    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    positions = np.arange(1, len(labels) + 1)
    for position, (joint, movement) in zip(positions, angle.VERIFIED_DOF_KEYS):
        lower, upper = angle.rom_interval(joint, movement)
        ax.hlines(position, lower, upper, color="#80A88E", linewidth=7, alpha=0.45, zorder=0)
    boxes = ax.boxplot(
        data,
        orientation="horizontal",
        positions=positions,
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#17324D", "linewidth": 1.5},
    )
    for box in boxes["boxes"]:
        box.set(facecolor="#79A9D1", edgecolor="#315E7D", alpha=0.8)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.axvline(0, color="#666666", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Nominal joint angle (°)")
    ax.set_title("Angle distributions across 102 poses")
    ax.grid(axis="x", color="#E5E7E9", linewidth=0.7)
    ax.legend(
        handles=[
            Line2D([0], [0], color="#80A88E", linewidth=7, alpha=0.55, label="Configured ROM interval"),
            Line2D([0], [0], color="#315E7D", linewidth=7, alpha=0.8, label="Observed IQR"),
        ],
        loc="lower right",
        frameon=False,
    )
    fig.tight_layout()
    save_figure(fig, output_dir, "figure_S1_angle_distributions")


def plot_margin_bins(rows, output_dir: Path) -> None:
    load_plotting()
    labels = ["Outside\nROM", "[0°, 2°)", "[2°, 5°)", "[5°, 10°)", "≥10°"]
    counts = [int(row["count"]) for row in rows]
    percentages = [float(row["percentage"]) for row in rows]
    colors = ["#B95D5D", "#D99A55", "#E2BC66", "#83A98A", "#4F8063"]
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    bars = ax.bar(labels, counts, color=colors, edgecolor="white")
    ax.set_ylabel("Pose--DOF measurements")
    ax.set_xlabel("Signed distance to nearest ROM boundary (°)")
    ax.set_title("Dataset-wide ROM-boundary margins")
    ax.spines[["top", "right"]].set_visible(False)
    for bar, count, percentage in zip(bars, counts, percentages):
        ax.text(bar.get_x() + bar.get_width() / 2, count, f"{count}\n({percentage:.1f}%)", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(counts) * 1.15 if counts else 1)
    fig.tight_layout()
    save_figure(fig, output_dir, "figure_S2_rom_margin_counts")


def plot_outside_by_dof(rows, output_dir: Path) -> None:
    load_plotting()
    labels = [str(row["dof"]) for row in rows]
    values = [float(row["outside_rom_pct"] or 0.0) for row in rows]
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    y = np.arange(len(labels))
    bars = ax.barh(y, values, color="#A85454")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Nominal measurements outside configured ROM (%)")
    ax.set_title("Nominal ROM exceedances by DOF")
    ax.grid(axis="x", color="#E5E7E9", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    for bar, value in zip(bars, values):
        ax.text(value + 1, bar.get_y() + bar.get_height() / 2, f"{value:.1f}%", va="center", fontsize=8)
    fig.tight_layout()
    save_figure(fig, output_dir, "figure_S3_nominal_exceedances_by_dof")


def plot_verification_outcomes(rows, output_dir: Path) -> None:
    load_plotting()
    labels = [
        "Validated\nreversal",
        "Locally\nrobust",
        "Solver\nunknown",
        "Inconclusive",
        "Remainder\ncontradicted",
    ]
    counts = [int(row["count"]) for row in rows]
    percentages = [float(row["percentage"]) for row in rows]
    colors = [VERIFICATION_COLORS[category] for category in VERIFICATION_ORDER]
    fig, ax = plt.subplots(figsize=(7.4, 4.7))
    bars = ax.bar(labels, counts, color=colors, edgecolor="white")
    ax.set_ylabel("Pose--DOF instances")
    ax.set_title("Dataset-level uncertainty-verification outcomes")
    ax.spines[["top", "right"]].set_visible(False)
    for bar, count, percentage in zip(bars, counts, percentages):
        ax.text(bar.get_x() + bar.get_width() / 2, count, f"{count}\n({percentage:.1f}%)", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(counts) * 1.15 if counts else 1)
    fig.tight_layout()
    save_figure(fig, output_dir, "figure_S4_overall_verification_outcomes")


def plot_verification_by_dof(rows, output_dir: Path) -> None:
    load_plotting()
    labels = [str(row["dof"]) for row in rows]
    y = np.arange(len(labels))
    left = np.zeros(len(labels))
    fig, ax = plt.subplots(figsize=(9.0, 7.3))
    short_names = {
        "VALIDATED CLASSIFICATION REVERSAL": "Validated reversal",
        "LOCALLY ROBUST (EMPIRICAL)": "Locally robust",
        "SOLVER UNKNOWN": "Solver unknown",
        "INCONCLUSIVE": "Inconclusive",
        "EMPIRICAL REMAINDER CONTRADICTED": "Remainder contradicted",
    }
    for category in VERIFICATION_ORDER:
        values = np.asarray([
            100.0 * int(row[category]) / int(row["n"]) if int(row["n"]) else 0.0
            for row in rows
        ])
        ax.barh(
            y,
            values,
            left=left,
            label=short_names[category],
            color=VERIFICATION_COLORS[category],
            edgecolor="white",
        )
        left += values
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Pose–DOF instances within each DOF (%)")
    ax.set_title("Uncertainty-verification outcomes by DOF")
    ax.legend(frameon=False, bbox_to_anchor=(0.5, -0.12), loc="upper center", ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, output_dir, "figure_S5_stacked_outcomes_by_dof")


def plot_margin_vs_verification(verification, output_dir: Path) -> None:
    load_plotting()
    totals = Counter(str(row["margin_bin"]) for row in verification)
    cross = Counter((str(row["margin_bin"]), str(row["verification_category"])) for row in verification)
    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    x = np.arange(len(MARGIN_ORDER))
    bottom = np.zeros(len(MARGIN_ORDER))
    short_names = {
        "VALIDATED CLASSIFICATION REVERSAL": "Validated reversal",
        "LOCALLY ROBUST (EMPIRICAL)": "Locally robust",
        "SOLVER UNKNOWN": "Solver unknown",
        "INCONCLUSIVE": "Inconclusive",
        "EMPIRICAL REMAINDER CONTRADICTED": "Remainder contradicted",
    }
    for category in VERIFICATION_ORDER:
        values = np.asarray([
            100.0 * cross[(margin, category)] / totals[margin] if totals[margin] else 0.0
            for margin in MARGIN_ORDER
        ])
        ax.bar(
            x,
            values,
            bottom=bottom,
            label=short_names[category],
            color=VERIFICATION_COLORS[category],
            edgecolor="white",
        )
        bottom += values
    ax.set_xticks(x, ["Outside\nROM", "[0°, 2°)", "[2°, 5°)", "[5°, 10°)", "≥10°"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Verification outcomes within margin category (%)")
    ax.set_xlabel("Signed distance to nearest ROM boundary (°)")
    ax.set_title("ROM-boundary margin and uncertainty outcome")
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, output_dir, "figure_S6_combined_margin_outcomes")


def plot_nominal_decision_refinement(
    rows: Sequence[Mapping[str, object]],
    output_dir: Path,
) -> None:
    """Grouped bars for the two directions of nominal-decision refinement."""
    load_plotting()
    lookup = {
        (str(row["nominal_status"]), str(row["verification_category"])): row
        for row in rows
    }
    panels = (
        (
            "(a) Nominally within ROM\nReversal = uncertainty-induced violation",
            "WITHIN ROM",
            ("Validated\nviolation", "Locally robust\nwithin ROM", "Inconclusive"),
        ),
        (
            "(b) Nominally outside ROM\nReversal = admissible return to ROM",
            "OUTSIDE ROM",
            ("Validated return\nto ROM", "Locally robust\noutside ROM", "Inconclusive"),
        ),
    )
    categories = (
        "VALIDATED CLASSIFICATION REVERSAL",
        "LOCALLY ROBUST (EMPIRICAL)",
        "INCONCLUSIVE",
    )
    colors = [VERIFICATION_COLORS[category] for category in categories]
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 7.0), sharey=True)
    for ax, (title, status, segment_names) in zip(axes, panels):
        total = int(lookup[(status, categories[0])]["total_in_nominal_status"])
        x = np.arange(len(categories))
        percentages = []
        counts = []
        for category in categories:
            row = lookup[(status, category)]
            percentages.append(float(row["percentage_within_nominal_status"]))
            counts.append(int(row["count"]))
        bars = ax.bar(x, percentages, color=colors, width=0.62, edgecolor="white")
        for bar, count, percentage in zip(bars, counts, percentages):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                percentage + 1.5,
                f"{count} ({percentage:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_xticks(x, segment_names)
        ax.set_ylim(0, 60)
        ax.set_ylabel("Pose–DOF instances (%)")
        ax.set_title(f"{title}; n={total}", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#D5D8DC", linewidth=0.7)
        ax.set_axisbelow(True)
    fig.suptitle("How uncertainty-aware reasoning refines nominal ROM decisions")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_figure(fig, output_dir, "figure_1_decision_refinement")


def plot_boundary_distance_outcomes(
    verification: Sequence[Mapping[str, object]],
    output_dir: Path,
) -> None:
    """Separate distance-inside and distance-outside ROM interpretations."""
    load_plotting()
    bins = ("[0, 2)", "[2, 5)", "[5, 10)", ">=10")
    categories = (
        "VALIDATED CLASSIFICATION REVERSAL",
        "LOCALLY ROBUST (EMPIRICAL)",
        "INCONCLUSIVE",
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9), sharey=True)
    specifications = (
        (
            "WITHIN ROM",
            "(a) Nominally within ROM\nReversal = uncertainty-induced violation",
            "Distance inside the ROM boundary (°)",
        ),
        (
            "OUTSIDE ROM",
            "(b) Nominally outside ROM\nReversal = admissible return to ROM",
            "Distance outside the ROM boundary (°)",
        ),
    )
    short_names = {
        "VALIDATED CLASSIFICATION REVERSAL": "Validated reversal",
        "LOCALLY ROBUST (EMPIRICAL)": "Locally robust",
        "INCONCLUSIVE": "Inconclusive",
    }
    for ax, (status, title, xlabel) in zip(axes, specifications):
        selected = [
            row for row in verification if str(row["nominal_status"]) == status
        ]
        totals = Counter()
        cross = Counter()
        for row in selected:
            signed_margin = float(row["signed_rom_margin_deg"])
            distance = signed_margin if status == "WITHIN ROM" else -signed_margin
            group = distance_bin(max(0.0, distance))
            totals[group] += 1
            cross[(group, str(row["verification_category"]))] += 1
        x = np.arange(len(bins))
        width = 0.25
        offsets = (-width, 0.0, width)
        for category, offset in zip(categories, offsets):
            counts = np.asarray([cross[(group, category)] for group in bins])
            values = np.asarray([
                100.0 * count / totals[group] if totals[group] else 0.0
                for group, count in zip(bins, counts)
            ])
            bars = ax.bar(
                x + offset,
                values,
                width=width,
                color=VERIFICATION_COLORS[category],
                edgecolor="white",
                label=short_names[category],
            )
            for bar, count, value in zip(bars, counts, values):
                if count:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + 1.5,
                        f"{value:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )
        tick_labels = [
            f"[0°, 2°)\nn={totals['[0, 2)']}",
            f"[2°, 5°)\nn={totals['[2, 5)']}",
            f"[5°, 10°)\nn={totals['[5, 10)']}",
            f"≥10°\nn={totals['>=10']}",
        ]
        ax.set_xticks(x, tick_labels)
        ax.set_ylim(0, 112)
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E5E7E9", linewidth=0.7)
    axes[0].set_ylabel("Verification outcomes within distance bin (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=3)
    fig.suptitle("ROM-boundary distance and uncertainty-verification outcome", y=1.02)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    save_figure(fig, output_dir, "figure_2_boundary_distance_outcomes")


def plot_dof_outcome_heatmap(rows, output_dir: Path) -> None:
    load_plotting()
    categories = (
        "VALIDATED CLASSIFICATION REVERSAL",
        "LOCALLY ROBUST (EMPIRICAL)",
        "INCONCLUSIVE",
    )
    labels = [str(row["dof"]) for row in rows]
    values = np.asarray([
        [100.0 * int(row[category]) / int(row["n"]) for category in categories]
        for row in rows
    ])
    fig, ax = plt.subplots(figsize=(7.7, 7.2))
    image = ax.imshow(values, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_xticks(
        np.arange(3),
        ["Validated\nreversal", "Locally\nrobust", "Inconclusive"],
    )
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            ax.text(
                j,
                i,
                f"{value:.1f}%",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value >= 55 else "#17202A",
            )
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.03)
    colorbar.set_label("Pose–DOF instances (%)")
    ax.set_title("Uncertainty-verification outcomes by degree of freedom")
    ax.tick_params(length=0)
    fig.tight_layout()
    save_figure(fig, output_dir, "figure_S7_outcomes_by_dof_heatmap")


def plot_outer_z3_by_selected_radius(
    verification: Sequence[Mapping[str, object]],
    output_dir: Path,
) -> None:
    """Screenshot-style grouped counts without implying a repeated-radius sweep."""
    load_plotting()
    radius_order = ("0.25", "0.5", "1.0", "2.0", "No stable radius")
    radius_labels = ("0.25", "0.50", "1.00", "2.00", "No stable\nradius")
    status_order = ("SAT", "UNSAT", "NOT_RUN")
    status_labels = {"SAT": "SAT", "UNSAT": "UNSAT", "NOT_RUN": "Not run"}
    colors = {"SAT": "#2878B5", "UNSAT": "#F28E2B", "NOT_RUN": "#A7ADB4"}
    fig, axes = plt.subplots(2, 1, figsize=(10.0, 7.6), sharex=True)
    specifications = (
        ("fe", "(a) Flexion–extension DOFs (14 per pose)"),
        ("aa", "(b) Abduction–adduction DOF (thumb MCP only)"),
    )
    x = np.arange(len(radius_order))
    width = 0.24
    offsets = (-width, 0.0, width)
    for ax, (movement, title) in zip(axes, specifications):
        selected = [row for row in verification if str(row["movement"]) == movement]
        counts = Counter()
        for row in selected:
            radius_value = row.get("selected_local_radius_mm")
            radius = (
                "No stable radius"
                if radius_value in (None, "")
                else str(float(radius_value))
            )
            counts[(radius, str(row["outer_z3"]))] += 1
        for status, offset in zip(status_order, offsets):
            values = [counts[(radius, status)] for radius in radius_order]
            bars = ax.bar(
                x + offset,
                values,
                width=width,
                color=colors[status],
                label=status_labels[status],
            )
            for bar, value in zip(bars, values):
                if value:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value,
                        str(value),
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
        ax.set_ylabel("Pose–DOF instances")
        ax.set_title(f"{title}; n={len(selected)}", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#D5D8DC", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper left")
    axes[-1].set_xticks(x, radius_labels)
    axes[-1].set_xlabel("Selected landmark-uncertainty radius (mm)")
    fig.suptitle(
        "Outer Z3 status at the adaptively selected local radius\n"
        "Each pose–DOF instance contributes to one radius group",
        y=1.01,
    )
    fig.tight_layout()
    save_figure(fig, output_dir, "figure_3_outer_z3_by_selected_radius")


def write_results_summary(
    path: Path,
    poses,
    measurements,
    dof_summary,
    margin_summary,
    verification_summary=None,
    outer_summary=None,
) -> None:
    computable = [row for row in measurements if row["angle_deg"] is not None]
    within = sum(row["nominal_status"] == "WITHIN ROM" for row in computable)
    outside = sum(row["nominal_status"] == "OUTSIDE ROM" for row in computable)
    hands = Counter(str(pose["handedness"]).lower() for pose in poses)
    unique_hands = {
        hand: len({str(pose["hand_id"]) for pose in poses if str(pose["handedness"]).lower() == hand})
        for hand in ("left", "right")
    }
    lines = [
        "102-POSE DATASET ANALYSIS SUMMARY",
        f"Pipeline: {angle.METHOD_VERSION}",
        f"Pose samples: {len(poses)} ({hands['left']} left, {hands['right']} right)",
        f"Unique hand IDs: {unique_hands['left'] + unique_hands['right']} ({unique_hands['left']} left, {unique_hands['right']} right)",
        f"Expected pose--DOF instances: {len(poses) * len(angle.VERIFIED_DOF_KEYS)}",
        f"Computable pose--DOF instances: {len(computable)}",
        f"Not observable under the projection criterion: {len(measurements) - len(computable)}",
        f"Nominally within configured ROM: {within} ({100.0 * within / len(computable):.1f}%)" if computable else "Nominally within configured ROM: --",
        f"Nominally outside configured ROM: {outside} ({100.0 * outside / len(computable):.1f}%)" if computable else "Nominally outside configured ROM: --",
        "",
        "SIGNED ROM-MARGIN DISTRIBUTION",
    ]
    for row in margin_summary:
        lines.append(f"{row['margin_bin']}: {row['count']} ({row['percentage']:.1f}%)")
    if verification_summary is not None:
        lines += ["", "UNCERTAINTY-VERIFICATION OUTCOMES"]
        for row in verification_summary:
            lines.append(f"{row['verification_category']}: {row['count']} ({row['percentage']:.1f}%)")
    if outer_summary is not None:
        lines += ["", "OUTER Z3 QUERY STATUS"]
        for row in outer_summary:
            lines.append(f"{row['outer_z3']}: {row['count']} ({row['percentage']:.1f}%)")
    lines += [
        "",
        "Interpretation note: dataset coverage and internal consistency do not establish measurement accuracy against an external ground truth.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def dataset_digest(poses: Sequence[Mapping[str, object]]) -> str:
    digest = hashlib.sha256()
    for pose in poses:
        digest.update(str(pose["name"]).encode("utf-8"))
        digest.update(str(pose["frame"]).encode("utf-8"))
        digest.update(str(pose["hand_id"]).encode("utf-8"))
        digest.update(str(pose["handedness"]).encode("utf-8"))
        digest.update(np.asarray(pose["points"], dtype=np.float64).tobytes())
    return digest.hexdigest()


def write_run_metadata(
    path: Path,
    poses: Sequence[Mapping[str, object]],
    full_z3: bool,
    include_whole_hand: bool,
) -> None:
    hands = Counter(str(pose["handedness"]).lower() for pose in poses)
    unique_hands = len({
        (str(pose["handedness"]).lower(), str(pose["hand_id"]))
        for pose in poses
    })
    metadata = {
        "script_version": SCRIPT_VERSION,
        "angle_method_version": angle.METHOD_VERSION,
        "dataset_sha256": dataset_digest(poses),
        "pose_samples": len(poses),
        "left_pose_samples": hands["left"],
        "right_pose_samples": hands["right"],
        "unique_hand_ids_with_handedness": unique_hands,
        "verified_dofs_per_pose": len(angle.VERIFIED_DOF_KEYS),
        "minimum_in_plane_projection_ratio": angle.MIN_IN_PLANE_PROJECTION_RATIO,
        "aa_sign_convention": angle.AA_SIGN_CONVENTION,
        "full_z3_enabled": bool(full_z3),
        "whole_hand_enabled": bool(include_whole_hand),
        "scientific_settings": (
            scientific_settings(include_whole_hand) if full_z3 else None
        ),
    }
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_package_readme(
    path: Path,
    poses: Sequence[Mapping[str, object]],
    measurements: Sequence[Mapping[str, object]],
    verification_summary,
    outer_summary,
    scope_summary,
) -> None:
    computable = [row for row in measurements if row["angle_deg"] is not None]
    within = sum(row["nominal_status"] == "WITHIN ROM" for row in computable)
    outside = sum(row["nominal_status"] == "OUTSIDE ROM" for row in computable)
    lines = [
        "# 102-pose hand-analysis results",
        "",
        "This directory is the result package generated by "
        "[`102final.py`](../102final.py). "
        "Summary outputs are separated from supplementary diagnostics, "
        "and instance-level data are separated from aggregate summaries.",
        "",
        "## Headline results",
        "",
        f"- Pose samples: {len(poses)}",
        f"- Computable pose–DOF measurements: {len(computable)}",
        f"- Geometrically unobservable pose–DOF measurements: {len(measurements) - len(computable)}",
        f"- Within configured ROM: {within} ({100.0 * within / len(computable):.1f}%)",
        f"- Outside configured ROM: {outside} ({100.0 * outside / len(computable):.1f}%)",
    ]
    if verification_summary is not None:
        verification_lookup = {
            str(row["verification_category"]): row for row in verification_summary
        }
        lines += [
            f"- Validated nonlinear reversals: {verification_lookup['VALIDATED CLASSIFICATION REVERSAL']['count']} "
            f"({verification_lookup['VALIDATED CLASSIFICATION REVERSAL']['percentage']:.1f}%)",
            f"- Locally robust (empirical): {verification_lookup['LOCALLY ROBUST (EMPIRICAL)']['count']} "
            f"({verification_lookup['LOCALLY ROBUST (EMPIRICAL)']['percentage']:.1f}%)",
            f"- Inconclusive: {verification_lookup['INCONCLUSIVE']['count']} "
            f"({verification_lookup['INCONCLUSIVE']['percentage']:.1f}%)",
            "",
            "## Summary outputs",
            "",
            "1. [`figure_1_decision_refinement.pdf`](figures/main/figure_1_decision_refinement.pdf) — grouped bars separating uncertainty-induced violations from admissible returns to ROM.",
            "2. [`figure_2_boundary_distance_outcomes.pdf`](figures/main/figure_2_boundary_distance_outcomes.pdf) — grouped bars relating distance inside/outside ROM to the verification outcome.",
            "3. [`figure_3_outer_z3_by_selected_radius.pdf`](figures/main/figure_3_outer_z3_by_selected_radius.pdf) — SAT/UNSAT/not-run counts at the adaptively selected landmark radius.",
            "4. [`table_1_nominal_decision_refinement.tex`](tables/main/table_1_nominal_decision_refinement.tex) — principal decision-refinement table.",
            "5. [`table_2_verification_scope.tex`](tables/main/table_2_verification_scope.tex) — separates full-radius from smaller-radius robustness.",
        ]
    lines += [
        "",
        "## Directory map",
        "",
        "- `figures/main/`: summary figures.",
        "- `figures/supplementary/`: descriptive and diagnostic figures.",
        "- `tables/main/`: concise LaTeX summary tables.",
        "- `tables/supplementary/`: full descriptive and solver-status tables.",
        "- `data/instances/`: one row per pose–DOF instance.",
        "- `data/summaries/`: aggregate CSV files used to create tables and figures.",
        "- `summary/`: human-readable results and reproducibility metadata.",
        "- `cache/`: resumable computational cache; intentionally ignored by Git.",
        "",
        "## Interpretation rules",
        "",
        "- A validated reversal is confirmed using the original nonlinear angle model.",
        "- Outer-Z3 SAT is only surrogate feasibility and is not automatically a validated reversal.",
        "- Outer-Z3 UNSAT applies at the recorded selected local radius under the empirical remainder bound.",
        "- Flexion/extension and MCP-AA values are reported only when both angle-defining segments have a projection ratio of at least 0.20 in the relevant rotation plane.",
        "- Abduction/adduction signs are normalized across anatomically mirrored left and right hands.",
        "- Dataset coverage and internal consistency do not establish accuracy against external ground truth.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "python -m analyses.dataset_102.102final --data-dir /path/to/102_pose_dataset --full-z3 --workers 4",
        "```",
        "",
        "Compatible per-pose results are reused from `cache/`; use `--force` only when a deliberate full recomputation is required.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_file_manifest(root: Path) -> None:
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "cache" in path.relative_to(root).parts:
            continue
        relative = path.relative_to(root)
        if relative.name == "file_manifest.csv":
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append({
            "path": str(relative),
            "size_bytes": path.stat().st_size,
            "sha256": digest,
        })
    write_csv(root / "file_manifest.csv", rows, ("path", "size_bytes", "sha256"))


def run_nominal(poses, layout: Mapping[str, Path], make_plots: bool):
    measurements = []
    for pose in poses:
        _, _, _, _, rows = nominal_measurements(pose)
        measurements.extend(rows)
    dof_summary = summarize_dofs(measurements)
    observability_summary = summarize_observability(measurements)
    margin_summary = summarize_margin_bins(measurements)
    handedness_summary = summarize_handedness(poses, measurements)

    write_csv(layout["data_instances"] / "nominal_measurements.csv", measurements, (
        "pose", "frame", "hand_id", "handedness", "joint", "movement", "dof",
        "angle_deg", "rom_lower_deg", "rom_upper_deg", "nominal_status",
        "measurement_status", "observability_ratio", "observability_threshold",
        "signed_rom_margin_deg", "margin_bin",
    ))
    write_csv(layout["data_summaries"] / "dof_kinematic_summary.csv", dof_summary, tuple(dof_summary[0].keys()))
    write_csv(layout["data_summaries"] / "observability_by_dof.csv", observability_summary, tuple(observability_summary[0].keys()))
    write_csv(layout["data_summaries"] / "rom_margin_summary.csv", margin_summary, tuple(margin_summary[0].keys()))
    write_csv(layout["data_summaries"] / "handedness_summary.csv", handedness_summary, tuple(handedness_summary[0].keys()))
    write_latex_dof_table(
        layout["tables_supplementary"] / "table_S1_dof_kinematic_coverage.tex",
        dof_summary,
    )
    write_latex_margin_table(
        layout["tables_supplementary"] / "table_S2_rom_margin_summary.tex",
        margin_summary,
    )
    write_latex_observability_table(
        layout["tables_supplementary"] / "table_S6_observability_by_dof.tex",
        observability_summary,
    )
    if make_plots:
        plot_dof_distributions(measurements, layout["figures_supplementary"])
        plot_margin_bins(margin_summary, layout["figures_supplementary"])
        plot_outside_by_dof(dof_summary, layout["figures_supplementary"])
    return measurements, dof_summary, margin_summary


def run_full_z3(
    poses,
    layout: Mapping[str, Path],
    workers: int,
    include_whole_hand: bool,
    force: bool,
    make_plots: bool,
):
    cache_dir = layout["cache"] / ("with_whole_hand" if include_whole_hand else "per_dof")
    cache_dir.mkdir(parents=True, exist_ok=True)
    settings = scientific_settings(include_whole_hand)
    jobs = [
        (index, pose, include_whole_hand, str(cache_dir), settings, force)
        for index, pose in enumerate(poses, start=1)
    ]
    results: Dict[int, Mapping[str, object]] = {}
    errors = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        future_to_job = {executor.submit(process_full_pose_job, job): job for job in jobs}
        for completed, future in enumerate(
            concurrent.futures.as_completed(future_to_job), start=1
        ):
            index, result, error, elapsed, cached = future.result()
            if error:
                errors.append(error)
                print(
                    f"[{completed}/{len(poses)}] pose {index} ERROR after "
                    f"{elapsed:.1f}s: {error}",
                    flush=True,
                )
            else:
                results[index] = result
                source = "cache" if cached else "computed"
                print(
                    f"[{completed}/{len(poses)}] pose {index} {source} in "
                    f"{elapsed:.1f}s",
                    flush=True,
                )

    if errors:
        error_path = layout["summary"] / "errors.txt"
        error_path.write_text("\n".join(errors) + "\n", encoding="utf-8")
        raise RuntimeError(f"{len(errors)} pose(s) failed; see {error_path}")

    ordered = [results[index] for index in range(1, len(poses) + 1)]
    measurements = [row for result in ordered for row in result["measurements"]]
    verification = [row for result in ordered for row in result["verification"]]
    verification_summary = summarize_verification(verification)
    by_dof = summarize_verification_by_dof(verification)
    nominal_cross = summarize_nominal_by_verification(verification)
    outer_summary = summarize_outer_z3(verification)
    handedness_verification = summarize_verification_by_handedness(verification)
    scope_summary = summarize_verification_scope(
        verification, angle.DEFAULT_LANDMARK_RADIUS_MM
    )

    write_csv(layout["data_instances"] / "verification_instances.csv", verification, (
        "pose", "frame", "hand_id", "handedness", "joint", "movement", "dof",
        "nominal_angle_deg", "rom_lower_deg", "rom_upper_deg", "nominal_status",
        "signed_rom_margin_deg", "margin_bin", "selected_local_radius_mm",
        "empirical_remainder_deg", "outer_z3", "inner_z3", "evidence_source",
        "uncertainty_result", "verification_category", "exact_witness_angle_deg",
        "exact_witness_radius_mm", "nominal_observability_ratio",
        "exact_witness_observability_ratio", "soundness_alarm",
    ))
    write_csv(layout["data_summaries"] / "verification_outcomes.csv", verification_summary, tuple(verification_summary[0].keys()))
    write_csv(layout["data_summaries"] / "verification_by_dof.csv", by_dof, tuple(by_dof[0].keys()))
    write_csv(layout["data_summaries"] / "nominal_by_verification.csv", nominal_cross, tuple(nominal_cross[0].keys()))
    write_csv(layout["data_summaries"] / "outer_z3_status.csv", outer_summary, tuple(outer_summary[0].keys()))
    write_csv(layout["data_summaries"] / "verification_scope.csv", scope_summary, tuple(scope_summary[0].keys()))
    write_csv(
        layout["data_summaries"] / "verification_by_handedness.csv",
        handedness_verification,
        tuple(handedness_verification[0].keys()),
    )
    write_latex_verification_table(
        layout["tables_supplementary"] / "table_S5_overall_verification_outcomes.tex",
        verification_summary,
    )
    write_latex_outer_z3_table(
        layout["tables_supplementary"] / "table_S3_outer_z3_status.tex",
        outer_summary,
    )
    write_latex_nominal_verification_table(
        layout["tables_main"] / "table_1_nominal_decision_refinement.tex",
        nominal_cross,
    )
    write_latex_verification_by_dof_table(
        layout["tables_supplementary"] / "table_S4_verification_by_dof.tex",
        by_dof,
    )
    write_latex_verification_scope_table(
        layout["tables_main"] / "table_2_verification_scope.tex",
        scope_summary,
        angle.DEFAULT_LANDMARK_RADIUS_MM,
    )

    if include_whole_hand:
        whole_hand_rows = []
        for result in ordered:
            if result["whole_hand"] is not None:
                whole_hand_rows.append({**result["pose"], **result["whole_hand"]})
        if whole_hand_rows:
            columns = tuple(whole_hand_rows[0].keys())
            write_csv(layout["data_summaries"] / "whole_hand_summary.csv", whole_hand_rows, columns)
    if make_plots:
        plot_nominal_decision_refinement(nominal_cross, layout["figures_main"])
        plot_boundary_distance_outcomes(verification, layout["figures_main"])
        plot_outer_z3_by_selected_radius(verification, layout["figures_main"])
        plot_verification_outcomes(
            verification_summary, layout["figures_supplementary"]
        )
        plot_verification_by_dof(by_dof, layout["figures_supplementary"])
        plot_margin_vs_verification(
            verification, layout["figures_supplementary"]
        )
        plot_dof_outcome_heatmap(by_dof, layout["figures_supplementary"])
    return measurements, verification_summary, outer_summary, scope_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fast, resumable analysis and result reporting for 102 hand poses"
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--default-handedness", choices=("left", "right"), default="right")
    parser.add_argument("--max-poses", type=int, default=None, help="Optional small test subset")
    parser.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    parser.add_argument("--full-z3", action="store_true", help="Run cached per-DOF uncertainty verification")
    parser.add_argument(
        "--include-whole-hand",
        action="store_true",
        help="Also run whole-hand cardinality analysis (requires --full-z3 and is slower)",
    )
    parser.add_argument("--force", action="store_true", help="Ignore compatible per-pose caches")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.include_whole_hand and not args.full_z3:
        parser.error("--include-whole-hand requires --full-z3")
    if args.max_poses is not None and args.max_poses <= 0:
        parser.error("--max-poses must be positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")

    angle.run_sign_convention_self_test()
    angle.run_observability_self_test()

    started = time.perf_counter()
    layout = prepare_output_layout(args.output_dir)
    poses = load_dataset(args.data_dir, args.default_handedness, args.max_poses)
    if not poses:
        raise RuntimeError(f"No .json, .txt or numeric .npy poses found in {args.data_dir}")
    print(f"Loaded {len(poses)} poses from {args.data_dir}", flush=True)

    measurements, dof_summary, margin_summary = run_nominal(
        poses, layout, not args.no_plots
    )
    verification_summary = None
    outer_summary = None
    scope_summary = None
    if args.full_z3:
        print(
            f"Running cached per-DOF Z3 verification with {args.workers} worker(s)"
            + (" plus whole-hand cardinality" if args.include_whole_hand else ""),
            flush=True,
        )
        measurements, verification_summary, outer_summary, scope_summary = run_full_z3(
            poses,
            layout,
            min(args.workers, len(poses)),
            args.include_whole_hand,
            args.force,
            not args.no_plots,
        )

    elapsed = time.perf_counter() - started
    write_results_summary(
        layout["summary"] / "results_summary.txt",
        poses,
        measurements,
        dof_summary,
        margin_summary,
        verification_summary,
        outer_summary,
    )
    write_run_metadata(
        layout["summary"] / "run_metadata.json",
        poses,
        args.full_z3,
        args.include_whole_hand,
    )
    write_package_readme(
        layout["root"] / "README.md",
        poses,
        measurements,
        verification_summary,
        outer_summary,
        scope_summary,
    )
    write_file_manifest(layout["root"])
    print(f"Completed in {elapsed:.1f}s", flush=True)
    print(f"Results: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
