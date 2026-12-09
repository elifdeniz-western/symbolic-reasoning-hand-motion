from __future__ import annotations

# Neutral-to-target kinematic activation and co-movement analysis.
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from project_paths import ROOT

import numpy as np
from hand_kinematics import Angle_calculation as angle


# =============================================================================
# 1. Experiment definition
# =============================================================================

FINGER_ORDER = ("T", "I", "M", "R", "L")
LONG_FINGERS = ("I", "M", "R", "L")
FINGER_NAMES = {"T": "Thumb", "I": "Index", "M": "Middle", "R": "Ring", "L": "Little"}

FLEXION_KEYS = {
    "T": (("thumb_mcp", "fe"), ("thumb_ip", "fe")),
    "I": (("index_mcp", "fe"), ("index_pip", "fe"), ("index_dip", "fe")),
    "M": (("middle_mcp", "fe"), ("middle_pip", "fe"), ("middle_dip", "fe")),
    "R": (("ring_mcp", "fe"), ("ring_pip", "fe"), ("ring_dip", "fe")),
    "L": (("little_mcp", "fe"), ("little_pip", "fe"), ("little_dip", "fe")),
}
ALL_FLEXION_KEYS = tuple(key for f in FINGER_ORDER for key in FLEXION_KEYS[f])

HANDEDNESS = "right"
# Keep the neutral-to-target analysis on the same uncertainty and numerical
# settings as the final angle/ROM implementation.
FULL_RADIUS_MM = angle.DEFAULT_LANDMARK_RADIUS_MM
SEGMENT_TOLERANCE_MM = angle.DEFAULT_SEGMENT_LENGTH_TOLERANCE_MM
LOCAL_RADII_MM = angle.DEFAULT_ADAPTIVE_SURROGATE_RADII_MM
TARGET_ACTIVATION_DEG = 5.0
THUMB_ACTIVATION_DEG = 5.0
COMOVEMENT_DEG = 5.0
SENSITIVITY_THRESHOLDS_DEG = (2.5, 5.0, 7.5, 10.0)
Z3_TIMEOUT_MS = angle.FULL_ANALYSIS_TIMEOUT_MS
Z3_UNKNOWN_RETRY_MULTIPLIER = 2
Z3_RETRY_TIMEOUT_MS = max(Z3_TIMEOUT_MS + 1, int(round(Z3_TIMEOUT_MS * Z3_UNKNOWN_RETRY_MULTIPLIER)))
# A final long retry makes raw QF_LRA status reporting less sensitive to
# transient solver timing.  Scientific repeatability is still based on the
# final evidence category, not on the route the solver took to reach it.
Z3_FINAL_RETRY_TIMEOUT_MS = max(
    Z3_RETRY_TIMEOUT_MS + 1,
    int(angle.FULL_ANALYSIS_GLOBAL_BOUNDARY_TIMEOUT_MS),
)
# Any outer query still UNKNOWN after parallel verification is rerun after the
# worker pool closes, so it no longer competes with four other Z3 processes.
Z3_SERIAL_UNKNOWN_TIMEOUTS_MS = (120000, 300000)
REMAINDER_STAGES = angle.FULL_ANALYSIS_REMAINDER_STAGES
HELDOUT_REMAINDER_SAMPLES = angle.FULL_ANALYSIS_HELDOUT_REMAINDER_SAMPLES
EXACT_SEARCH_SAMPLES = angle.DEFAULT_GLOBAL_REFINEMENT_SAMPLES
RANDOM_SEED = angle.DEFAULT_RANDOM_SEED
WITNESS_REPORTING_MARGIN_DEG = 0.1
FIXED_NEGATIVE_CONTROL_DEG = 1.0
NEGATIVE_SENSITIVITY_GRID_DEG = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)
MARGIN_REFINEMENT_STEPS = 18
WITNESS_REGISTRY_VERSION = 1
DEFAULT_WITNESS_REGISTRY_PATH = ROOT / "results/analyses/neutral_to_target/neutral_target_validated_witnesses.json"
EPS = 1e-10


@dataclass(eq=False)
class Pose:
    code: str
    label: str
    frame_id: int
    points: np.ndarray


POSES: Dict[str, Pose] = {
    "N": Pose("N", "Straight", 262419, np.array([
        [46.64, 315.76, 70.63],
        [-0.72, 331.84, 99.38],
        [40.97, 331.98, 127.27],
        [66.72, 331.33, 140.52],
        [85.62, 329.83, 143.89],
        [74.32, 307.29, 88.16],
        [105.12, 298.93, 72.62],
        [125.59, 296.39, 61.98],
        [141.68, 295.55, 52.97],
        [70.51, 303.78, 69.1],
        [104.26, 290.28, 51.73],
        [128.48, 283.37, 39.96],
        [146.02, 280.06, 32.28],
        [59.8, 306.23, 48.82],
        [94.85, 291.58, 39.49],
        [113.92, 285.48, 33.77],
        [128.37, 282.57, 28.69],
        [46.43, 313, 34.75],
        [70.49, 301.38, 27.78],
        [88.38, 294.34, 22.09],
        [100.79, 291.85, 17.82],
    ], dtype=float)),
    "T": Pose("T", "Thumb", 254800, np.array([
        [38.03, 259, 47.79],
        [-15.35, 268.81, 60.87],
        [17.85, 272.25, 90.21],
        [41.08, 276.91, 98.74],
        [57.06, 283.52, 96.46],
        [59.18, 251.62, 72.25],
        [90.27, 253.98, 65.65],
        [109.45, 259.76, 60.25],
        [123.23, 265.56, 56.51],
        [61.27, 249.51, 53.08],
        [99.05, 242.28, 50.3],
        [125.63, 240.23, 48.44],
        [143.84, 240.11, 47],
        [57.32, 252.56, 30.99],
        [92.9, 244.15, 31.65],
        [113.32, 241.18, 30.82],
        [129.62, 240.72, 29.63],
        [48.79, 259.03, 13.88],
        [73.32, 254.54, 13.11],
        [92.48, 253.54, 12.25],
        [106.86, 254.3, 12.11],
    ], dtype=float)),
    "I": Pose("I", "Index", 259136, np.array([
        [34.86, 245.44, 25.28],
        [-14.21, 264.7, 53.08],
        [22.73, 260.73, 87.21],
        [47.7, 259.09, 100.86],
        [67.03, 258, 102.33],
        [61.25, 232.57, 45.72],
        [88.23, 242.05, 34.74],
        [96, 259.47, 29.82],
        [95.15, 275.08, 26.43],
        [58.23, 230.61, 24.98],
        [94.53, 216.54, 6.28],
        [119.2, 211.28, -3.33],
        [135.53, 209.32, -8.67],
        [48.99, 236.05, 2.62],
        [84.54, 216.54, -4.79],
        [103.81, 207.64, -8.32],
        [118.92, 202.59, -11.48],
        [36.99, 245.83, -13.57],
        [62.62, 231.98, -16.88],
        [80.87, 223.75, -18.96],
        [93.26, 219.49, -21.05],
    ], dtype=float)),
    "M": Pose("M", "Middle", 256762, np.array([
        [32.5, 249.48, 41.09],
        [-20.68, 264.09, 62.2],
        [13.3, 266.69, 100.94],
        [35.2, 267.53, 120.21],
        [53.36, 268.54, 127.99],
        [56.13, 241.99, 63.7],
        [88.8, 237.53, 61.98],
        [110.67, 239.28, 61.7],
        [127.87, 242.57, 61.81],
        [56.41, 238.26, 43.26],
        [92.21, 234.33, 32.8],
        [114.66, 237.47, 27.54],
        [128.45, 239.54, 24.41],
        [50.21, 240.65, 20.75],
        [85.78, 224.27, 15.29],
        [104.76, 216.06, 12.65],
        [118.86, 212.18, 9.93],
        [39.66, 247.39, 4.32],
        [63.03, 236.48, -7.65],
        [81.39, 228.21, -15.18],
        [95.31, 223.76, -21.12],
    ], dtype=float)),
    "R": Pose("R", "Ring", 257266, np.array([
        [30.39, 240.62, 37.55],
        [-18.69, 260.65, 61.48],
        [15.35, 251.5, 98.07],
        [38.09, 245.59, 116.6],
        [56.93, 242.39, 123.97],
        [52.94, 227.64, 58.69],
        [87.08, 221.69, 55.42],
        [109.84, 221.09, 52.76],
        [128.48, 222.34, 50.73],
        [52.4, 225.92, 38.36],
        [92.59, 219.06, 39.06],
        [118.94, 221.46, 39.84],
        [135.6, 224.77, 41.43],
        [45.89, 231.3, 16.47],
        [75.85, 226.74, 11.71],
        [86.96, 230.8, 11.6],
        [90.47, 234.6, 13.96],
        [36.25, 240.55, 0.98],
        [57.33, 231.13, -11.46],
        [74.3, 227.93, -19.18],
        [85.27, 228.46, -21.71],
    ], dtype=float)),
    "L": Pose("L", "Little", 257689, np.array([
        [30.43, 245.98, 35.24],
        [-17.85, 263.91, 60.6],
        [17.14, 254.54, 95.46],
        [39.53, 249.1, 114.21],
        [57.57, 245.46, 122.34],
        [52.87, 230.54, 54.81],
        [85.34, 221.47, 47.54],
        [107.09, 221.41, 43.93],
        [123.76, 222.96, 41.77],
        [52.22, 230.79, 34.8],
        [90.43, 218.32, 27.32],
        [116.87, 216.49, 23.84],
        [134.52, 216.83, 22.94],
        [45.43, 238.68, 13.75],
        [82.53, 227.74, 12.01],
        [102.14, 228.01, 11.66],
        [115.32, 231.94, 13.41],
        [35.58, 249.98, -0.81],
        [58.1, 255.46, -5.5],
        [68.02, 267.23, -2.3],
        [66.27, 275.31, 4.83],
    ], dtype=float)),
}

# Correct verified frame-to-posture order:
# N=262419, T=254800, I=259136, M=256762, R=257266, L=257689


@dataclass
class PoseAnalysis:
    pose: Pose
    joint_angles: Dict[str, float]
    gradients: Dict[Tuple[str, str], np.ndarray]
    remainder_audit: Mapping[str, object]


@dataclass
class ExactWitness:
    pose_target: str
    property_kind: str
    finger: str
    nominal_state: bool
    exact_change_deg: float
    threshold_deg: float
    margin_deg: float
    reporting_class: str
    neutral_delta: np.ndarray
    target_delta: np.ndarray
    source: str
    witness_radius_mm: float


@dataclass
class AtomicResult:
    pose_target: str
    property_kind: str
    finger: str
    nominal_change_deg: float
    nominal_state: bool
    nominal_label: str
    threshold_deg: float
    local_radius_mm: Optional[float]
    pair_remainder_deg: Optional[float]
    outer_z3: str
    inner_z3: str
    witness: Optional[ExactWitness]
    evidence: str
    soundness_alarm: bool
    outer_retry_used: bool = False


@dataclass
class PoseSummary:
    target: str
    frame_id: int
    target_change_deg: float
    active: Optional[bool]
    comoving_long_fingers: List[str]
    thumb_comovement_deg: Optional[float]
    classification: str
    uncertainty_summary: str = ""


@dataclass
class BridgePoint:
    case_id: str
    inertia: float
    damping: float
    k: float
    fps: float
    samples: int
    max_residual: float
    bound: float
    order: Optional[float]
    encoding: str
    negative_control: str
    smallest_rejected_deg: Optional[float]


@dataclass
class BridgeResult:
    encoding_agreement: str
    fixed_negative_control: str
    points: List[BridgePoint]
    median_order: Optional[float]


# =============================================================================
# 2. Angle calculation and endpoint mathematics
# =============================================================================

def wrap_deg(x: float) -> float:
    x = (float(x) + 180.0) % 360.0 - 180.0
    return 180.0 if x <= -180.0 + 1e-12 else x


def circular_difference(target: float, neutral: float) -> float:
    return wrap_deg(float(target) - float(neutral))


def key_text(key: Tuple[str, str]) -> str:
    return f"{key[0]}:{key[1]}"


def analyze_pose(pose: Pose) -> PoseAnalysis:
    """Calculate the observable flexion DOFs needed by B-C-D."""
    raw = angle.calculate_raw_angles(pose.points, HANDEDNESS)
    joint_angles: Dict[str, float] = {}
    nominal: Dict[Tuple[str, str], float] = {}

    for key in ALL_FLEXION_KEYS:
        value = raw.get(key)
        if value is None or not math.isfinite(float(value)):
            # A geometrically non-observable angle is missing evidence, not a
            # fatal pipeline error.  Properties that require it are reported
            # as inconclusive and are not submitted to Z3.
            continue
        value = wrap_deg(float(value))
        joint_angles[key_text(key)] = value
        nominal[key] = value

    J = angle.numerical_angle_jacobian(
        pose.points, HANDEDNESS, tuple(nominal), step_mm=angle.DEFAULT_FD_STEP_MM
    )

    _, _, audit = angle.adaptive_local_remainder_analysis(
        pose.points,
        HANDEDNESS,
        nominal,
        J,
        FULL_RADIUS_MM,
        LOCAL_RADII_MM,
        REMAINDER_STAGES,
        angle.DEFAULT_REMAINDER_SEEDS,
        HELDOUT_REMAINDER_SAMPLES,
        angle.DEFAULT_HELDOUT_SEEDS,
        angle.DEFAULT_REMAINDER_SAFETY_FACTOR,
        angle.DEFAULT_REMAINDER_FLOOR_DEG,
        angle.DEFAULT_REMAINDER_STABILITY_REL,
        angle.DEFAULT_REMAINDER_STABILITY_ABS_DEG,
    )
    return PoseAnalysis(pose, joint_angles, J, audit)



def joint_changes(neutral_points: np.ndarray, target_points: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Signed neutral-to-target change for every flexion joint used by B-C-D."""
    neutral = angle.calculate_raw_angles(neutral_points, HANDEDNESS)
    target = angle.calculate_raw_angles(target_points, HANDEDNESS)
    out: Dict[str, Dict[str, float]] = {}
    for finger in FINGER_ORDER:
        out[finger] = {}
        for key in FLEXION_KEYS[finger]:
            nv, tv = neutral.get(key), target.get(key)
            if nv is None or tv is None:
                out[finger][key_text(key)] = float("nan")
            else:
                out[finger][key_text(key)] = circular_difference(float(tv), float(nv))
    return out


def directional_changes(neutral_points: np.ndarray, target_points: np.ndarray) -> Dict[str, float]:
    changes = joint_changes(neutral_points, target_points)
    return {f: float(sum(changes[f].values())) for f in FINGER_ORDER}


def excursion_changes(neutral_points: np.ndarray, target_points: np.ndarray) -> Dict[str, float]:
    changes = joint_changes(neutral_points, target_points)
    return {f: float(sum(abs(v) for v in changes[f].values())) for f in FINGER_ORDER}


def response_matrices(analyses: Mapping[str, PoseAnalysis]) -> Tuple[np.ndarray, np.ndarray]:
    """Return signed activation matrix and absolute endpoint-excursion matrix."""
    signed = np.zeros((5, 5), dtype=float)
    excursion = np.zeros((5, 5), dtype=float)
    neutral = analyses["N"].pose.points
    for i, target in enumerate(FINGER_ORDER):
        d = directional_changes(neutral, analyses[target].pose.points)
        e = excursion_changes(neutral, analyses[target].pose.points)
        for j, finger in enumerate(FINGER_ORDER):
            signed[i, j] = d[finger]
            excursion[i, j] = e[finger]
    return signed, excursion


def long_finger_matrix(matrix5: np.ndarray) -> np.ndarray:
    idx = [FINGER_ORDER.index(f) for f in LONG_FINGERS]
    return np.asarray(matrix5[np.ix_(idx, idx)], dtype=float)


def comovement_metrics(long_excursion: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Off-diagonal ratio = 100*off-target/target; contrast = 1-mean(off)/target."""
    ratios = np.full_like(long_excursion, np.nan)
    contrast = np.full(4, np.nan)
    for i in range(4):
        target = float(long_excursion[i, i])
        if target <= EPS:
            continue
        off = []
        for j in range(4):
            if i == j:
                continue
            value = float(long_excursion[i, j])
            ratios[i, j] = 100.0 * value / target
            off.append(value)
        contrast[i] = 1.0 - float(np.mean(off)) / target
    return ratios, contrast


def off_target_fingers(target: str) -> Tuple[str, ...]:
    return LONG_FINGERS if target == "T" else tuple(f for f in LONG_FINGERS if f != target)


def activation_threshold(target: str) -> float:
    return THUMB_ACTIVATION_DEG if target == "T" else TARGET_ACTIVATION_DEG


def classify_pose(signed: np.ndarray, excursion: np.ndarray, target: str) -> PoseSummary:
    i = FINGER_ORDER.index(target)
    target_change = float(signed[i, i])
    active = None if not math.isfinite(target_change) else target_change > activation_threshold(target)
    comoving = [
        f for f in off_target_fingers(target)
        if math.isfinite(float(excursion[i, FINGER_ORDER.index(f)]))
        and float(excursion[i, FINGER_ORDER.index(f)]) > COMOVEMENT_DEG
    ]
    thumb_value = float(excursion[i, 0])
    thumb_move = None if target == "T" or not math.isfinite(thumb_value) else thumb_value

    if active is None:
        label = "TARGET_ACTIVATION_NOT_OBSERVABLE"
    elif target == "T":
        label = "THUMB_TARGET_NOT_ACTIVATED" if not active else (
            "THUMB_ACTIVATED_WITH_LONG_FINGER_COMOVEMENT" if comoving
            else "THUMB_ACTIVATED_WITHOUT_LONG_FINGER_COMOVEMENT"
        )
    else:
        label = "TARGET_NOT_ACTIVATED" if not active else (
            "ACTIVATED_WITH_OFF_TARGET_COMOVEMENT" if comoving else "NOMINALLY_INDIVIDUATED"
        )
    return PoseSummary(target, POSES[target].frame_id, target_change, active, comoving, thumb_move, label)


def threshold_sensitivity(excursion: np.ndarray) -> List[Tuple[float, str, List[str]]]:
    rows = []
    for threshold in SENSITIVITY_THRESHOLDS_DEG:
        for target in FINGER_ORDER:
            i = FINGER_ORDER.index(target)
            fingers = [
                f for f in off_target_fingers(target)
                if math.isfinite(float(excursion[i, FINGER_ORDER.index(f)]))
                and float(excursion[i, FINGER_ORDER.index(f)]) > threshold
            ]
            rows.append((threshold, target, fingers))
    return rows


def response_qc(excursion: np.ndarray) -> List[Tuple[str, float, str, Optional[int], float, float, List[str]]]:
    rows = []
    for target in FINGER_ORDER:
        i = FINGER_ORDER.index(target)
        target_value = float(excursion[i, i])
        values = {f: float(excursion[i, FINGER_ORDER.index(f)]) for f in LONG_FINGERS}
        finite_values = {f: value for f, value in values.items() if math.isfinite(value)}
        ranked = sorted(finite_values, key=finite_values.get, reverse=True)
        rank = ranked.index(target) + 1 if target in ranked else None
        off = [f for f in LONG_FINGERS if f != target] if target != "T" else list(LONG_FINGERS)
        finite_off = [values[f] for f in off if math.isfinite(values[f])]
        max_off = max(finite_off, default=0.0)
        ratio = (
            float("nan")
            if not math.isfinite(target_value)
            else (0.0 if target_value <= EPS else max_off / target_value)
        )
        flags = []
        if not math.isfinite(target_value):
            flags.append("TARGET_RESPONSE_NOT_OBSERVABLE")
        if len(finite_values) != len(values):
            flags.append("OFF_TARGET_RESPONSE_NOT_OBSERVABLE")
        if target != "T" and rank is not None and rank > 1:
            flags.append("TARGET_NOT_LARGEST_LONG_FINGER_RESPONSE")
        if target != "T" and ratio > 2.0:
            flags.append("OFF_TARGET_EXCEEDS_2X_TARGET")
        rows.append((target, target_value, ranked[0] if ranked else "--", rank, max_off, ratio, flags))
    return rows


# =============================================================================
# 3. Paired-pose uncertainty + Z3 verification
# =============================================================================

def common_stable_radius(neutral: PoseAnalysis, target: PoseAnalysis, finger: str) -> Optional[float]:
    nper = neutral.remainder_audit.get("per_radius", {})
    tper = target.remainder_audit.get("per_radius", {})
    common = sorted(set(nper).intersection(tper), key=float, reverse=True)
    needed = [key_text(k) for k in FLEXION_KEYS[finger]]
    for rtxt in common:
        ns = nper[rtxt].get("stable_by_dof", {})
        ts = tper[rtxt].get("stable_by_dof", {})
        if all(bool(ns.get(k, False)) and bool(ts.get(k, False)) for k in needed):
            return float(rtxt)
    return None


def score_remainder(audit: Mapping[str, object], radius: float, finger: str) -> float:
    entry = audit["per_radius"][f"{radius:g}"]
    bounds = entry["encoded_remainder_bounds_deg"]
    return float(sum(float(bounds[key_text(k)]) for k in FLEXION_KEYS[finger]))


def _decimal(x: float) -> str:
    x = 0.0 if abs(float(x)) < 1e-15 else float(x)
    text = format(x, ".17g")
    if "e" in text.lower():
        text = format(x, ".20f").rstrip("0").rstrip(".")
    return "0" if text in {"", "-0"} else text


def _smt_sum(terms: Sequence[str]) -> str:
    if not terms:
        return "0"
    return terms[0] if len(terms) == 1 else f"(+ {' '.join(terms)})"


def _smt_and(terms: Sequence[str]) -> str:
    if not terms:
        return "true"
    return terms[0] if len(terms) == 1 else f"(and {' '.join(terms)})"


def _outer_directions():
    return (
        (1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,-1,0),(1,0,1),(1,0,-1),
        (0,1,1),(0,1,-1),(1,1,1),(1,1,-1),(1,-1,1),(1,-1,-1),
    )


def _inner_signs():
    return tuple((x,y,z) for x in (-1,1) for y in (-1,1) for z in (-1,1))


def pose_smt_block(prefix: str, pose: PoseAnalysis, radius: float, approximation: str, fingers: Sequence[str]):
    """Local linear angle model for one pose, using one shared 63-coordinate perturbation."""
    lines: List[str] = []
    delta_names = []
    for p in range(21):
        for axis_i in range(3):
            name = f"{prefix}_d_p{p}_{axis_i}"
            delta_names.append(name)
            lines.append(f"(declare-fun {name} () Real)")

    balls = []
    for p in range(21):
        x, y, z = [f"{prefix}_d_p{p}_{a}" for a in range(3)]
        if approximation == "outer":
            for a,b,c in _outer_directions():
                terms = []
                if a:
                    terms.append(x if a > 0 else f"(- {x})")
                if b:
                    terms.append(y if b > 0 else f"(- {y})")
                if c:
                    terms.append(z if c > 0 else f"(- {z})")
                expr = _smt_sum(terms)
                support = radius * math.sqrt(a*a+b*b+c*c) + 1e-9
                balls += [f"(>= {expr} {_decimal(-support)})", f"(<= {expr} {_decimal(support)})"]
        else:
            for sx,sy,sz in _inner_signs():
                terms = [x if sx>0 else f"(- {x})", y if sy>0 else f"(- {y})", z if sz>0 else f"(- {z})"]
                balls.append(f"(<= {_smt_sum(terms)} {_decimal(radius)})")
    lines.append(f"(assert {_smt_and(balls)})")

    points = pose.pose.points
    for label, start, end in angle.GEOMETRY_SEGMENTS:
        vec = points[end] - points[start]
        length = float(np.linalg.norm(vec))
        direction = vec / length
        terms = []
        for a in range(3):
            if abs(direction[a]) > 1e-14:
                diff = f"(- {prefix}_d_p{end}_{a} {prefix}_d_p{start}_{a})"
                terms.append(f"(* {_decimal(float(direction[a]))} {diff})")
        expr = _smt_sum(terms)
        rem = angle.segment_length_remainder_bound(length, radius)
        # The Euclidean norm remainder is one-sided: 0 <= R <= rem.
        # Therefore exact |g+R| <= tau gives the outer necessary interval
        #   -tau-rem <= g <= tau
        # and the inner sufficient interval
        #   -tau <= g <= tau-rem.
        if approximation == "outer":
            lower = -SEGMENT_TOLERANCE_MM - rem
            upper = SEGMENT_TOLERANCE_MM
        else:
            upper = SEGMENT_TOLERANCE_MM - rem
            if upper < -1e-9:
                raise ValueError(f"Inner radius too large for segment {label}")
            lower = -SEGMENT_TOLERANCE_MM
            upper = max(0.0, upper)
        lines += [f"(assert (>= {expr} {_decimal(lower)}))", f"(assert (<= {expr} {_decimal(upper)}))"]

    joint_names: Dict[str, Dict[str, str]] = {}
    for finger in fingers:
        joint_names[finger] = {}
        for key in FLEXION_KEYS[finger]:
            kt = key_text(key)
            theta = f"{prefix}_{key[0]}_{key[1]}"
            joint_names[finger][kt] = theta
            lines.append(f"(declare-fun {theta} () Real)")
            expr = [_decimal(pose.joint_angles[kt])]
            grad = pose.gradients[key]
            for p in range(21):
                for a in range(3):
                    c = float(grad[p,a])
                    if abs(c) > 1e-14:
                        expr.append(f"(* {_decimal(c)} {prefix}_d_p{p}_{a})")
            lines.append(f"(assert (= {theta} {_smt_sum(expr)}))")
    return lines, joint_names, delta_names


def paired_solver(neutral: PoseAnalysis, target: PoseAnalysis, radius: float,
                  approximation: str, fingers: Sequence[str], model_name: str,
                  timeout_ms: Optional[int] = None):
    """Build one paired neutral/target QF_LRA solver at the requested timeout."""
    timeout = Z3_TIMEOUT_MS if timeout_ms is None else int(timeout_ms)
    nl, nj, nd = pose_smt_block("N", neutral, radius, approximation, fingers)
    tl, tj, td = pose_smt_block("TGT", target, radius, approximation, fingers)
    base = "\n".join([f"(set-option :timeout {timeout})", "(set-logic QF_LRA)"] + nl + tl)
    return angle.SharedZ3Solver(base, model_name), nj, tj, nd, td


def paired_property_expr(nj, tj, finger: str, kind: str) -> str:
    terms = []
    for key in FLEXION_KEYS[finger]:
        kt = key_text(key)
        diff = f"(- {tj[finger][kt]} {nj[finger][kt]})"
        terms.append(diff if kind == "TARGET_ACTIVATION" else f"(ite (>= {diff} 0) {diff} (- {diff}))")
    return _smt_sum(terms)


def outer_opposite_assertion(nominal_state: bool, expr: str, threshold: float, remainder: float=0.0) -> str:
    """Necessary affine condition for an exact opposite-state realization."""
    r = max(0.0, float(remainder))
    return f"(<= {expr} {_decimal(threshold + r)})" if nominal_state else f"(> {expr} {_decimal(threshold - r)})"


def inner_opposite_assertion(nominal_state: bool, expr: str, threshold: float, remainder: float=0.0) -> str:
    """Sufficient affine condition used to generate an opposite-state witness."""
    r = max(0.0, float(remainder))
    return f"(<= {expr} {_decimal(threshold - r)})" if nominal_state else f"(> {expr} {_decimal(threshold + r)})"


def paired_query_with_unknown_retry(
    neutral: PoseAnalysis,
    target: PoseAnalysis,
    radius: float,
    approximation: str,
    pose_target: str,
    kind: str,
    finger: str,
    nominal_state: bool,
    threshold: float,
    remainder: float,
    query_role: str,
    need_model: bool,
) -> Tuple[str, Mapping[str, float], bool]:
    """Run one paired SMT query and retry the *same* query only on UNKNOWN.

    This timeout retry is intentionally separate from the raw-boundary inner
    retry.  The latter changes the witness predicate; this helper never does.
    """
    if query_role not in {"outer", "inner"}:
        raise ValueError(f"Unknown paired query role: {query_role}")

    def run(timeout_ms: int, suffix: str):
        solver, nj, tj, nd_names, td_names = paired_solver(
            neutral,
            target,
            radius,
            approximation,
            [finger],
            f"{query_role.upper()}_{pose_target}_{kind}_{finger}{suffix}",
            timeout_ms=timeout_ms,
        )
        try:
            expr = paired_property_expr(nj, tj, finger, kind)
            if query_role == "outer":
                assertion = outer_opposite_assertion(
                    nominal_state, expr, threshold, remainder
                )
            else:
                assertion = inner_opposite_assertion(
                    nominal_state, expr, threshold, remainder
                )
            names = list(nd_names) + list(td_names) if need_model else []
            return solver.check(assertion, names), nd_names, td_names
        finally:
            solver.close()

    attempts = (
        (Z3_TIMEOUT_MS, ""),
        (Z3_RETRY_TIMEOUT_MS, "_UNKNOWN_RETRY"),
        (Z3_FINAL_RETRY_TIMEOUT_MS, "_FINAL_UNKNOWN_RETRY"),
    )
    status = "UNKNOWN"
    values: Mapping[str, float] = {}
    nd_names: Sequence[str] = ()
    td_names: Sequence[str] = ()
    attempts_used = 0
    for timeout_ms, suffix in attempts:
        (status, values), nd_names, td_names = run(timeout_ms, suffix)
        attempts_used += 1
        if status != "UNKNOWN":
            break
    retried = attempts_used > 1

    # Keep variable-name order available to candidate reconstruction without
    # exposing solver implementation details elsewhere.
    if need_model and status == "SAT":
        values = dict(values)
        values["__ND_NAMES__"] = tuple(nd_names)  # type: ignore[assignment]
        values["__TD_NAMES__"] = tuple(td_names)  # type: ignore[assignment]
    return status, values, retried


def serialized_outer_query(
    neutral: PoseAnalysis,
    target: PoseAnalysis,
    radius: float,
    pose_target: str,
    kind: str,
    finger: str,
    nominal_state: bool,
    threshold: float,
    remainder: float,
) -> Tuple[str, str]:
    """Resolve a remaining outer UNKNOWN after the parallel worker pool closes.

    The returned trace preserves the initial UNKNOWN and every serial result.
    Each attempt is the same outer QF_LRA query; only its timeout changes.
    """
    status = "UNKNOWN"
    trace = "UNKNOWN"
    for attempt_index, timeout_ms in enumerate(Z3_SERIAL_UNKNOWN_TIMEOUTS_MS, start=1):
        solver, nj, tj, _, _ = paired_solver(
            neutral,
            target,
            radius,
            "outer",
            [finger],
            f"SERIAL_OUTER_{pose_target}_{kind}_{finger}_{attempt_index}",
            timeout_ms=timeout_ms,
        )
        try:
            expr = paired_property_expr(nj, tj, finger, kind)
            assertion = outer_opposite_assertion(
                nominal_state, expr, threshold, remainder
            )
            status, _ = solver.check(assertion, [])
        finally:
            solver.close()
        trace += f"/SERIAL:{status}"
        if status != "UNKNOWN":
            break
    return status, trace


def values_to_delta(values: Mapping[str,float], names: Sequence[str]) -> np.ndarray:
    out = np.zeros((21,3), dtype=float)
    for p in range(21):
        for a in range(3):
            out[p,a] = float(values[names[3*p+a]])
    return out


def valid_delta(points: np.ndarray, delta: np.ndarray, radius: float) -> bool:
    if not np.all(np.linalg.norm(delta, axis=1) <= float(radius) + 1e-7):
        return False
    changes = angle.segment_length_changes(points, delta)
    return max((abs(float(v)) for v in changes.values()), default=0.0) <= SEGMENT_TOLERANCE_MM + 1e-6


def exact_property_change(neutral: PoseAnalysis, target: PoseAnalysis, nd: np.ndarray, td: np.ndarray, kind: str, finger: str) -> float:
    npts = neutral.pose.points + nd
    tpts = target.pose.points + td
    if kind == "TARGET_ACTIVATION":
        change = directional_changes(npts, tpts)[finger]
    else:
        change = excursion_changes(npts, tpts)[finger]
    if not math.isfinite(change):
        raise ValueError(
            f"Exact {kind}/{finger} value is not geometrically observable"
        )
    return change


def property_state(change: float, threshold: float) -> bool:
    return float(change) > float(threshold)


def make_witness(neutral: PoseAnalysis, target: PoseAnalysis, pose_target: str, kind: str, finger: str,
                 nominal_state: bool, threshold: float, nd: np.ndarray, td: np.ndarray,
                 source: str, radius: float) -> Optional[ExactWitness]:
    if not (valid_delta(neutral.pose.points, nd, radius) and valid_delta(target.pose.points, td, radius)):
        return None
    try:
        change = exact_property_change(neutral, target, nd, td, kind, finger)
    except ValueError:
        return None
    if not math.isfinite(change):
        return None
    if property_state(change, threshold) == nominal_state:
        return None
    margin = abs(change - threshold)
    cls = "NEAR_THRESHOLD" if margin <= WITNESS_REPORTING_MARGIN_DEG else "EXACT_OPPOSITE"
    actual_radius = max(
        float(np.max(np.linalg.norm(nd, axis=1))),
        float(np.max(np.linalg.norm(td, axis=1))),
    )
    return ExactWitness(
        pose_target, kind, finger, nominal_state, change, threshold, margin, cls,
        nd, td, source, actual_radius,
    )


def _witness_registry_metadata() -> Mapping[str, object]:
    return {
        "registry_version": WITNESS_REGISTRY_VERSION,
        "angle_method_version": angle.METHOD_VERSION,
        "frames": {code: int(pose.frame_id) for code, pose in POSES.items()},
        "handedness": HANDEDNESS,
        "full_radius_mm": float(FULL_RADIUS_MM),
        "segment_tolerance_mm": float(SEGMENT_TOLERANCE_MM),
        "target_activation_deg": float(TARGET_ACTIVATION_DEG),
        "thumb_activation_deg": float(THUMB_ACTIVATION_DEG),
        "comovement_deg": float(COMOVEMENT_DEG),
    }


def _load_witness_registry(path: Path) -> Sequence[Mapping[str, object]]:
    """Load an explicitly requested registry and reject stale inputs."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Requested witness registry does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    expected = _witness_registry_metadata()
    metadata = payload.get("metadata", {})
    mismatches = [key for key, value in expected.items() if metadata.get(key) != value]
    if mismatches:
        raise RuntimeError(
            f"Witness registry {path} is stale; metadata mismatch for {mismatches}."
        )
    records = payload.get("witnesses", [])
    if not isinstance(records, list):
        raise RuntimeError(f"Witness registry {path} has an invalid witnesses field.")
    return tuple(records)


def replay_registered_witness(
    neutral: PoseAnalysis,
    target: PoseAnalysis,
    pose_target: str,
    kind: str,
    finger: str,
    nominal_state: bool,
    threshold: float,
    path: Path,
) -> Optional[ExactWitness]:
    """Recheck a witness from an explicitly selected registry."""
    for record in _load_witness_registry(path):
        if (
            record.get("pose_target") != pose_target
            or record.get("property_kind") != kind
            or record.get("finger") != finger
        ):
            continue
        if bool(record.get("nominal_state")) != bool(nominal_state):
            raise RuntimeError(f"Registered witness state mismatch for {pose_target}/{kind}/{finger}.")
        if abs(float(record.get("threshold_deg", float("nan"))) - float(threshold)) > 1e-12:
            raise RuntimeError(f"Registered witness threshold mismatch for {pose_target}/{kind}/{finger}.")
        nd = np.asarray(record.get("neutral_delta"), dtype=float)
        td = np.asarray(record.get("target_delta"), dtype=float)
        if nd.shape != (21, 3) or td.shape != (21, 3):
            raise RuntimeError(f"Registered witness shape mismatch for {pose_target}/{kind}/{finger}.")
        radius = float(record.get("admissible_radius_mm", FULL_RADIUS_MM))
        witness = make_witness(
            neutral, target, pose_target, kind, finger, nominal_state, threshold,
            nd, td, "REPLAYED_REGISTERED_EXACT_WITNESS", radius,
        )
        if witness is None:
            raise RuntimeError(
                f"Registered witness failed exact revalidation for {pose_target}/{kind}/{finger}."
            )
        expected_change = float(record.get("exact_change_deg", witness.exact_change_deg))
        if abs(witness.exact_change_deg - expected_change) > 1e-6:
            raise RuntimeError(
                f"Registered witness value changed for {pose_target}/{kind}/{finger}: "
                f"{expected_change} -> {witness.exact_change_deg}."
            )
        return witness
    return None


def export_witness_registry(results: Sequence[AtomicResult], path: Path) -> None:
    """Write exact witnesses as a replayable, versioned scientific artifact."""
    records = []
    for result in results:
        witness = result.witness
        if witness is None:
            continue
        admissible_radius = (
            float(result.local_radius_mm)
            if result.local_radius_mm is not None
            and witness.witness_radius_mm <= float(result.local_radius_mm) + 1e-7
            else float(FULL_RADIUS_MM)
        )
        records.append({
            "pose_target": witness.pose_target,
            "property_kind": witness.property_kind,
            "finger": witness.finger,
            "nominal_state": bool(witness.nominal_state),
            "threshold_deg": float(witness.threshold_deg),
            "exact_change_deg": float(witness.exact_change_deg),
            "witness_radius_mm": float(witness.witness_radius_mm),
            "admissible_radius_mm": admissible_radius,
            "neutral_delta": np.asarray(witness.neutral_delta, dtype=float).tolist(),
            "target_delta": np.asarray(witness.target_delta, dtype=float).tolist(),
        })
    records.sort(key=lambda item: (
        FINGER_ORDER.index(str(item["pose_target"])),
        0 if item["property_kind"] == "TARGET_ACTIVATION" else 1,
        FINGER_ORDER.index(str(item["finger"])),
    ))
    payload = {"metadata": dict(_witness_registry_metadata()), "witnesses": records}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def margin_refined_inner_witness(
    neutral: PoseAnalysis,
    target: PoseAnalysis,
    pose_target: str,
    kind: str,
    finger: str,
    nominal_state: bool,
    threshold: float,
    radius: float,
) -> Tuple[str, Optional[ExactWitness]]:
    """Drive a SAT model away from the threshold before exact revalidation.

    Plain SMT satisfiability permits many models, including candidates very
    close to the affine boundary.  Binary margin refinement makes candidate
    selection reproducible enough for exact nonlinear validation without
    treating an arbitrary SAT model as a scientific witness.
    """
    solver, nj, tj, nd_names, td_names = paired_solver(
        neutral, target, radius, "inner", [finger],
        f"REFINED_{pose_target}_{kind}_{finger}",
        timeout_ms=Z3_FINAL_RETRY_TIMEOUT_MS,
    )
    expr = paired_property_expr(nj, tj, finger, kind)
    value_names = list(nd_names) + list(td_names)
    any_sat = False
    any_unknown = False
    try:
        if nominal_state:
            infeasible, feasible = -1000.0, float(threshold)
            for step in range(MARGIN_REFINEMENT_STEPS):
                boundary = (infeasible + feasible) / 2.0
                assertion = f"(<= {expr} {_decimal(boundary)})"
                status, values = solver.check(assertion, value_names, f"REFINE_{step}")
                if status == "SAT":
                    any_sat = True
                    feasible = boundary
                    nd = values_to_delta(values, nd_names)
                    td = values_to_delta(values, td_names)
                    witness = make_witness(
                        neutral, target, pose_target, kind, finger,
                        nominal_state, threshold, nd, td,
                        "Z3_MARGIN_REFINED_INNER_CANDIDATE", radius,
                    )
                    if witness is not None:
                        return "SAT", witness
                elif status == "UNSAT":
                    infeasible = boundary
                else:
                    any_unknown = True
        else:
            feasible, infeasible = float(threshold), 1000.0
            for step in range(MARGIN_REFINEMENT_STEPS):
                boundary = (feasible + infeasible) / 2.0
                assertion = f"(> {expr} {_decimal(boundary)})"
                status, values = solver.check(assertion, value_names, f"REFINE_{step}")
                if status == "SAT":
                    any_sat = True
                    feasible = boundary
                    nd = values_to_delta(values, nd_names)
                    td = values_to_delta(values, td_names)
                    witness = make_witness(
                        neutral, target, pose_target, kind, finger,
                        nominal_state, threshold, nd, td,
                        "Z3_MARGIN_REFINED_INNER_CANDIDATE", radius,
                    )
                    if witness is not None:
                        return "SAT", witness
                elif status == "UNSAT":
                    infeasible = boundary
                else:
                    any_unknown = True
    finally:
        solver.close()
    if any_sat:
        return "SAT", None
    return ("UNKNOWN" if any_unknown else "UNSAT"), None


def inner_witness(neutral: PoseAnalysis, target: PoseAnalysis, pose_target: str, kind: str, finger: str,
                  nominal_state: bool, threshold: float, requested_radius: float,
                  pair_remainder: float) -> Tuple[str, Optional[ExactWitness]]:
    radius = min(
        angle.maximum_inner_geometry_radius(neutral.pose.points, SEGMENT_TOLERANCE_MM, requested_radius),
        angle.maximum_inner_geometry_radius(target.pose.points, SEGMENT_TOLERANCE_MM, requested_radius),
        requested_radius,
    )
    if radius <= 1e-9:
        return "NOT_RUN", None

    status, values, retried = paired_query_with_unknown_retry(
        neutral, target, radius, "inner", pose_target, kind, finger,
        nominal_state, threshold, pair_remainder, "inner", need_model=True,
    )
    status_text = f"UNKNOWN->{status}" if retried else status

    if status == "SAT":
        nd_names = values.pop("__ND_NAMES__")
        td_names = values.pop("__TD_NAMES__")
        nd = values_to_delta(values, nd_names)
        td = values_to_delta(values, td_names)
        witness = make_witness(
            neutral, target, pose_target, kind, finger, nominal_state, threshold,
            nd, td, "Z3_INNER_PAIRED_CANDIDATE", radius,
        )
        if witness is not None:
            return status_text, witness

    # This is a different query, not a timeout rerun: if the remainder-tightened
    # predicate does not yield a confirmed witness, retry the original/raw
    # opposite-state boundary and still require exact nonlinear validation.
    raw_status, raw_values, raw_retried = paired_query_with_unknown_retry(
        neutral, target, radius, "inner", pose_target, kind, finger,
        nominal_state, threshold, 0.0, "inner", need_model=True,
    )
    raw_text = f"UNKNOWN->{raw_status}" if raw_retried else raw_status
    combined = f"{status_text}/RAW:{raw_text}"
    if raw_status == "UNSAT":
        return combined, None
    if raw_status == "SAT":
        nd_names = raw_values.pop("__ND_NAMES__")
        td_names = raw_values.pop("__TD_NAMES__")
        nd = values_to_delta(raw_values, nd_names)
        td = values_to_delta(raw_values, td_names)
        witness = make_witness(
            neutral, target, pose_target, kind, finger, nominal_state, threshold,
            nd, td, "Z3_INNER_PAIRED_RAW_CANDIDATE", radius,
        )
        if witness is not None:
            return combined, witness

    # A SAT solver may choose a boundary-adjacent affine model that does not
    # survive exact nonlinear validation.  Refine the same inner domain toward
    # a larger opposite-state margin and validate every candidate exactly.
    refined_status, witness = margin_refined_inner_witness(
        neutral, target, pose_target, kind, finger, nominal_state, threshold,
        radius,
    )
    combined = f"{combined}/REFINED:{refined_status}"
    return combined, witness


def effective_gradients(neutral: PoseAnalysis, target: PoseAnalysis, finger: str, kind: str):
    ng = np.zeros((21,3))
    tg = np.zeros((21,3))
    for key in FLEXION_KEYS[finger]:
        sign = 1.0
        if kind == "OFF_TARGET_COMOVEMENT":
            d = circular_difference(target.joint_angles[key_text(key)], neutral.joint_angles[key_text(key)])
            sign = 1.0 if d >= 0 else -1.0
        ng += sign * neutral.gradients[key]
        tg += sign * target.gradients[key]
    return ng, tg


def gradient_extreme(g: np.ndarray, radius: float, sign: float) -> np.ndarray:
    out = np.zeros((21,3))
    for p in range(21):
        n = float(np.linalg.norm(g[p]))
        if n > 1e-14:
            out[p] = sign * radius * g[p] / n
    return out


def random_ball(rng: np.random.Generator, radius: float) -> np.ndarray:
    d = rng.normal(size=(21,3))
    d /= np.maximum(np.linalg.norm(d,axis=1,keepdims=True), EPS)
    return d * (radius * np.power(rng.random((21,1)), 1/3))


def project_pose(pose: PoseAnalysis, delta: np.ndarray, radius: float) -> np.ndarray:
    return angle.project_delta_to_geometry(
        delta, angle.geometry_matrix(pose.pose.points), SEGMENT_TOLERANCE_MM, radius
    )


def nonlinear_witness_at_radius(neutral: PoseAnalysis, target: PoseAnalysis, pose_target: str,
                                kind: str, finger: str, nominal_state: bool,
                                threshold: float, radius: float, source_prefix: str,
                                seed_offset: int = 0) -> Optional[ExactWitness]:
    if radius <= 1e-9:
        return None
    ng, tg = effective_gradients(neutral, target, finger, kind)
    direction = -1.0 if nominal_state else 1.0
    for scale in (1.0, 0.85, 0.7, 0.5, 0.3):
        nd = project_pose(neutral, gradient_extreme(ng, radius, -direction) * scale, radius)
        td = project_pose(target, gradient_extreme(tg, radius, +direction) * scale, radius)
        w = make_witness(
            neutral, target, pose_target, kind, finger, nominal_state, threshold,
            nd, td, f"{source_prefix}_GRADIENT_{direction:+g}", radius,
        )
        if w is not None:
            return w

    rng = np.random.default_rng(
        RANDOM_SEED + seed_offset
        + 1009*(FINGER_ORDER.index(pose_target)+1)
        + 97*(FINGER_ORDER.index(finger)+1)
        + (1 if kind == "TARGET_ACTIVATION" else 2)
    )
    for _ in range(EXACT_SEARCH_SAMPLES):
        nd = project_pose(neutral, random_ball(rng, radius), radius)
        td = project_pose(target, random_ball(rng, radius), radius)
        w = make_witness(
            neutral, target, pose_target, kind, finger, nominal_state, threshold,
            nd, td, f"{source_prefix}_RANDOM", radius,
        )
        if w is not None:
            return w
    return None


def verify_atomic(neutral: PoseAnalysis, target: PoseAnalysis, pose_target: str, kind: str, finger: str,
                  nominal_change: float, threshold: float,
                  witness_registry_path: Optional[Path] = None) -> AtomicResult:
    nominal_state = property_state(nominal_change, threshold)
    nominal_label = (
        ("ACTIVE" if nominal_state else "INACTIVE")
        if kind == "TARGET_ACTIVATION"
        else ("COMOVING" if nominal_state else "NOT_COMOVING")
    )

    local_r = common_stable_radius(neutral, target, finger)
    pair_rem: Optional[float] = None
    outer_status = "NOT_RUN"
    outer_retry_used = False
    inner_status = "NOT_RUN"
    witness: Optional[ExactWitness] = None
    soundness_alarm = False
    evidence = "INCONCLUSIVE_EMPIRICAL_REMAINDER_UNSTABLE" if local_r is None else "INCONCLUSIVE"

    if local_r is not None:
        pair_rem = (
            score_remainder(neutral.remainder_audit, local_r, finger)
            + score_remainder(target.remainder_audit, local_r, finger)
        )
        outer_status, _, outer_retry_used = paired_query_with_unknown_retry(
            neutral, target, local_r, "outer", pose_target, kind, finger,
            nominal_state, threshold, pair_rem, "outer", need_model=False,
        )

        if outer_status == "UNSAT":
            evidence = "LOCAL_EMPIRICAL_ROBUSTNESS_ONLY"
        elif outer_status == "UNKNOWN":
            evidence = "SOLVER_UNKNOWN"
        else:
            evidence = "INCONCLUSIVE_Z3_OUTER_SAT"

    # Registry replay is opt-in. Each selected artifact is still rechecked
    # against the current exact nonlinear model and geometric constraints.
    if witness_registry_path is not None:
        witness = replay_registered_witness(
            neutral, target, pose_target, kind, finger, nominal_state,
            threshold, Path(witness_registry_path),
        )
    if witness is not None:
        inner_status = "REPLAYED"
        if (
            outer_status == "UNSAT"
            and local_r is not None
            and witness.witness_radius_mm <= float(local_r) + 1e-7
        ):
            soundness_alarm = True
            evidence = "EMPIRICAL_REMAINDER_CONTRADICTED"
        elif outer_status == "UNSAT":
            evidence = "EXACT_NONLINEAR_WITNESS_CONFIRMED_OUTSIDE_LOCAL_RADIUS"
        else:
            evidence = "EXACT_NONLINEAR_WITNESS_CONFIRMED"

    # A same-radius exact nonlinear opposite-state witness falsifies an
    # outer-UNSAT claim based on the empirical paired remainder.
    if witness is None and outer_status == "UNSAT" and local_r is not None:
        witness = nonlinear_witness_at_radius(
            neutral, target, pose_target, kind, finger, nominal_state, threshold,
            local_r, "LOCAL_NONLINEAR_FALSIFICATION", seed_offset=100003,
        )
        if witness is not None:
            soundness_alarm = True
            evidence = "EMPIRICAL_REMAINDER_CONTRADICTED"

    # If the outer query did not prove local robustness, use the inner model
    # to generate a paired candidate at the available local/safe radius.
    if witness is None and outer_status != "UNSAT":
        requested_inner_r = local_r if local_r is not None else FULL_RADIUS_MM
        inner_status, witness = inner_witness(
            neutral, target, pose_target, kind, finger, nominal_state, threshold,
            requested_inner_r, float(pair_rem or 0.0),
        )
        if witness is not None:
            evidence = "EXACT_NONLINEAR_WITNESS_CONFIRMED"

    # A larger-radius nonlinear search may establish an exact witness even
    # when the local surrogate was robust. Such a witness does not contradict
    # the local result unless it lies within the same local radius (handled above).
    if witness is None and (
        local_r is None or float(local_r) < FULL_RADIUS_MM - 1e-12 or outer_status != "UNSAT"
    ):
        witness = nonlinear_witness_at_radius(
            neutral, target, pose_target, kind, finger, nominal_state, threshold,
            FULL_RADIUS_MM, "FULL_RADIUS_NONLINEAR", seed_offset=0,
        )
        if witness is not None:
            if (
                outer_status == "UNSAT"
                and local_r is not None
                and witness.witness_radius_mm <= float(local_r) + 1e-7
            ):
                soundness_alarm = True
                evidence = "EMPIRICAL_REMAINDER_CONTRADICTED"
            elif outer_status == "UNSAT":
                evidence = "EXACT_NONLINEAR_WITNESS_CONFIRMED_OUTSIDE_LOCAL_RADIUS"
            else:
                evidence = "EXACT_NONLINEAR_WITNESS_CONFIRMED"

    if witness is None:
        if local_r is None:
            evidence = "INCONCLUSIVE_EMPIRICAL_REMAINDER_UNSTABLE"
        elif outer_status == "UNSAT":
            evidence = "LOCAL_EMPIRICAL_ROBUSTNESS_ONLY"
        elif outer_status == "UNKNOWN":
            evidence = "SOLVER_UNKNOWN"
        else:
            evidence = "INCONCLUSIVE"

    return AtomicResult(
        pose_target, kind, finger, nominal_change, nominal_state, nominal_label,
        threshold, local_r, pair_rem, outer_status, inner_status, witness,
        evidence, soundness_alarm, outer_retry_used,
    )


def unavailable_atomic(pose_target: str, kind: str, finger: str, threshold: float) -> AtomicResult:
    """Represent a property whose required nominal angle is not observable."""
    return AtomicResult(
        pose_target=pose_target,
        property_kind=kind,
        finger=finger,
        nominal_change_deg=float("nan"),
        nominal_state=False,
        nominal_label="NOT_OBSERVABLE",
        threshold_deg=threshold,
        local_radius_mm=None,
        pair_remainder_deg=None,
        outer_z3="NOT_RUN",
        inner_z3="NOT_RUN",
        witness=None,
        evidence="INCONCLUSIVE_GEOMETRICALLY_UNOBSERVABLE",
        soundness_alarm=False,
    )


def outcome_category(result: AtomicResult) -> str:
    """Compact outcome categories; detailed evidence is retained separately."""
    if result.soundness_alarm or result.evidence == "EMPIRICAL_REMAINDER_CONTRADICTED":
        return "EMPIRICAL REMAINDER CONTRADICTED"
    if result.witness is not None:
        return "VALIDATED WITNESS"
    if result.evidence == "LOCAL_EMPIRICAL_ROBUSTNESS_ONLY":
        return "LOCAL ROBUSTNESS UNDER EMPIRICAL REMAINDER MODEL"
    if result.evidence == "SOLVER_UNKNOWN":
        return "SOLVER UNKNOWN"
    return "INCONCLUSIVE"


def update_uncertainty_summary(summary: PoseSummary, results: Sequence[AtomicResult]) -> None:
    """Refresh the prose summary after all parallel and serial queries finish."""
    n_exact = sum(r.witness is not None for r in results)
    n_alarm = sum(r.soundness_alarm for r in results)
    n_unobservable = sum(
        r.evidence == "INCONCLUSIVE_GEOMETRICALLY_UNOBSERVABLE" for r in results
    )
    if n_alarm:
        summary.uncertainty_summary = f"{n_alarm} empirical-remainder contradiction(s) found by same-radius nonlinear search."
    elif n_unobservable:
        summary.uncertainty_summary = (
            f"{n_unobservable} atomic classification(s) are not geometrically observable; "
            "the remaining properties were analyzed separately."
        )
    elif n_exact:
        summary.uncertainty_summary = f"{n_exact} exact opposite-state witness(es) confirmed."
    elif all(r.evidence == "LOCAL_EMPIRICAL_ROBUSTNESS_ONLY" for r in results):
        summary.uncertainty_summary = "All atomic classifications are locally robust under the empirical remainder."
    else:
        summary.uncertainty_summary = "At least one atomic classification remains inconclusive."


def resolve_outer_unknown_serial(
    neutral: PoseAnalysis,
    target_pose: PoseAnalysis,
    result: AtomicResult,
) -> None:
    """Rerun an unresolved outer query without parallel CPU contention."""
    if result.outer_z3 != "UNKNOWN" or result.local_radius_mm is None:
        return
    if result.pair_remainder_deg is None:
        raise RuntimeError("Outer query has a local radius but no paired remainder.")

    status, trace = serialized_outer_query(
        neutral,
        target_pose,
        result.local_radius_mm,
        result.pose_target,
        result.property_kind,
        result.finger,
        result.nominal_state,
        result.threshold_deg,
        result.pair_remainder_deg,
    )
    result.outer_z3 = trace
    result.outer_retry_used = True

    if result.witness is not None:
        if (
            status == "UNSAT"
            and result.witness.witness_radius_mm
            <= float(result.local_radius_mm) + 1e-7
        ):
            result.soundness_alarm = True
            result.evidence = "EMPIRICAL_REMAINDER_CONTRADICTED"
        elif status == "UNSAT":
            result.evidence = "EXACT_NONLINEAR_WITNESS_CONFIRMED_OUTSIDE_LOCAL_RADIUS"
        else:
            result.evidence = "EXACT_NONLINEAR_WITNESS_CONFIRMED"
    elif status == "UNSAT":
        # Apply the same same-radius nonlinear falsification audit used when
        # UNSAT is obtained during the initial outer verification.
        local_witness = nonlinear_witness_at_radius(
            neutral,
            target_pose,
            result.pose_target,
            result.property_kind,
            result.finger,
            result.nominal_state,
            result.threshold_deg,
            float(result.local_radius_mm),
            "LOCAL_NONLINEAR_FALSIFICATION",
            seed_offset=100003,
        )
        if local_witness is not None:
            result.witness = local_witness
            result.soundness_alarm = True
            result.evidence = "EMPIRICAL_REMAINDER_CONTRADICTED"
        else:
            result.evidence = "LOCAL_EMPIRICAL_ROBUSTNESS_ONLY"
    elif status == "UNKNOWN":
        result.evidence = "SOLVER_UNKNOWN"
    else:
        result.evidence = "INCONCLUSIVE"


def verify_pose(neutral: PoseAnalysis, target_pose: PoseAnalysis, signed: np.ndarray,
                excursion: np.ndarray, target: str,
                witness_registry_path: Optional[Path] = None):
    summary = classify_pose(signed, excursion, target)
    i = FINGER_ORDER.index(target)
    target_change = float(signed[i, i])
    results = [
        verify_atomic(
            neutral, target_pose, target, "TARGET_ACTIVATION", target,
            target_change, activation_threshold(target), witness_registry_path,
        )
        if math.isfinite(target_change)
        else unavailable_atomic(
            target, "TARGET_ACTIVATION", target, activation_threshold(target)
        )
    ]
    for finger in off_target_fingers(target):
        change = float(excursion[i, FINGER_ORDER.index(finger)])
        results.append(
            verify_atomic(
                neutral, target_pose, target, "OFF_TARGET_COMOVEMENT", finger,
                change, COMOVEMENT_DEG, witness_registry_path,
            )
            if math.isfinite(change)
            else unavailable_atomic(
                target, "OFF_TARGET_COMOVEMENT", finger, COMOVEMENT_DEG
            )
        )
    update_uncertainty_summary(summary, results)
    return summary, results


# =============================================================================
# 4. Synthetic closed-form / HOL Light theorem counterpart -> Z3 consistency
# =============================================================================
# This section uses the original Molati closed form exactly as formalized in
# HOL Light: denominator = 1 + 5*I*exp(mu*t/(5*I)).

def closed_form_theta(t: float, inertia: float, damping: float, k: float) -> float:
    """Molati closed-form trajectory used in the HOL Light formalization.

    theta(t) = 6*mu^2 / [25*k*I*(1 + 5*I*exp(mu*t/(5*I)))^2].
    """
    denominator = 1.0 + 5.0 * inertia * math.exp(damping * t / (5.0 * inertia))
    return 6.0 * damping**2 / (25.0 * k * inertia * denominator**2)


def synthetic_k(theta0: float, inertia: float, damping: float) -> float:
    """Choose k so that the Molati closed form satisfies theta(0)=theta0."""
    denominator0 = 1.0 + 5.0 * inertia
    return 6.0 * damping**2 / (25.0 * inertia * theta0 * denominator0**2)


def ode_residual(theta: Sequence[float], i: int, dt: float, inertia: float, damping: float, k: float) -> float:
    velocity = (theta[i+1]-theta[i-1])/(2*dt)
    acceleration = (theta[i+1]-2*theta[i]+theta[i-1])/(dt*dt)
    return inertia*acceleration + damping*velocity - k*theta[i]**2 + (6*damping**2/(25*inertia))*theta[i]


def power_ratio_max(m: int, n: int) -> float:
    return float((m**m)*((n-m)**(n-m))/(n**n))


def truncation_bound(dt: float, inertia: float, damping: float, k: float) -> float:
    A = 6*damping**2/(25*k*inertia)
    c = damping/(5*inertia)
    shape3 = 4*power_ratio_max(3,5)+7*power_ratio_max(2,5)+power_ratio_max(1,5)
    shape4 = 8*power_ratio_max(4,6)+33*power_ratio_max(3,6)+18*power_ratio_max(2,6)+power_ratio_max(1,6)
    M3 = 2*A*c**3*shape3
    M4 = 2*A*c**4*shape4
    return damping*dt**2*M3/6 + inertia*dt**2*M4/12 + 1e-12


def z3_discrete_ode(samples: Sequence[float], dt: float, inertia: float, damping: float,
                    k: float, tolerance: float) -> str:
    def run(timeout_ms: int, model_name: str) -> str:
        lines = [f"(set-option :timeout {timeout_ms})", "(set-logic QF_NRA)"]
        names = [f"theta_{i}" for i in range(len(samples))]
        for name, value in zip(names, samples):
            lines += [f"(declare-fun {name} () Real)", f"(assert (= {name} {_decimal(value)}))"]
        for i in range(1, len(names)-1):
            v = f"(/ (- {names[i+1]} {names[i-1]}) {_decimal(2*dt)})"
            a = f"(/ (+ {names[i+1]} (* -2 {names[i]}) {names[i-1]}) {_decimal(dt*dt)})"
            r = (
                f"(+ (* {_decimal(inertia)} {a}) (* {_decimal(damping)} {v}) "
                f"(* {_decimal(-k)} {names[i]} {names[i]}) "
                f"(* {_decimal(6*damping**2/(25*inertia))} {names[i]}))"
            )
            lines.append(
                f"(assert (and (>= {r} {_decimal(-tolerance)}) "
                f"(<= {r} {_decimal(tolerance)})))"
            )
        solver = angle.SharedZ3Solver("\n".join(lines), model_name)
        try:
            status, _ = solver.check("true", [])
            return status
        finally:
            solver.close()

    status = run(Z3_TIMEOUT_MS, "CLOSED_FORM_Z3")
    if status == "UNKNOWN":
        status = run(Z3_RETRY_TIMEOUT_MS, "CLOSED_FORM_Z3_UNKNOWN_RETRY")
    return status


def run_hol_light_z3_bridge() -> BridgeResult:
    """Synthetic consistency test for the closed form corresponding to the HOL Light theorem.

    This does not invoke HOL Light. It tests the independently implemented closed form
    and the finite-difference Z3 encoding on synthetic samples.
    """
    # Synthetic physical parameter cases.  The closed-form denominator is fixed
    # to the Molati/HOL Light form 1 + 5*I*exp(mu*t/(5*I)); there is no free B.
    cases = (("P1",4.2e-3,0.10),("P2",5.0e-3,0.08),("P3",3.5e-3,0.12))
    fps_values = (60.0,120.0,240.0,480.0)
    theta0 = math.radians(10.0)
    points: List[BridgePoint] = []
    orders = []

    for case_id,I,mu in cases:
        k = synthetic_k(theta0,I,mu)
        previous = None
        for fps in fps_values:
            dt = 1/fps
            n = max(5,int(round(0.075*fps))+1)
            exact = [closed_form_theta(i*dt,I,mu,k) for i in range(n)]
            max_res = max(abs(ode_residual(exact,i,dt,I,mu,k)) for i in range(1,n-1))
            bound = truncation_bound(dt,I,mu,k)
            positive = z3_discrete_ode(exact,dt,I,mu,k,bound)

            bad = list(exact)
            bad[len(bad)//2] += math.radians(FIXED_NEGATIVE_CONTROL_DEG)
            negative = z3_discrete_ode(bad,dt,I,mu,k,bound)

            smallest = None
            for deg in NEGATIVE_SENSITIVITY_GRID_DEG:
                probe = list(exact)
                probe[len(probe)//2] += math.radians(deg)
                if z3_discrete_ode(probe,dt,I,mu,k,bound) == "UNSAT":
                    smallest = deg
                    break

            order = None
            if previous is not None and previous[0] > 0 and max_res > 0:
                order = math.log(previous[0]/max_res)/math.log(previous[1]/dt)
                if math.isfinite(order):
                    orders.append(order)
            points.append(BridgePoint(case_id,I,mu,k,fps,n,max_res,bound,order,positive,negative,smallest))
            previous = (max_res,dt)

    overall_pos = "SAT" if all(p.encoding == "SAT" for p in points) else "FAIL"
    overall_neg = "UNSAT" if all(p.negative_control == "UNSAT" for p in points) else "FAIL"
    return BridgeResult(overall_pos, overall_neg, points, float(np.median(orders)) if orders else None)


# =============================================================================
# 5. Printing
# =============================================================================

def render_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    text = [[str(x) for x in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in text:
        for i,x in enumerate(row):
            widths[i] = max(widths[i],len(x))
    def fmt(row):
        return " | ".join(str(x).ljust(widths[i]) for i,x in enumerate(row))
    return "\n".join([fmt(headers), "-+-".join("-"*w for w in widths)] + [fmt(r) for r in text])


def matrix_text(matrix: np.ndarray, rows: Sequence[str], cols: Sequence[str]) -> str:
    headers = ["Intended\\Measured"] + [f"{f}({FINGER_NAMES[f]})" for f in cols]
    data = []
    for i,r in enumerate(rows):
        values = []
        for j in range(len(cols)):
            value = float(matrix[i, j])
            values.append(f"{value:.2f}" if math.isfinite(value) else "--")
        data.append([f"{r}({FINGER_NAMES[r]})"] + values)
    return render_table(headers,data)


def print_target_joint_diagnostics(analyses: Mapping[str,PoseAnalysis]) -> None:
    print("\nB. TARGET-FINGER JOINT-LEVEL ENDPOINT DIAGNOSTICS")
    print("-------------------------------------------------")
    neutral_raw = angle.calculate_raw_angles(analyses["N"].pose.points,HANDEDNESS)
    for target in FINGER_ORDER:
        target_raw = angle.calculate_raw_angles(analyses[target].pose.points,HANDEDNESS)
        rows=[]
        signed=0.0
        excursion=0.0
        complete = True
        for key in FLEXION_KEYS[target]:
            nv, tv = neutral_raw[key], target_raw[key]
            if nv is None or tv is None:
                complete = False
                rows.append([key[0].upper(), "--" if nv is None else f"{float(nv):.2f}",
                             "--" if tv is None else f"{float(tv):.2f}", "--", "--"])
                continue
            n=float(nv)
            t=float(tv)
            d=circular_difference(t,n)
            signed += d
            excursion += abs(d)
            rows.append([key[0].upper(), f"{n:.2f}", f"{t:.2f}", f"{d:.2f}", f"{abs(d):.2f}"])
        print(f"\n{target} ({FINGER_NAMES[target]}) target, frame {POSES[target].frame_id}")
        print(render_table(["Joint","Straight","Target","Delta","|Delta|"],rows))
        print(f"Signed activation score: {signed:.2f} deg" if complete else "Signed activation score: -- (not observable)")
        print(f"Total endpoint excursion: {excursion:.2f} deg" if complete else "Total endpoint excursion: -- (not observable)")


def print_witness_diagnostics(results: Sequence[AtomicResult], analyses: Mapping[str,PoseAnalysis]) -> None:
    witnesses=[r.witness for r in results if r.witness is not None]
    if not witnesses:
        return
    print("\nC. EXACT-WITNESS JOINT DIAGNOSTICS")
    print("----------------------------------")
    for w in witnesses:
        n0=analyses["N"].pose.points
        t0=analyses[w.pose_target].pose.points
        nominal = joint_changes(n0,t0)[w.finger]
        exact = joint_changes(n0+w.neutral_delta,t0+w.target_delta)[w.finger]
        print(f"\nPose {w.pose_target}, {w.property_kind}/{w.finger}: nominal -> exact witness")
        rows=[]
        for key in FLEXION_KEYS[w.finger]:
            kt=key_text(key)
            rows.append([key[0].upper(),f"{nominal[kt]:.2f}",f"{exact[kt]:.2f}"])
        print(render_table(["Joint","Nominal Delta","Witness Delta"],rows))
        print(f"Aggregate exact value: {w.exact_change_deg:.3f} deg; threshold: {w.threshold_deg:.3f}; margin: {w.margin_deg:.3f}")


def print_results(analyses, signed5, excursion5, long4, ratios, contrast, qc,
                  sensitivity, summaries, atomic, bridge,
                  witness_registry_path: Optional[Path] = None):
    print("\n" + "="*120)
    print("FINAL B-C-D HAND POSTURE / Z3 / HOL LIGHT-Z3 CONSISTENCY ANALYSIS")
    print(f"Angle/ROM core: {angle.METHOD_VERSION} ({angle.METHOD_NAME})")
    print("="*120)
    print("Frames: N=262419, T=254800, I=259136, M=256762, R=257266, L=257689")
    print(f"Full landmark uncertainty: {FULL_RADIUS_MM:g} mm per landmark; segment tolerance: ±{SEGMENT_TOLERANCE_MM:g} mm")
    print(
        f"Z3 timeout policy: {Z3_TIMEOUT_MS} ms normal; UNKNOWN-only retries at "
        f"{Z3_RETRY_TIMEOUT_MS} and {Z3_FINAL_RETRY_TIMEOUT_MS} ms; unresolved "
        f"outer queries rerun serially at {Z3_SERIAL_UNKNOWN_TIMEOUTS_MS} ms"
    )
    print(
        "Witness-registry replay: "
        + ("DISABLED" if witness_registry_path is None else f"ENABLED ({witness_registry_path})")
    )
    print(f"Nonlinear-search seed: {RANDOM_SEED}; remainder seeds: {tuple(angle.DEFAULT_REMAINDER_SEEDS)}; held-out seeds: {tuple(angle.DEFAULT_HELDOUT_SEEDS)}")

    print("\nB. FIVE-FINGER SIGNED TARGET-FLEXION RESPONSE MATRIX (deg)")
    print(matrix_text(signed5,FINGER_ORDER,FINGER_ORDER))
    print("\nB. FIVE-FINGER ENDPOINT EXCURSION MATRIX (deg)")
    print(matrix_text(excursion5,FINGER_ORDER,FINGER_ORDER))
    print("\nB. PRIMARY 4x4 LONG-FINGER ENDPOINT EXCURSION MATRIX (deg)")
    print(matrix_text(long4,LONG_FINGERS,LONG_FINGERS))

    print("\nB. DESCRIPTIVE ENDPOINT CO-MOVEMENT RATIOS (%)")
    ratio_rows=[]
    for i,f in enumerate(LONG_FINGERS):
        ratio_rows.append([f]+[
            "--" if i == j or not math.isfinite(float(ratios[i, j])) else f"{ratios[i,j]:.1f}"
            for j in range(4)
        ])
    print(render_table(["Target"]+list(LONG_FINGERS),ratio_rows))

    print("\nB. EXPLORATORY ENDPOINT CONTRAST INDEX")
    for f,v in zip(LONG_FINGERS,contrast):
        print(f"  {f} ({FINGER_NAMES[f]}): {v:.4f}" if math.isfinite(float(v)) else f"  {f} ({FINGER_NAMES[f]}): --")

    print("\nB. STATIC ENDPOINT RESPONSE QC")
    qrows=[]
    for target,tval,strongest,rank,maxoff,ratio,flags in qc:
        qrows.append([
            target,
            f"{tval:.2f}" if math.isfinite(tval) else "--",
            strongest,
            "--" if rank is None else rank,
            f"{maxoff:.2f}",
            f"{ratio:.2f}" if math.isfinite(ratio) else "--",
            ",".join(flags) or "none",
        ])
    print(render_table(["Pose","Target |Delta|","Strongest","Rank","Max off-target","Off/target","Flags"],qrows))

    print("\nB. NOMINAL CO-MOVEMENT-THRESHOLD SENSITIVITY")
    srows=[[f"{tau:.2f}",target,",".join(fs) or "none",len(fs)] for tau,target,fs in sensitivity]
    print(render_table(["Threshold","Pose","Nominal co-moving long fingers","Count"],srows))

    print_target_joint_diagnostics(analyses)

    print("\nC. NOMINAL POSTURE-STATE SUMMARY")
    rows=[]
    for s in summaries:
        rows.append([
            s.target,
            s.frame_id,
            f"{s.target_change_deg:.2f}" if math.isfinite(s.target_change_deg) else "--",
            "--" if s.active is None else ("YES" if s.active else "NO"),
            ",".join(s.comoving_long_fingers) or "none",
            "--" if s.thumb_comovement_deg is None else f"{s.thumb_comovement_deg:.2f}",
            s.classification,
        ])
    print(render_table(["Pose","Frame","Target Delta","Active?","Co-moving long fingers","Thumb move","Classification"],rows))

    print("\nC. ATOMIC UNCERTAINTY-AWARE Z3 VERIFICATION")
    rows=[]
    for r in atomic:
        rows.append([r.pose_target,"ACT" if r.property_kind=="TARGET_ACTIVATION" else "COMOV",r.finger,"--" if not math.isfinite(r.nominal_change_deg) else f"{r.nominal_change_deg:.2f}",r.nominal_label,f"{r.threshold_deg:.2f}","--" if r.local_radius_mm is None else f"{r.local_radius_mm:.2f}","--" if r.pair_remainder_deg is None else f"{r.pair_remainder_deg:.2f}",r.outer_z3,r.inner_z3,"YES" if r.witness else "NO","--" if not r.witness else f"{r.witness.witness_radius_mm:.3f}","YES" if r.soundness_alarm else "NO",outcome_category(r),r.evidence])
    print(render_table(["Pose","Property","Finger","Nominal","State","Threshold","Local r","Pair rem","Outer Z3","Inner Z3","Witness","Witness r","Alarm","Outcome category","Detailed evidence"],rows))

    print("\nC. OUTCOME COUNTS (TERMINAL OUTER STATUS)")
    count_rows=[]
    for target in FINGER_ORDER + ("Total",):
        selected = atomic if target == "Total" else [r for r in atomic if r.pose_target == target]
        outer = [final_solver_status(r.outer_z3) for r in selected]
        categories = [outcome_category(r) for r in selected]
        count_rows.append([
            target,
            len(selected),
            outer.count("SAT"),
            outer.count("UNSAT"),
            outer.count("UNKNOWN"),
            outer.count("NOT_RUN"),
            categories.count("VALIDATED WITNESS"),
            categories.count("LOCAL ROBUSTNESS UNDER EMPIRICAL REMAINDER MODEL"),
            categories.count("SOLVER UNKNOWN"),
            categories.count("INCONCLUSIVE"),
            sum(r.soundness_alarm for r in selected),
        ])
    print(render_table(
        ["Target","Properties","SAT","UNSAT","UNKNOWN","Not run","Witness","Local robust","Solver unknown","Inconclusive","Alarm"],
        count_rows,
    ))

    print("\nEXACT OPPOSITE-STATE WITNESSES")
    for r in atomic:
        if r.witness:
            w=r.witness
            print(f"  Pose {w.pose_target}, {w.property_kind}/{w.finger}: exact={w.exact_change_deg:.3f} deg, threshold={w.threshold_deg:.3f}, margin={w.margin_deg:.3f}, witness_r={w.witness_radius_mm:.3f} mm, source={w.source}")
    print_witness_diagnostics(atomic,analyses)

    print("\nD. COMPUTATIONAL CLOSED-FORM / Z3 CONSISTENCY BRIDGE")
    print("NOTE: this is separate from the HOL Light formal proof; the Python program does not invoke HOL Light.")
    print(f"Overall SMT encoding agreement: {bridge.encoding_agreement}")
    print(f"Overall fixed 1-deg negative control: {bridge.fixed_negative_control}")
    rows=[]
    for p in bridge.points:
        rows.append([p.case_id,f"{p.inertia:.4g}",f"{p.damping:.4g}",f"{p.k:.5g}",f"{p.fps:g}",p.samples,f"{p.max_residual:.3e}",f"{p.bound:.3e}","--" if p.order is None else f"{p.order:.3f}",p.encoding,p.negative_control,"--" if p.smallest_rejected_deg is None else f"{p.smallest_rejected_deg:g} deg"])
    print(render_table(["Case","I","mu","k","fps","samples","max|res|","bound","order","encoding","1deg neg","smallest rejected"],rows))
    print(f"Median observed finite-difference residual convergence order: {bridge.median_order:.3f}" if bridge.median_order is not None else "Median order: --")


# =============================================================================
# 6. Main pipeline
# =============================================================================

def _analyze_pose_job(code: str):
    return code, analyze_pose(POSES[code])

def _verify_target_job(args):
    target, neutral, target_pose, signed, excursion, witness_registry_path = args
    return verify_pose(
        neutral, target_pose, signed, excursion, target, witness_registry_path
    )

def final_solver_status(trace: str) -> str:
    """Return the terminal diagnostic status while ignoring retry syntax.

    Inner traces may contain raw-boundary and margin-refinement queries.
    ``UNKNOWN->SAT`` and ``SAT`` normalize to the same terminal status.  This
    function is diagnostic only; solver paths are not scientific outcomes.
    """
    status = str(trace).strip()
    for marker in ("/SERIAL:", "/REFINED:", "/RAW:"):
        if marker in status:
            status = status.rsplit(marker, 1)[1]
    if "->" in status:
        status = status.rsplit("->", 1)[1]
    return status if status in {"SAT", "UNSAT", "UNKNOWN", "NOT_RUN", "REPLAYED"} else status


def witness_scope(result: AtomicResult) -> str:
    """Classify a witness by scientific radius without comparing coordinates."""
    if result.witness is None:
        return "NO_WITNESS"
    if result.local_radius_mm is None:
        return "NO_STABLE_LOCAL_RADIUS"
    if result.witness.witness_radius_mm <= float(result.local_radius_mm) + 1e-7:
        return "WITHIN_LOCAL_RADIUS"
    return "OUTSIDE_LOCAL_RADIUS"


def _rounded_optional(value: Optional[float]) -> Optional[float]:
    """Quantize audit scalars so insignificant floating noise cannot fail it."""
    return None if value is None else round(float(value), 6)


def repeatability_signatures(summaries, atomic, bridge) -> Tuple[Tuple[object, ...], Tuple[object, ...]]:
    """Return separate scientific and solver-path repeatability signatures.

    The scientific signature determines audit success.  It records nominal
    states, radii, final evidence categories, exact witness values/scopes, and
    soundness alarms.  Raw SAT/UNSAT/UNKNOWN paths belong to the diagnostic
    signature because an exact validated witness supersedes candidate-search
    timing without erasing that timing information from the audit trail.
    """
    scientific_atomic = tuple(
        (
            r.pose_target,
            r.property_kind,
            r.finger,
            r.nominal_label,
            _rounded_optional(r.local_radius_mm),
            _rounded_optional(r.pair_remainder_deg),
            outcome_category(r),
            bool(r.witness),
            witness_scope(r),
            None if r.witness is None else round(float(r.witness.exact_change_deg), 6),
            None if r.witness is None else round(float(r.witness.witness_radius_mm), 6),
            bool(r.soundness_alarm),
        )
        for r in atomic
    )
    scientific_summary = tuple(
        (s.target, s.active, tuple(s.comoving_long_fingers), s.classification)
        for s in summaries
    )
    scientific_bridge = (
        bridge.encoding_agreement,
        bridge.fixed_negative_control,
        tuple((p.case_id, p.fps, p.encoding, p.negative_control) for p in bridge.points),
    )

    solver_path = tuple(
        (
            r.pose_target,
            r.property_kind,
            r.finger,
            bool(r.outer_retry_used),
            "UNKNOWN->" in r.inner_z3,
            "/RAW:" in r.inner_z3,
            r.outer_z3,
            r.inner_z3,
            r.evidence,
            None if r.witness is None else r.witness.source,
        )
        for r in atomic
    )
    return (
        (scientific_summary, scientific_atomic, scientific_bridge),
        solver_path,
    )


def run_once(
    print_full_results: bool = True,
    export_registry_path: Optional[Path] = None,
    witness_registry_path: Optional[Path] = None,
) -> Tuple[Tuple[object, ...], Tuple[object, ...], float]:
    if not angle.HAVE_Z3:
        raise RuntimeError("Z3 is unavailable. Install z3-solver.")

    start = time.perf_counter()
    codes = ("N",) + FINGER_ORDER
    if print_full_results:
        print("Analyzing six poses...", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        analyses = dict(pool.map(_analyze_pose_job, codes))

    signed5, excursion5 = response_matrices(analyses)
    long4 = long_finger_matrix(excursion5)
    ratios, contrast = comovement_metrics(long4)
    qc = response_qc(excursion5)
    sensitivity = threshold_sensitivity(excursion5)

    if print_full_results:
        print("Verifying target activation/co-movement...", flush=True)
    jobs = [
        (t, analyses["N"], analyses[t], signed5, excursion5, witness_registry_path)
        for t in FINGER_ORDER
    ]
    with ProcessPoolExecutor(max_workers=5) as pool:
        verified = list(pool.map(_verify_target_job, jobs))

    # Retry unresolved outer queries only after the worker pool has closed.
    # This keeps the final scientific category from depending on contention
    # among the five target-pose verification processes.
    for summary, results in verified:
        for result in results:
            resolve_outer_unknown_serial(
                analyses["N"], analyses[result.pose_target], result
            )
        update_uncertainty_summary(summary, results)

    summaries = [summary for summary, _ in verified]
    atomic = [r for _, results in verified for r in results]

    if export_registry_path is not None:
        export_witness_registry(atomic, Path(export_registry_path))
        if print_full_results:
            print(f"Exported validated witnesses to {export_registry_path}", flush=True)

    if print_full_results:
        print("Running separate computational closed-form/Z3 consistency test...", flush=True)
    bridge = run_hol_light_z3_bridge()

    elapsed = time.perf_counter() - start
    if print_full_results:
        print_results(
            analyses, signed5, excursion5, long4, ratios, contrast,
            qc, sensitivity, summaries, atomic, bridge, witness_registry_path,
        )
        print(f"\nTotal runtime: {elapsed:.2f} s")

    scientific_signature, solver_path_signature = repeatability_signatures(
        summaries, atomic, bridge
    )
    return scientific_signature, solver_path_signature, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Neutral-to-target uncertainty-aware hand verification"
    )
    parser.add_argument(
        "--repeatability-audit",
        action="store_true",
        help=(
            "Run the complete analysis three times with the same fixed settings "
            "and silently compare final scientific outcomes."
        ),
    )
    parser.add_argument(
        "--witness-registry",
        type=Path,
        metavar="PATH",
        help=(
            "Explicitly replay and revalidate witnesses from PATH. Registry "
            "replay is disabled when this option is omitted."
        ),
    )
    parser.add_argument(
        "--export-witness-registry",
        nargs="?",
        const=str(DEFAULT_WITNESS_REGISTRY_PATH),
        metavar="PATH",
        help=(
            "Export all exact nonlinear witnesses from this run as a versioned "
            "JSON registry. If PATH is omitted, use the neutral-to-target "
            "results folder. Exporting does not enable registry replay."
        ),
    )
    args = parser.parse_args()

    if args.repeatability_audit and args.export_witness_registry:
        parser.error("Export the witness registry in a single run before auditing repeatability.")

    if not args.repeatability_audit:
        export_path = (
            None if not args.export_witness_registry
            else Path(args.export_witness_registry)
        )
        run_once(
            print_full_results=True,
            export_registry_path=export_path,
            witness_registry_path=args.witness_registry,
        )
        return

    scientific_signatures = []
    solver_path_signatures = []
    for run_index in range(3):
        scientific, solver_path, _ = run_once(
            print_full_results=(run_index == 0),
            witness_registry_path=args.witness_registry,
        )
        scientific_signatures.append(scientific)
        solver_path_signatures.append(solver_path)

    scientific_consistent = all(
        signature == scientific_signatures[0]
        for signature in scientific_signatures[1:]
    )
    # Solver-path variation is retained internally for diagnostics.  It does
    # not affect the scientific audit and is intentionally not printed.
    _solver_path_variation_observed = any(
        signature != solver_path_signatures[0]
        for signature in solver_path_signatures[1:]
    )
    if not scientific_consistent:
        raise RuntimeError(
            "Repeatability audit detected inconsistent final results."
        )
    print("Repeatability audit: PASS (three identical scientific result sets).")
    print(
        "Solver-path variation observed: "
        + ("YES (diagnostic only)" if _solver_path_variation_observed else "NO")
    )


if __name__ == "__main__":
    main()
