from __future__ import annotations
from dataclasses import dataclass
from decimal import Decimal
import ctypes
import ctypes.util
import math
import time
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

Z3_BACKEND = "none"
_Z3_C = None
try:
    from z3 import Real, Solver, sat, unsat  # type: ignore
    Z3_BACKEND = "z3py"
except Exception:
    try:
        lib = ctypes.util.find_library("z3")
        if lib:
            _Z3_C = ctypes.CDLL(lib)
            Z3_BACKEND = "c-api"
    except Exception:
        pass
HAVE_Z3 = Z3_BACKEND != "none"

METHOD_NAME = "HYBRID_Z3_ADAPTIVE_LOCAL_OUTER_INNER_NONLINEAR_VALIDATION"
METHOD_VERSION = "2026-09-04-LATERALITY-FULL-ANGLE-OBSERVABILITY"
ROM_VARIANT = "ROM_MAXIMA"
AngleKey = Tuple[str, str]
EPS = 1e-9
NEUTRAL_THRESHOLD_DEG = 0.5

# -----------------------------------------------------------------------------
# Input pose and ROM maxima
# -----------------------------------------------------------------------------

POSE_242499_2324: Mapping[str, object] = {
    "frame": 242499, "hand_id": 2324, "handedness": "right",
    "points": np.array([
        [49.67,297.18,18.20],[0.43,303.76,46.35],[41.53,293.92,70.16],
        [64.89,289.06,83.51],[82.26,286.34,90.59],[75.89,289.11,36.26],
        [109.68,283.52,34.73],[132.37,282.70,34.90],[150.46,282.75,35.10],
        [73.91,288.13,16.52],[110.10,276.14,8.67],[135.58,269.40,3.69],
        [153.34,265.44,0.52],[64.72,292.76,-4.13],[100.59,279.62,-11.64],
        [120.53,273.26,-17.26],[136.17,272.46,-21.33],[51.89,300.40,-18.24],
        [75.30,306.12,-24.94],[86.91,315.30,-25.63],[88.78,322.51,-23.09],
    ], dtype=float),
}

ROM_MAXIMA: Mapping[str, Mapping[str, float]] = {
    "thumb_tmc":{"flex":90.,"ext":15.,"aa":60.}, "thumb_mcp":{"flex":80.,"ext":0.,"aa":5.},
    "thumb_ip":{"flex":80.,"ext":10.,"aa":5.}, "index_cmc":{"flex":5.,"ext":0.,"aa":0.},
    "index_mcp":{"flex":90.,"ext":40.,"aa":60.}, "index_pip":{"flex":110.,"ext":0.,"aa":0.},
    "index_dip":{"flex":90.,"ext":5.,"aa":0.}, "middle_cmc":{"flex":5.,"ext":0.,"aa":0.},
    "middle_mcp":{"flex":90.,"ext":40.,"aa":45.}, "middle_pip":{"flex":110.,"ext":0.,"aa":0.},
    "middle_dip":{"flex":90.,"ext":5.,"aa":0.}, "ring_cmc":{"flex":10.,"ext":0.,"aa":0.},
    "ring_mcp":{"flex":90.,"ext":40.,"aa":45.}, "ring_pip":{"flex":120.,"ext":0.,"aa":0.},
    "ring_dip":{"flex":90.,"ext":5.,"aa":0.}, "little_cmc":{"flex":15.,"ext":0.,"aa":0.},
    "little_mcp":{"flex":90.,"ext":40.,"aa":50.}, "little_pip":{"flex":135.,"ext":0.,"aa":0.},
    "little_dip":{"flex":90.,"ext":5.,"aa":0.},
}

FINGERS = {
    "index":(5,6,7,8), "middle":(9,10,11,12),
    "ring":(13,14,15,16), "little":(17,18,19,20),
}
JOINT_ORDER = (
    "thumb_tmc","thumb_mcp","thumb_ip","index_cmc","index_mcp","index_pip","index_dip",
    "middle_cmc","middle_mcp","middle_pip","middle_dip","ring_cmc","ring_mcp","ring_pip","ring_dip",
    "little_cmc","little_mcp","little_pip","little_dip",
)
PROXY_JOINTS = {"thumb_tmc","index_cmc","middle_cmc","ring_cmc","little_cmc"}
LONG_FINGER_MCP_AA_PROXY_JOINTS = {"index_mcp","middle_mcp","ring_mcp","little_mcp"}
UNOBSERVABLE_AA_JOINTS = {
    "thumb_ip","index_pip","index_dip","middle_pip","middle_dip",
    "ring_pip","ring_dip","little_pip","little_dip",
}
VERIFIED_DOF_KEYS: Tuple[AngleKey, ...] = (
    ("thumb_mcp","fe"), ("thumb_mcp","aa"), ("thumb_ip","fe"),
    ("index_mcp","fe"), ("index_pip","fe"), ("index_dip","fe"),
    ("middle_mcp","fe"), ("middle_pip","fe"), ("middle_dip","fe"),
    ("ring_mcp","fe"), ("ring_pip","fe"), ("ring_dip","fe"),
    ("little_mcp","fe"), ("little_pip","fe"), ("little_dip","fe"),
)
EXPECTED_Z3_ANATOMICAL_DOFS = len(VERIFIED_DOF_KEYS)
REFERENCE_DIRECTION_KEYS = {("middle_cmc","aa")}

GEOMETRY_SEGMENTS = (
    ("thumb_palm",0,1),("thumb_metacarpal",1,2),("thumb_proximal",2,3),("thumb_distal",3,4),
    ("index_palm",0,5),("index_proximal",5,6),("index_middle",6,7),("index_distal",7,8),
    ("middle_palm",0,9),("middle_proximal",9,10),("middle_middle",10,11),("middle_distal",11,12),
    ("ring_palm",0,13),("ring_proximal",13,14),("ring_middle",14,15),("ring_distal",15,16),
    ("little_palm",0,17),("little_proximal",17,18),("little_middle",18,19),("little_distal",19,20),
    ("palm_index_middle",5,9),("palm_middle_ring",9,13),("palm_ring_little",13,17),
)

# Full-analysis settings. Fixed full-analysis settings.
DEFAULT_LANDMARK_RADIUS_MM = 2.0
DEFAULT_FD_STEP_MM = 0.01
DEFAULT_SEGMENT_LENGTH_TOLERANCE_MM = 1.0
DEFAULT_ADAPTIVE_SURROGATE_RADII_MM = (2.0,1.0,0.5,0.25)
FULL_ANALYSIS_REMAINDER_STAGES = (500,2000,10000)
DEFAULT_REMAINDER_SEEDS = (242499,1729,8675309)
FULL_ANALYSIS_HELDOUT_REMAINDER_SAMPLES = 5000
DEFAULT_HELDOUT_SEEDS = (314159,271828,161803)
DEFAULT_REMAINDER_SAFETY_FACTOR = 1.25
DEFAULT_REMAINDER_FLOOR_DEG = 0.05
DEFAULT_REMAINDER_STABILITY_REL = 0.10
DEFAULT_REMAINDER_STABILITY_ABS_DEG = 0.10
FULL_ANALYSIS_TIMEOUT_MS = 5000
FULL_ANALYSIS_GLOBAL_TIMEOUT_MS = 5000
# A decisive whole-hand boundary query is worth a longer retry because the
# shared-perturbation cardinality result is a primary contribution.
FULL_ANALYSIS_GLOBAL_BOUNDARY_TIMEOUT_MS = 60000
FULL_ANALYSIS_GLOBAL_MAX_QUERIES = 12
DEFAULT_GLOBAL_REFINEMENT_SAMPLES = 128
DEFAULT_RANDOM_SEED = 242499
DEFAULT_INNER_WITNESS_MARGIN_SCALE = 1.0
DEFAULT_SVD_RELATIVE_GAP_WARNING = 0.10
# A flexion/extension or MCP abduction/adduction angle is not considered
# observable when either defining segment has less than 20% of its length in
# the relevant rotation plane. This extends the pre-existing MCP-AA guard and
# prevents normalization of any nearly zero projected vector.
MIN_IN_PLANE_PROJECTION_RATIO = 0.20
AA_SIGN_CONVENTION = "laterality-normalized; positive sign is mirror-invariant"

# -----------------------------------------------------------------------------
# 1. Angle calculation
# -----------------------------------------------------------------------------

def _norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(v))

def _unit(v: np.ndarray, name: str="vector") -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = _norm(v)
    if not math.isfinite(n) or n < EPS:
        raise ValueError(f"Degenerate {name}.")
    return v / n

def _project(v: np.ndarray, normal: np.ndarray) -> np.ndarray:
    n = _unit(normal, "projection normal")
    return np.asarray(v, dtype=float) - float(np.dot(v, n)) * n

def _wrap_deg(a: float) -> float:
    a = (float(a)+180.0)%360.0-180.0
    return 180.0 if a <= -180.0+1e-12 else a

def _circular_difference_deg(a: float, b: float) -> float:
    return _wrap_deg(float(a)-float(b))

def signed_angle_about_axis_deg(first: np.ndarray, second: np.ndarray, axis: np.ndarray) -> float:
    axis = _unit(axis, "angle axis")
    a = _unit(_project(first,axis), "first projected segment")
    b = _unit(_project(second,axis), "second projected segment")
    s = float(np.dot(axis, np.cross(a,b)))
    c = float(np.clip(np.dot(a,b), -1.0, 1.0))
    return float(math.degrees(math.atan2(s,c)))

def elevation_deg(v: np.ndarray, plane_normal: np.ndarray) -> float:
    v = _unit(v, "elevation vector")
    n = _unit(plane_normal, "plane normal")
    p = _project(v,n)
    return float(math.degrees(math.atan2(float(np.dot(v,n)), _norm(p))))

def validate_points(points: np.ndarray) -> np.ndarray:
    p = np.asarray(points, dtype=float)
    if p.shape != (21,3):
        raise ValueError(f"Expected shape (21,3), received {p.shape}.")
    if not np.all(np.isfinite(p)):
        raise ValueError("All keypoint coordinates must be finite.")
    for chain in ((1,2,3,4),(5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20)):
        for a,b in zip(chain,chain[1:]):
            if _norm(p[b]-p[a]) < EPS:
                raise ValueError(f"Zero-length segment {a}->{b}.")
    return p

def palm_svd_conditioning(points: np.ndarray) -> Tuple[float,float,float,float]:
    palm=np.asarray(points,dtype=float)[[0,5,9,13,17]]
    centre=palm.mean(axis=0)
    s=np.linalg.svd(palm-centre,full_matrices=False,compute_uv=False)
    sigma2,sigma3=float(s[1]),float(s[2])
    gap=sigma2-sigma3
    rel_gap=gap/max(sigma2,EPS)
    return sigma2,sigma3,gap,rel_gap

def palm_frame(points: np.ndarray, handedness: str) -> Tuple[np.ndarray,np.ndarray,np.ndarray]:
    if handedness.lower() not in {"left","right"}:
        raise ValueError("handedness must be left or right")
    palm = points[[0,5,9,13,17]]
    centre = palm.mean(axis=0)
    _,s,v = np.linalg.svd(palm-centre, full_matrices=False)
    if s[1] < EPS:
        raise ValueError("Palm landmarks are nearly collinear.")
    normal = _unit(v[-1], "palm normal")
    # Preserve the original laterality convention for the normal.  The previous
    # code then flipped the transverse axis twice; those two flips cancelled.
    preferred = _unit(np.cross(points[17]-points[0], points[5]-points[0]), "handed palm normal")
    if handedness.lower()=="right":
        preferred = -preferred
    if float(np.dot(normal,preferred)) < 0:
        normal = -normal
    longitudinal = _unit(_project(points[9]-points[0],normal), "palm longitudinal axis")
    transverse = _unit(np.cross(normal,longitudinal), "palm transverse axis")
    if float(np.dot(np.cross(longitudinal,transverse),normal)) <= 0:
        raise RuntimeError("Palm frame is not right-handed.")
    return normal,longitudinal,transverse

def hinge_axis(parent: np.ndarray, palm_normal: np.ndarray) -> np.ndarray:
    return _unit(np.cross(_project(parent,palm_normal),palm_normal), "joint flexion axis")

def in_plane_projection_ratio(vector: np.ndarray, palm_normal: np.ndarray) -> float:
    """Return the fraction of a segment observable in the palm plane."""
    v=np.asarray(vector,dtype=float)
    length=_norm(v)
    if length<EPS:
        return 0.0
    return float(_norm(_project(v,palm_normal))/length)

def flexion_extension_deg(parent: np.ndarray, child: np.ndarray, palm_normal: np.ndarray,
                          project_reference: bool=False) -> Optional[float]:
    """Return flexion/extension only when its hinge axis is observable."""
    projected=_project(parent,palm_normal)
    if in_plane_projection_ratio(parent,palm_normal)<MIN_IN_PLANE_PROJECTION_RATIO:
        return None
    axis=hinge_axis(parent,palm_normal)
    if in_plane_projection_ratio(child,axis)<MIN_IN_PLANE_PROJECTION_RATIO:
        return None
    reference=projected if project_reference else parent
    return signed_angle_about_axis_deg(reference,child,axis)

def mcp_abduction_adduction_deg(ray: np.ndarray, proximal: np.ndarray, palm_normal: np.ndarray) -> Optional[float]:
    """Return MCP ab/ad when geometrically observable; otherwise return None.

    A near-out-of-palm-plane proximal phalanx has too little in-plane projection
    for a defensible ab/ad estimate.  In batch analysis this is missing evidence,
    not a fatal error and not a zero-degree angle.
    """
    r,p = _project(ray,palm_normal), _project(proximal,palm_normal)
    if min(in_plane_projection_ratio(ray,palm_normal),in_plane_projection_ratio(proximal,palm_normal))<MIN_IN_PLANE_PROJECTION_RATIO:
        return None
    return signed_angle_about_axis_deg(r,p,palm_normal)

def laterality_normalized_aa_deg(value: Optional[float], handedness: str) -> Optional[float]:
    """Use one signed ab/ad convention for anatomically mirrored hands."""
    if value is None:
        return None
    if handedness.lower() not in {"left","right"}:
        raise ValueError("handedness must be left or right")
    return float(value) if handedness.lower()=="right" else -float(value)

def angle_observability_ratio(points: np.ndarray, handedness: str, key: AngleKey) -> Optional[float]:
    """Return the minimum projection ratio used to accept an angle."""
    p=validate_points(points)
    normal,_,_=palm_frame(p,handedness)
    joint,movement=key
    if key==("thumb_mcp","aa"):
        return min(in_plane_projection_ratio(p[2]-p[1],normal),in_plane_projection_ratio(p[3]-p[2],normal))
    if movement!="fe":
        return None
    if joint=="thumb_mcp":
        parent,child=p[2]-p[1],p[3]-p[2]
    elif joint=="thumb_ip":
        parent,child=p[3]-p[2],p[4]-p[3]
    else:
        parts=joint.split("_",1)
        if len(parts)!=2 or parts[0] not in FINGERS:
            return None
        finger,level=parts
        mcp,pip,dip,tip=FINGERS[finger]
        if level=="mcp":
            parent,child=p[mcp]-p[0],p[pip]-p[mcp]
        elif level=="pip":
            parent,child=p[pip]-p[mcp],p[dip]-p[pip]
        elif level=="dip":
            parent,child=p[dip]-p[pip],p[tip]-p[dip]
        else:
            return None
    parent_ratio=in_plane_projection_ratio(parent,normal)
    if parent_ratio<MIN_IN_PLANE_PROJECTION_RATIO:
        return parent_ratio
    axis=hinge_axis(parent,normal)
    return min(parent_ratio,in_plane_projection_ratio(child,axis))

def calculate_raw_angles(points: np.ndarray, handedness: str) -> Dict[AngleKey, Optional[float]]:
    p = validate_points(points)
    normal,longitudinal,_ = palm_frame(p,handedness)
    out: Dict[AngleKey,Optional[float]] = {}
    tm,tp,td = p[2]-p[1], p[3]-p[2], p[4]-p[3]
    out[("thumb_tmc","fe")] = elevation_deg(tm,normal)
    out[("thumb_tmc","aa")] = laterality_normalized_aa_deg(signed_angle_about_axis_deg(longitudinal,tm,normal),handedness)
    out[("thumb_mcp","fe")] = flexion_extension_deg(tm,tp,normal)
    out[("thumb_mcp","aa")] = laterality_normalized_aa_deg(mcp_abduction_adduction_deg(tm,tp,normal),handedness)
    out[("thumb_ip","fe")] = flexion_extension_deg(tp,td,normal)
    out[("thumb_ip","aa")] = None
    for finger,(mcp,pip,dip,tip) in FINGERS.items():
        ray,prox,mid,dist = p[mcp]-p[0], p[pip]-p[mcp], p[dip]-p[pip], p[tip]-p[dip]
        out[(f"{finger}_cmc","fe")] = elevation_deg(ray,normal)
        out[(f"{finger}_cmc","aa")] = laterality_normalized_aa_deg(signed_angle_about_axis_deg(longitudinal,ray,normal),handedness)
        out[(f"{finger}_mcp","fe")] = flexion_extension_deg(ray,prox,normal,project_reference=True)
        out[(f"{finger}_mcp","aa")] = laterality_normalized_aa_deg(mcp_abduction_adduction_deg(ray,prox,normal),handedness)
        out[(f"{finger}_pip","fe")] = flexion_extension_deg(prox,mid,normal)
        out[(f"{finger}_pip","aa")] = None
        out[(f"{finger}_dip","fe")] = flexion_extension_deg(mid,dist,normal)
        out[(f"{finger}_dip","aa")] = None
    return out

def _rotate_about_axis_deg(v: np.ndarray, axis: np.ndarray, angle_deg: float) -> np.ndarray:
    a=_unit(axis,"rotation axis")
    x=np.asarray(v,dtype=float)
    q=math.radians(float(angle_deg))
    return x*math.cos(q)+np.cross(a,x)*math.sin(q)+a*float(np.dot(a,x))*(1.0-math.cos(q))

def _synthetic_sign_test_hand(handedness: str, index_mcp_angle_deg: float) -> np.ndarray:
    """Construct a simple hand for an internal FE sign round-trip test.

    The test checks consistency of the implemented signed-angle convention; it
    is not a substitute for external anatomical calibration against ground truth.
    """
    if handedness.lower() not in {"left","right"}:
        raise ValueError("handedness must be left or right")
    sx=1.0 if handedness.lower()=="right" else -1.0
    p=np.zeros((21,3),dtype=float)
    p[0]=[0.,0.,0.]
    # Thumb chain.
    p[1]=[-20.*sx,14.,0.]
    td=_unit(np.array([-0.45*sx,0.89,0.],dtype=float))
    p[2]=p[1]+24.*td
    p[3]=p[2]+20.*td
    p[4]=p[3]+17.*td
    # MCP locations define a planar palm.
    p[5]=[20.*sx,50.,0.]
    p[9]=[0.,55.,0.]
    p[13]=[-18.*sx,50.,0.]
    p[17]=[-34.*sx,44.,0.]
    # Straight long-finger chains follow each wrist-to-MCP ray.
    for mcp,pip,dip,tip in FINGERS.values():
        d=_unit(p[mcp]-p[0])
        p[pip]=p[mcp]+30.*d
        p[dip]=p[pip]+23.*d
        p[tip]=p[dip]+18.*d
    # Apply a known signed rotation to the index chain while leaving the palm fixed.
    normal,_,_=palm_frame(p,handedness)
    parent=_unit(_project(p[5]-p[0],normal))
    axis=hinge_axis(parent,normal)
    d=_unit(_rotate_about_axis_deg(parent,axis,index_mcp_angle_deg))
    p[6]=p[5]+30.*d
    p[7]=p[6]+23.*d
    p[8]=p[7]+18.*d
    return p

def run_sign_convention_self_test(tol_deg: float=1e-6) -> Mapping[str,float]:
    results={}
    for handedness in ("right","left"):
        for expected in (30.0,-20.0):
            pts=_synthetic_sign_test_hand(handedness,expected)
            measured=float(calculate_raw_angles(pts,handedness)[("index_mcp","fe")])
            err=abs(_circular_difference_deg(measured,expected))
            if err>tol_deg:
                raise RuntimeError(f"FE sign self-test failed for {handedness}: expected {expected:g} deg, got {measured:g} deg")
            results[f"{handedness}_{expected:+g}"]=measured
    # A pose and its anatomical mirror must have the same normalized AA sign.
    right=_synthetic_sign_test_hand("right",0.0)
    normal,_,_=palm_frame(right,"right")
    tp=right[3]-right[2]
    td=right[4]-right[3]
    right[3]=right[2]+_rotate_about_axis_deg(tp,normal,25.0)
    right[4]=right[3]+_rotate_about_axis_deg(td,normal,25.0)
    left=right.copy()
    left[:,0]*=-1.0
    right_aa=float(calculate_raw_angles(right,"right")[("thumb_mcp","aa")])
    left_aa=float(calculate_raw_angles(left,"left")[("thumb_mcp","aa")])
    if abs(_circular_difference_deg(right_aa,left_aa))>tol_deg:
        raise RuntimeError(f"AA mirror self-test failed: right {right_aa:g} deg, left {left_aa:g} deg")
    results["right_thumb_mcp_aa"]=right_aa
    results["left_thumb_mcp_aa"]=left_aa
    return results

def run_observability_self_test(tol: float=1e-9) -> Mapping[str,float]:
    """Check that either poorly projected angle vector is rejected."""
    points=_synthetic_sign_test_hand("right",0.0)
    normal,_,_=palm_frame(points,"right")
    middle_length=_norm(points[7]-points[6])
    distal=points[8]-points[7]
    points[7]=points[6]+middle_length*normal
    points[8]=points[7]+distal
    ratio=float(angle_observability_ratio(points,"right",("index_dip","fe")))
    value=calculate_raw_angles(points,"right")[("index_dip","fe")]
    if ratio>tol or value is not None:
        raise RuntimeError(f"Observability self-test failed: ratio={ratio:g}, angle={value}")
    points=_synthetic_sign_test_hand("right",0.0)
    normal,_,_=palm_frame(points,"right")
    parent=points[7]-points[6]
    axis=hinge_axis(parent,normal)
    distal_length=_norm(points[8]-points[7])
    points[8]=points[7]+distal_length*axis
    child_ratio=float(angle_observability_ratio(points,"right",("index_dip","fe")))
    child_value=calculate_raw_angles(points,"right")[("index_dip","fe")]
    if child_ratio>tol or child_value is not None:
        raise RuntimeError(f"Moving-segment observability self-test failed: ratio={child_ratio:g}, angle={child_value}")
    return {"index_dip_parent_ratio":ratio,"index_dip_child_ratio":child_ratio}

@dataclass(frozen=True)
class AngleRow:
    joint: str
    movement: str
    angle_deg: Optional[float]
    detected_motion: str
    measurement_status: str
    @property
    def z3_eligible(self) -> bool:
        return self.angle_deg is not None and self.measurement_status == "ANATOMICAL_DOF_ESTIMATE"

def movement_name(movement: str, value: Optional[float]) -> str:
    if value is None:
        return "NOT OBSERVABLE"
    if abs(value) <= NEUTRAL_THRESHOLD_DEG:
        return "Neutral"
    if movement == "fe":
        return "Flexion" if value > 0 else "Extension"
    return "Abduction" if value > 0 else "Adduction"

def build_angle_rows(points: np.ndarray, handedness: str) -> List[AngleRow]:
    raw = calculate_raw_angles(points,handedness)
    rows=[]
    for joint in JOINT_ORDER:
        for movement in ("fe","aa"):
            value = raw[(joint,movement)]
            if value is None or (movement=="aa" and joint in UNOBSERVABLE_AA_JOINTS):
                value,status = None,"NOT_OBSERVABLE"
            elif (joint,movement) in REFERENCE_DIRECTION_KEYS:
                status="REFERENCE_DIRECTION"
            elif joint in PROXY_JOINTS or (movement=="aa" and joint in LONG_FINGER_MCP_AA_PROXY_JOINTS):
                status="LANDMARK_PROXY"
            else:
                status="ANATOMICAL_DOF_ESTIMATE"
            value = None if value is None else _wrap_deg(value)
            rows.append(AngleRow(joint,movement,value,movement_name(movement,value),status))
    return rows

def rom_interval(joint: str, movement: str) -> Tuple[float,float]:
    r = ROM_MAXIMA[joint]
    return (-float(r["ext"]),float(r["flex"])) if movement=="fe" else (-float(r["aa"]),float(r["aa"]))

# -----------------------------------------------------------------------------
# 2. Jacobian and empirical local linearization remainder
# -----------------------------------------------------------------------------

def numerical_angle_jacobian(points: np.ndarray, handedness: str, keys: Sequence[AngleKey], step_mm: float) -> Dict[AngleKey,np.ndarray]:
    if step_mm <= 0 or not math.isfinite(step_mm):
        raise ValueError("finite-difference step must be positive")
    J = {k:np.zeros((21,3),dtype=float) for k in keys}
    for i in range(21):
        for a in range(3):
            plus,minus = points.copy(),points.copy()
            plus[i,a]+=step_mm
            minus[i,a]-=step_mm
            ap,am = calculate_raw_angles(plus,handedness),calculate_raw_angles(minus,handedness)
            for k in keys:
                if ap[k] is None or am[k] is None:
                    raise ValueError(f"Cannot linearize {k}")
                J[k][i,a] = _circular_difference_deg(float(ap[k]),float(am[k]))/(2*step_mm)
    return J

def _axis_probes(radius: float) -> Iterable[np.ndarray]:
    for i in range(21):
        for a in range(3):
            for sign in (-1.,1.):
                d=np.zeros((21,3))
                d[i,a]=sign*radius
                yield d

def _random_ball(rng: np.random.Generator, radius: float, boundary: bool) -> np.ndarray:
    d=rng.normal(size=(21,3))
    d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),EPS)
    mag=np.full((21,1),radius) if boundary else radius*np.power(rng.random((21,1)),1/3)
    return d*mag


def _bunit(v: np.ndarray) -> np.ndarray:
    n=np.linalg.norm(v,axis=-1)
    return v/np.where(n<EPS,np.nan,n)[...,None]

def _bproject(v: np.ndarray, n: np.ndarray) -> np.ndarray:
    n=_bunit(n)
    return v-np.sum(v*n,axis=-1)[...,None]*n

def _bsigned(first: np.ndarray, second: np.ndarray, axis: np.ndarray) -> np.ndarray:
    axis=_bunit(axis)
    a=_bunit(_bproject(first,axis))
    b=_bunit(_bproject(second,axis))
    return np.degrees(np.arctan2(np.sum(axis*np.cross(a,b),axis=-1),np.clip(np.sum(a*b,axis=-1),-1.,1.)))

def _verified_angles_batch(points: np.ndarray, handedness: str) -> Dict[AngleKey,np.ndarray]:
    p=np.asarray(points,dtype=float)
    palm=p[:,[0,5,9,13,17]]
    _,_,vh=np.linalg.svd(palm-palm.mean(axis=1,keepdims=True),full_matrices=False)
    normal=_bunit(vh[:,-1])
    preferred=_bunit(np.cross(p[:,17]-p[:,0],p[:,5]-p[:,0]))
    if handedness.lower()=="right":
        preferred=-preferred
    normal=np.where((np.sum(normal*preferred,axis=-1)<0)[:,None],-normal,normal)
    hinge=lambda parent:_bunit(np.cross(_bproject(parent,normal),normal))
    ratio=lambda parent:np.linalg.norm(_bproject(parent,normal),axis=-1)/np.maximum(np.linalg.norm(parent,axis=-1),EPS)
    def fe(parent,child,project_reference=False):
        axis=hinge(parent)
        value=_bsigned(_bproject(parent,normal) if project_reference else parent,child,axis)
        child_ratio=np.linalg.norm(_bproject(child,axis),axis=-1)/np.maximum(np.linalg.norm(child,axis=-1),EPS)
        observable=np.minimum(ratio(parent),child_ratio)>=MIN_IN_PLANE_PROJECTION_RATIO
        return np.where(observable,value,np.nan)
    tm,tp,td=p[:,2]-p[:,1],p[:,3]-p[:,2],p[:,4]-p[:,3]
    aa_sign=1.0 if handedness.lower()=="right" else -1.0
    out={("thumb_mcp","fe"):fe(tm,tp),
         ("thumb_mcp","aa"):aa_sign*_bsigned(tm,tp,normal),
         ("thumb_ip","fe"):fe(tp,td)}
    out[("thumb_mcp","aa")]=np.where(np.minimum(ratio(tm),ratio(tp))<MIN_IN_PLANE_PROJECTION_RATIO,np.nan,out[("thumb_mcp","aa")])
    for finger,(mcp,pip,dip,tip) in FINGERS.items():
        ray,prox,mid,dist=p[:,mcp]-p[:,0],p[:,pip]-p[:,mcp],p[:,dip]-p[:,pip],p[:,tip]-p[:,dip]
        out[(f"{finger}_mcp","fe")]=fe(ray,prox,True)
        out[(f"{finger}_pip","fe")]=fe(prox,mid)
        out[(f"{finger}_dip","fe")]=fe(mid,dist)
    return out

def _batch_remainders(points: np.ndarray, handedness: str, nominal: Mapping[AngleKey,float],
                      J: Mapping[AngleKey,np.ndarray], deltas: np.ndarray) -> Dict[AngleKey,np.ndarray]:
    exact=_verified_angles_batch(points[None,:,:]+deltas,handedness)
    out={}
    for k,v0 in nominal.items():
        linear=v0+np.einsum("nij,ij->n",deltas,J[k])
        out[k]=np.abs((exact[k]-linear+180.)%360.-180.)
    return out

def _finite_max(x: np.ndarray) -> float:
    x=x[np.isfinite(x)]
    return 0. if x.size==0 else float(np.max(x))


def _remainder_update(obs: Dict[AngleKey,float], points: np.ndarray, handedness: str, nominal: Mapping[AngleKey,float], J: Mapping[AngleKey,np.ndarray], delta: np.ndarray) -> None:
    try:
        exact=calculate_raw_angles(points+delta,handedness)
    except ValueError:
        return
    for k,v0 in nominal.items():
        if exact.get(k) is None:
            continue
        linear=v0+float(np.sum(J[k]*delta))
        r=abs(_circular_difference_deg(float(exact[k]),linear))
        if math.isfinite(r):
            obs[k]=max(obs[k],r)

def quantify_linearization_remainder_staged(points: np.ndarray, handedness: str, nominal: Mapping[AngleKey,float], J: Mapping[AngleKey,np.ndarray], radius_mm: float, stages: Sequence[int], seeds: Sequence[int], heldout_samples: int, heldout_seeds: Sequence[int], safety_factor: float, floor_deg: float, stability_rel: float, stability_abs_deg: float, fixed_remainder_deg: Optional[float]=None):
    stages=tuple(sorted(set(int(x) for x in stages)))
    if radius_mm<0 or not stages or min(stages)<=0:
        raise ValueError("invalid remainder radius/stages")
    if not seeds or not heldout_seeds or set(seeds)&set(heldout_seeds):
        raise ValueError("calibration and held-out seeds must be non-empty and disjoint")
    zeros={k:0. for k in nominal}
    if radius_mm<=0:
        audit={"radius_mm":0.,"stage_sample_counts_total":[],"heldout_samples_total":0,"stable_by_dof":{f"{k[0]}:{k[1]}":True for k in nominal},"all_stable":True,"final_observed_deg":{f"{k[0]}:{k[1]}":0. for k in nominal},"encoded_remainder_bounds_deg":{f"{k[0]}:{k[1]}":0. for k in nominal}}
        return zeros.copy(),zeros.copy(),audit

    if set(nominal).issubset(set(VERIFIED_DOF_KEYS)):
        axis=np.stack(list(_axis_probes(radius_mm)))
        axis_r=_batch_remainders(points,handedness,nominal,J,axis)
        axis_max={k:_finite_max(axis_r[k]) for k in nominal}
        axis_unobservable={k:int(np.count_nonzero(~np.isfinite(axis_r[k]))) for k in nominal}
        rngs=[np.random.default_rng(int(s)) for s in seeds]
        random=np.stack([_random_ball(rngs[i%len(rngs)],radius_mm,i%2==0) for i in range(stages[-1])])
        random_r=_batch_remainders(points,handedness,nominal,J,random)
        records=[]
        for stage in stages:
            vals={k:max(axis_max[k],_finite_max(random_r[k][:stage])) for k in nominal}
            invalid={k:axis_unobservable[k]+int(np.count_nonzero(~np.isfinite(random_r[k][:stage]))) for k in nominal}
            records.append({"random_samples_total":stage,"observed_max_residual_deg":{f"{k[0]}:{k[1]}":float(v) for k,v in vals.items()},"unobservable_samples_by_dof":{f"{k[0]}:{k[1]}":int(v) for k,v in invalid.items()}})
        observed={k:float(records[-1]["observed_max_residual_deg"][f"{k[0]}:{k[1]}"]) for k in nominal}
        hrng=[np.random.default_rng(int(s)) for s in heldout_seeds]
        if heldout_samples:
            held_d=np.stack([_random_ball(hrng[i%len(hrng)],radius_mm,i%2==0) for i in range(int(heldout_samples))])
            held_r=_batch_remainders(points,handedness,nominal,J,held_d)
            held={k:_finite_max(held_r[k]) for k in nominal}
            held_unobservable={k:int(np.count_nonzero(~np.isfinite(held_r[k]))) for k in nominal}
        else:
            held=zeros.copy()
            held_unobservable={k:0 for k in nominal}
    else:
        observed=zeros.copy()
        for d in _axis_probes(radius_mm):
            _remainder_update(observed,points,handedness,nominal,J,d)
        rngs=[np.random.default_rng(int(s)) for s in seeds]
        records=[]
        done=0
        for stage in stages:
            while done<stage:
                _remainder_update(observed,points,handedness,nominal,J,_random_ball(rngs[done%len(rngs)],radius_mm,done%2==0))
                done+=1
            records.append({"random_samples_total":stage,"observed_max_residual_deg":{f"{k[0]}:{k[1]}":float(v) for k,v in observed.items()}})
        held=zeros.copy()
        held_unobservable={k:0 for k in nominal}
        hrng=[np.random.default_rng(int(s)) for s in heldout_seeds]
        for i in range(max(0,int(heldout_samples))):
            _remainder_update(held,points,handedness,nominal,J,_random_ball(hrng[i%len(hrng)],radius_mm,i%2==0))

    previous=records[-2]["observed_max_residual_deg"] if len(records)>1 else None
    stable={}
    empirical={k:max(float(observed[k]),float(held[k])) for k in nominal}
    for k in nominal:
        kt=f"{k[0]}:{k[1]}"
        final=float(observed[k])
        prev=final if previous is None else float(previous[kt])
        tol=max(stability_abs_deg,stability_rel*max(final,EPS))
        calibration_unobservable=0 if not records else int(records[-1].get("unobservable_samples_by_dof",{}).get(kt,0))
        stable[kt]=calibration_unobservable==0 and int(held_unobservable.get(k,0))==0 and abs(final-prev)<=tol+1e-12 and float(held[k])<=final+tol+1e-12
    if fixed_remainder_deg is not None:
        if any(v>fixed_remainder_deg+1e-12 for v in empirical.values()):
            raise ValueError("fixed remainder is contradicted by empirical residuals")
        bounds={k:float(fixed_remainder_deg) for k in nominal}
    else:
        bounds={k:float(v)*safety_factor+floor_deg for k,v in empirical.items()}
    text=lambda m:{f"{k[0]}:{k[1]}":float(v) for k,v in m.items()}
    audit={"radius_mm":float(radius_mm),"stage_sample_counts_total":list(stages),"heldout_samples_total":int(heldout_samples),"stages":records,"final_observed_deg":text(empirical),"encoded_remainder_bounds_deg":text(bounds),"heldout_unobservable_samples_by_dof":{f"{k[0]}:{k[1]}":int(v) for k,v in held_unobservable.items()},"stable_by_dof":stable,"all_stable":all(stable.values()),"sampling_is_formal_bound":False}
    return bounds,empirical,audit

def adaptive_local_remainder_analysis(points: np.ndarray, handedness: str, nominal: Mapping[AngleKey,float], gradients: Mapping[AngleKey,np.ndarray], full_radius_mm: float, candidate_radii_mm: Sequence[float], stages: Sequence[int], seeds: Sequence[int], heldout_samples: int, heldout_seeds: Sequence[int], safety_factor: float, floor_deg: float, stability_rel: float, stability_abs_deg: float, fixed_remainder_deg: Optional[float]=None):
    radii=sorted({float(r) for r in candidate_radii_mm if 0<float(r)<=full_radius_mm+1e-12},reverse=True)
    if full_radius_mm>0 and all(abs(r-full_radius_mm)>1e-12 for r in radii):
        radii.insert(0,float(full_radius_mm))
    selected_r={k:None for k in nominal}
    selected_b={k:None for k in nominal}
    per={}
    for r in radii:
        bounds,_,audit=quantify_linearization_remainder_staged(points,handedness,nominal,gradients,r,stages,seeds,heldout_samples,heldout_seeds,safety_factor,floor_deg,stability_rel,stability_abs_deg,fixed_remainder_deg)
        per[f"{r:g}"]=audit
        for k in nominal:
            if selected_r[k] is None and audit["stable_by_dof"].get(f"{k[0]}:{k[1]}",False):
                selected_r[k],selected_b[k]=r,float(bounds[k])
        if all(v is not None for v in selected_r.values()):
            break
    rt={f"{k[0]}:{k[1]}":v for k,v in selected_r.items()}
    bt={f"{k[0]}:{k[1]}":v for k,v in selected_b.items()}
    unresolved=[k for k,v in rt.items() if v is None]
    common=None if unresolved or not selected_r else min(float(v) for v in selected_r.values() if v is not None)
    audit={"full_uncertainty_radius_mm":float(full_radius_mm),"candidate_local_radii_mm":radii,"per_radius":per,"selected_local_radius_mm_by_dof":rt,"selected_remainder_bound_deg_by_dof":bt,"unresolved_unstable_dofs":unresolved,"all_dofs_have_stable_local_radius":not unresolved,"common_stable_local_radius_mm":common,"sampling_is_formal_bound":False}
    return selected_r,selected_b,audit

# -----------------------------------------------------------------------------
# 3. Geometry constraints and shared Z3 model
# -----------------------------------------------------------------------------

def geometry_matrix(points: np.ndarray) -> np.ndarray:
    A=np.zeros((len(GEOMETRY_SEGMENTS),63))
    for i,(_,a,b) in enumerate(GEOMETRY_SEGMENTS):
        u=_unit(points[b]-points[a])
        A[i,3*a:3*a+3]=-u
        A[i,3*b:3*b+3]=u
    return A

def segment_length_changes(points: np.ndarray, delta: np.ndarray) -> Dict[str,float]:
    q=points+delta
    return {name:_norm(q[b]-q[a])-_norm(points[b]-points[a]) for name,a,b in GEOMETRY_SEGMENTS}

def segment_length_remainder_bound(length_mm: float, radius_mm: float) -> float:
    r=2*radius_mm
    return 0. if r<=0 else (r*r/(2*(length_mm-r)) if r<length_mm-EPS else 2*r)
segment_linearization_remainder_bound = segment_length_remainder_bound

def maximum_inner_geometry_radius(points: np.ndarray, tolerance_mm: float, requested_radius_mm: float) -> float:
    if requested_radius_mm<=0 or tolerance_mm<=0:
        return 0.
    lengths=[_norm(points[b]-points[a]) for _,a,b in GEOMETRY_SEGMENTS]
    safe=lambda r:all(segment_length_remainder_bound(L,r)<=tolerance_mm+1e-12 for L in lengths)
    if safe(requested_radius_mm):
        return float(requested_radius_mm)
    lo,hi=0.,float(requested_radius_mm)
    for _ in range(60):
        mid=(lo+hi)/2
        lo,hi=(mid,hi) if safe(mid) else (lo,mid)
    return max(0.,lo*(1-1e-10))

def project_delta_to_geometry(delta: np.ndarray, matrix: np.ndarray, tolerance_mm: float, radius_mm: float, iterations: int=16) -> np.ndarray:
    x=np.asarray(delta,dtype=float).reshape(-1).copy()
    for _ in range(max(1,iterations)):
        for row in matrix:
            n=float(np.dot(row,row))
            v=float(np.dot(row,x))
            if n<=EPS:
                continue
            if v>tolerance_mm:
                x-=((v-tolerance_mm)/n)*row
            elif v<-tolerance_mm:
                x-=((v+tolerance_mm)/n)*row
        p=x.reshape(21,3)
        norms=np.linalg.norm(p,axis=1)
        for i,n in enumerate(norms):
            if n>radius_mm and n>EPS:
                p[i]*=radius_mm/n
        x=p.reshape(-1)
    return x.reshape(21,3)

def _decimal(x: float) -> str:
    x=0. if abs(float(x))<1e-15 else float(x)
    s=format(Decimal(str(x)),"f")
    return s.rstrip("0").rstrip(".") if "." in s else s

def _smt_sum(xs: Sequence[str]) -> str:
    return "0" if not xs else (xs[0] if len(xs)==1 else f"(+ {' '.join(xs)})")

def _smt_and(xs: Sequence[str]) -> str:
    return "true" if not xs else (xs[0] if len(xs)==1 else f"(and {' '.join(xs)})")

OUTER_DIRS=((1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,-1,0),(1,0,1),(1,0,-1),(0,1,1),(0,1,-1),(1,1,1),(1,1,-1),(1,-1,1),(1,-1,-1))
INNER_SIGNS=tuple((a,b,c) for a in (-1,1) for b in (-1,1) for c in (-1,1))

def build_shared_solver_smt2(points: np.ndarray, nominal: Mapping[AngleKey,float], gradients: Mapping[AngleKey,np.ndarray], radius_mm: float, segment_length_tolerance_mm: float, timeout_ms: int, approximation: str):
    if approximation not in {"outer","inner"}:
        raise ValueError("approximation must be outer or inner")
    lines=[f"(set-option :timeout {int(timeout_ms)})","(set-logic QF_LRA)"]
    names=[]
    for i in range(21):
        for a in range(3):
            names.append(f"d_p{i}_{a}")
            lines.append(f"(declare-fun d_p{i}_{a} () Real)")
    cons=[]
    for i in range(21):
        x,y,z=(f"d_p{i}_{a}" for a in range(3))
        if approximation=="outer":
            for a,b,c in OUTER_DIRS:
                terms=[]
                for coef,var in ((a,x),(b,y),(c,z)):
                    if coef:
                        terms.append(var if coef>0 else f"(- {var})")
                e=_smt_sum(terms)
                lim=radius_mm*math.sqrt(a*a+b*b+c*c)+1e-9
                cons += [f"(>= {e} {_decimal(-lim)})",f"(<= {e} {_decimal(lim)})"]
        else:
            for a,b,c in INNER_SIGNS:
                terms=[x if a>0 else f"(- {x})",y if b>0 else f"(- {y})",z if c>0 else f"(- {z})"]
                cons.append(f"(<= {_smt_sum(terms)} {_decimal(radius_mm)})")
    lines.append(f"(assert {_smt_and(cons)})")
    for label,a,b in GEOMETRY_SEGMENTS:
        u=_unit(points[b]-points[a])
        terms=[]
        for axis,c in enumerate(u):
            if abs(float(c))>1e-14:
                terms.append(f"(* {_decimal(float(c))} (- d_p{b}_{axis} d_p{a}_{axis}))")
        e=_smt_sum(terms)
        rem=segment_length_remainder_bound(_norm(points[b]-points[a]),radius_mm)
        # For a Euclidean segment length, the first-order norm remainder is
        # one-sided: 0 <= R <= rem.  Thus exact |g+R|<=tau implies the outer
        # necessary interval -tau-rem <= g <= tau, while the inner sufficient
        # interval is -tau <= g <= tau-rem.
        if approximation=="outer":
            lower=-segment_length_tolerance_mm-rem
            upper=segment_length_tolerance_mm
        else:
            upper=segment_length_tolerance_mm-rem
            if upper < -1e-9:
                raise ValueError(f"Inner radius too large for segment {label}")
            lower=-segment_length_tolerance_mm
            upper=max(0.,upper)
        lines += [f"(assert (>= {e} {_decimal(lower)}))",f"(assert (<= {e} {_decimal(upper)}))"]
    theta={}
    for k,v0 in nominal.items():
        t=f"theta_{k[0]}_{k[1]}"
        theta[k]=t
        lines.append(f"(declare-fun {t} () Real)")
        terms=[_decimal(v0)]
        for i in range(21):
            for a in range(3):
                c=float(gradients[k][i,a])
                if abs(c)>1e-14:
                    terms.append(f"(* {_decimal(c)} d_p{i}_{a})")
        lines.append(f"(assert (= {t} {_smt_sum(terms)}))")
    return "\n".join(lines),theta,names

def _z3_float(v: object) -> float:
    # Divide as arbitrary-precision decimals before converting to float.  Z3
    # can return exact rationals whose numerator and denominator individually
    # exceed IEEE-754 range even though their quotient is a small finite value.
    if hasattr(v,"numerator_as_long"):
        return float(Decimal(v.numerator_as_long())/Decimal(v.denominator_as_long()))
    s=str(v).rstrip("?")
    if s.startswith("(- ") and s.endswith(")"):
        return -_z3_float(s[3:-1])
    if s.startswith("(/ ") and s.endswith(")"):
        a,b=s[3:-1].split()
        return float(Decimal(a)/Decimal(b))
    return float(s)

class SharedZ3Solver:
    """Small reusable solver. Uses z3py when available, otherwise libz3."""
    def __init__(self, base_smt2: str, model_name: str, query_log_dir: Optional[object]=None):
        if not HAVE_Z3:
            raise RuntimeError("Z3 is unavailable")
        self.model_name=model_name
        self.last_reason_unknown=""
        self.solver=None
        self.ctx=None
        if Z3_BACKEND=="z3py":
            self.solver=Solver()
            self.solver.from_string(base_smt2)
            return
        z=_Z3_C
        V=ctypes.c_void_p
        z.Z3_mk_config.restype=V
        z.Z3_mk_context_rc.argtypes=[V]
        z.Z3_mk_context_rc.restype=V
        z.Z3_del_config.argtypes=[V]
        z.Z3_mk_solver.argtypes=[V]
        z.Z3_mk_solver.restype=V
        z.Z3_solver_inc_ref.argtypes=[V,V]
        z.Z3_solver_dec_ref.argtypes=[V,V]
        z.Z3_solver_from_string.argtypes=[V,V,ctypes.c_char_p]
        z.Z3_solver_push.argtypes=[V,V]
        z.Z3_solver_pop.argtypes=[V,V,ctypes.c_uint]
        z.Z3_solver_check.argtypes=[V,V]
        z.Z3_solver_check.restype=ctypes.c_int
        z.Z3_solver_get_reason_unknown.argtypes=[V,V]
        z.Z3_solver_get_reason_unknown.restype=ctypes.c_char_p
        z.Z3_solver_get_model.argtypes=[V,V]
        z.Z3_solver_get_model.restype=V
        z.Z3_model_inc_ref.argtypes=[V,V]
        z.Z3_model_dec_ref.argtypes=[V,V]
        z.Z3_mk_string_symbol.argtypes=[V,ctypes.c_char_p]
        z.Z3_mk_string_symbol.restype=V
        z.Z3_mk_real_sort.argtypes=[V]
        z.Z3_mk_real_sort.restype=V
        z.Z3_mk_const.argtypes=[V,V,V]
        z.Z3_mk_const.restype=V
        z.Z3_model_eval.argtypes=[V,V,V,ctypes.c_bool,ctypes.POINTER(V)]
        z.Z3_model_eval.restype=ctypes.c_bool
        z.Z3_get_numeral_string.argtypes=[V,V]
        z.Z3_get_numeral_string.restype=ctypes.c_char_p
        z.Z3_del_context.argtypes=[V]
        cfg=z.Z3_mk_config()
        self.ctx=z.Z3_mk_context_rc(cfg)
        z.Z3_del_config(cfg)
        self.solver=z.Z3_mk_solver(self.ctx)
        z.Z3_solver_inc_ref(self.ctx,self.solver)
        z.Z3_solver_from_string(self.ctx,self.solver,base_smt2.encode("ascii"))
    def check(self, assertion: str, value_names: Sequence[str], query_id: str="QUERY"):
        self.last_reason_unknown=""
        if Z3_BACKEND=="z3py":
            self.solver.push()
            try:
                self.solver.from_string(f"(assert {assertion})")
                result=self.solver.check()
                if result==unsat:
                    return "UNSAT",{}
                if result!=sat:
                    self.last_reason_unknown=str(self.solver.reason_unknown())
                    return "UNKNOWN",{}
                m=self.solver.model()
                return "SAT",{n:_z3_float(m.eval(Real(n),model_completion=True)) for n in value_names}
            finally:
                self.solver.pop()
        z=_Z3_C
        z.Z3_solver_push(self.ctx,self.solver)
        try:
            z.Z3_solver_from_string(self.ctx,self.solver,f"(assert {assertion})".encode("ascii"))
            result=int(z.Z3_solver_check(self.ctx,self.solver))
            if result==-1:
                return "UNSAT",{}
            if result!=1:
                raw=z.Z3_solver_get_reason_unknown(self.ctx,self.solver)
                self.last_reason_unknown=raw.decode() if raw else "unknown"
                return "UNKNOWN",{}
            model=z.Z3_solver_get_model(self.ctx,self.solver)
            z.Z3_model_inc_ref(self.ctx,model)
            try:
                sort=z.Z3_mk_real_sort(self.ctx)
                values={}
                for name in value_names:
                    sym=z.Z3_mk_string_symbol(self.ctx,name.encode())
                    ast=z.Z3_mk_const(self.ctx,sym,sort)
                    out=ctypes.c_void_p()
                    ok=z.Z3_model_eval(self.ctx,model,ast,True,ctypes.byref(out))
                    text="0" if not ok else z.Z3_get_numeral_string(self.ctx,out).decode()
                    values[name]=_parse_z3_text(text)
                return "SAT",values
            finally:
                z.Z3_model_dec_ref(self.ctx,model)
        finally:
            z.Z3_solver_pop(self.ctx,self.solver,1)
    def close(self) -> None:
        if Z3_BACKEND=="z3py":
            self.solver=None
            return
        if self.ctx is not None and self.solver is not None:
            _Z3_C.Z3_solver_dec_ref(self.ctx,self.solver)
            self.solver=None
            _Z3_C.Z3_del_context(self.ctx)
            self.ctx=None

def _parse_z3_text(s: str) -> float:
    s=s.strip()
    if s.startswith("(- ") and s.endswith(")"):
        return -_parse_z3_text(s[3:-1])
    if s.startswith("(/ ") and s.endswith(")"):
        a,b=s[3:-1].split()
        return float(a)/float(b)
    if "/" in s:
        a,b=s.split("/",1)
        return float(a)/float(b)
    return float(s)

# -----------------------------------------------------------------------------
# 4. Per-DOF Z3 verification + exact nonlinear validation
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class VerificationRow:
    joint: str
    movement: str
    nominal_angle: float
    nominal_result: str
    selected_local_radius_mm: Optional[float]
    empirical_remainder: Optional[float]
    outer_solver_result: str
    inner_solver_result: str
    evidence_source: str
    uncertainty_result: str
    exact_witness_angle: Optional[float]
    exact_witness_radius_mm: Optional[float]
    soundness_alarm: bool
    nominal_observability_ratio: Optional[float]
    exact_witness_observability_ratio: Optional[float]

def _inside(x: float, lo: float, hi: float) -> bool:
    return lo<=x<=hi

def _surrogate_predicate(question: str, t: str, lo: float, hi: float, rem: float) -> str:
    return f"(or (< {t} {_decimal(lo+rem)}) (> {t} {_decimal(hi-rem)}))" if question=="VIOLATION_EXISTS" else f"(and (>= {t} {_decimal(lo-rem)}) (<= {t} {_decimal(hi+rem)}))"

def _witness_predicate(question: str, t: str, lo: float, hi: float, margin: float) -> str:
    m=max(0.,margin)
    if question=="VIOLATION_EXISTS":
        return f"(or (< {t} {_decimal(lo-m)}) (> {t} {_decimal(hi+m)}))"
    a,b=lo+m,hi-m
    if a>b:
        a,b=lo,hi
    return f"(and (>= {t} {_decimal(a)}) (<= {t} {_decimal(b)}))"

def _values_to_delta(values: Mapping[str,float], names: Optional[Sequence[str]]=None) -> np.ndarray:
    d=np.zeros((21,3))
    for i in range(21):
        for a in range(3):
            d[i,a]=float(values[f"d_p{i}_{a}"])
    return d

def _exact_angle_if_valid(points: np.ndarray, handedness: str, key: AngleKey, delta: np.ndarray, radius: float, seg_tol: float) -> Optional[float]:
    if np.any(np.linalg.norm(delta,axis=1)>radius+1e-7):
        return None
    if any(abs(v)>seg_tol+1e-6 for v in segment_length_changes(points,delta).values()):
        return None
    try:
        v=calculate_raw_angles(points+delta,handedness).get(key)
    except ValueError:
        return None
    return None if v is None else _wrap_deg(float(v))

def _confirmed(question: str, angle: Optional[float], lo: float, hi: float) -> bool:
    if angle is None:
        return False
    inside=_inside(angle,lo,hi)
    return (not inside) if question=="VIOLATION_EXISTS" else inside

def run_z3_dof_query(solver: SharedZ3Solver, points: np.ndarray, handedness: str, key: AngleKey, theta: str, delta_names: Sequence[str], question: str, lo: float, hi: float, predicate: str, exact_radius: float, seg_tol: float):
    status,values=solver.check(predicate,list(delta_names)+[theta])
    if status!="SAT":
        return status,None,False,None
    delta=_values_to_delta(values)
    angle=_exact_angle_if_valid(points,handedness,key,delta,exact_radius,seg_tol)
    ok=_confirmed(question,angle,lo,hi)
    return status,angle,ok,(delta if ok else None)

def exact_ball_extreme_delta(gradient: np.ndarray, radius: float, sign: float) -> np.ndarray:
    out=np.zeros((21,3))
    for i,v in enumerate(gradient):
        n=float(np.linalg.norm(v))
        if n>1e-14:
            out[i]=sign*radius*v/n
    return out

def exact_ball_affine_swing_bound(gradient: np.ndarray, radius: float) -> float:
    """Exact ball-only worst-case swing of the affine angle model.

    This uses independent Euclidean landmark balls and intentionally ignores the
    skeletal constraints; it is therefore a baseline bound for the affine model,
    not a certificate for the original nonlinear kinematics.
    """
    g=np.asarray(gradient,dtype=float)
    return float(radius)*float(np.sum(np.linalg.norm(g,axis=1)))

def _nonlinear_candidates(gradient: np.ndarray, A: np.ndarray, radius: float, seg_tol: float, direction: float, random_samples: int, seed: int) -> Iterable[np.ndarray]:
    base=exact_ball_extreme_delta(gradient,radius,direction)
    for scale in (1.,.9,.75,.6,.4,.2):
        yield project_delta_to_geometry(base*scale,A,seg_tol,radius)
    rng=np.random.default_rng(seed)
    for _ in range(max(0,random_samples)):
        c=np.zeros((21,3))
        for i,g0 in enumerate(gradient):
            g=direction*np.asarray(g0)
            v=g+.35*(float(np.linalg.norm(g))+1e-9)*rng.normal(size=3)
            n=float(np.linalg.norm(v))
            if n>1e-14:
                c[i]=radius*(.55+.45*float(rng.random()))*v/n
        yield project_delta_to_geometry(c,A,seg_tol,radius)

def find_exact_nonlinear_witness(points: np.ndarray, handedness: str, key: AngleKey, gradient: np.ndarray, A: np.ndarray, radius: float, seg_tol: float, question: str, lo: float, hi: float, random_samples: int, seed0: int) -> Optional[Tuple[float,np.ndarray]]:
    nominal=calculate_raw_angles(points,handedness).get(key)
    directions=(-1.,1.) if question=="VIOLATION_EXISTS" else ((1.,-1.) if float(nominal)<lo else (-1.,1.))
    for j,direction in enumerate(directions):
        seed=seed0+97*j+sum(map(ord,key[0]+key[1]))
        for delta in _nonlinear_candidates(gradient,A,radius,seg_tol,direction,random_samples,seed):
            angle=_exact_angle_if_valid(points,handedness,key,delta,radius,seg_tol)
            if _confirmed(question,angle,lo,hi):
                return float(angle),np.asarray(delta,dtype=float).copy()
    return None

def _make_solver(points,nominal,J,radius,seg_tol,timeout,kind):
    base,theta,names=build_shared_solver_smt2(points,nominal,J,radius,seg_tol,timeout,kind)
    return SharedZ3Solver(base,f"{kind}_{radius:g}"),theta,names

def verify_all_dofs(points: np.ndarray, handedness: str, angle_rows: Sequence[AngleRow], nominal: Mapping[AngleKey,float], J: Mapping[AngleKey,np.ndarray], selected_r: Mapping[AngleKey,Optional[float]], selected_rem: Mapping[AngleKey,Optional[float]], full_radius: float, seg_tol: float, timeout: int, refine_samples: int, seed: int, inner_margin_scale: float) -> List[VerificationRow]:
    results=[]
    A=geometry_matrix(points)
    safe_r=maximum_inner_geometry_radius(points,seg_tol,full_radius)
    outer_cache={}
    inner_cache={}
    def get(kind,r):
        cache=outer_cache if kind=="outer" else inner_cache
        k=round(float(r),10)
        if k not in cache:
            cache[k]=_make_solver(points,nominal,J,r,seg_tol,timeout,kind)
        return cache[k]
    try:
        for row in angle_rows:
            if not row.z3_eligible or row.angle_deg is None:
                continue
            key=(row.joint,row.movement)
            value=float(row.angle_deg)
            lo,hi=rom_interval(*key)
            nominal_ok=_inside(value,lo,hi)
            question="VIOLATION_EXISTS" if nominal_ok else "VALID_REALIZATION_EXISTS"
            r=selected_r.get(key)
            rem=selected_rem.get(key)
            outer="NOT_RUN"
            inner="NOT_RUN"
            evidence="ADAPTIVE_LOCAL_REMAINDER" if r is None else "NONE"
            result="INCONCLUSIVE_EMPIRICAL_REMAINDER_UNSTABLE"
            exact=None
            exact_delta=None
            soundness_alarm=False

            collapsed=bool(nominal_ok and r is not None and rem is not None and 2.0*float(rem)>=float(hi-lo)-1e-12)
            if collapsed:
                result,evidence="INCONCLUSIVE_REMAINDER_EXCEEDS_ROM_MARGIN","ADAPTIVE_LOCAL_REMAINDER"
            elif r is not None and rem is not None:
                s,t,n=get("outer",r)
                pred=_surrogate_predicate(question,t[key],lo,hi,float(rem))
                outer,_,_,_=run_z3_dof_query(s,points,handedness,key,t[key],n,question,lo,hi,pred,full_radius,seg_tol)
                if outer=="UNSAT":
                    result,evidence="SURROGATE_ROBUST_UNDER_EMPIRICAL_REMAINDER","Z3_OUTER_LOCAL_SCREEN"
                elif outer=="UNKNOWN":
                    result,evidence="SOLVER_UNKNOWN","Z3_OUTER_LOCAL_SCREEN"
                else:
                    result,evidence="INCONCLUSIVE_Z3_OUTER_SAT","Z3_OUTER_LOCAL_SCREEN"

            # Falsification alarm: an exact nonlinear reversal within the same
            # local radius contradicts an outer-UNSAT empirical-remainder claim.
            if outer=="UNSAT" and r is not None:
                local_w=find_exact_nonlinear_witness(points,handedness,key,J[key],A,float(r),seg_tol,question,lo,hi,refine_samples,seed+100003)
                if local_w is not None:
                    exact,exact_delta=local_w
                    soundness_alarm=True
                    result,evidence="EMPIRICAL_REMAINDER_CONTRADICTED","LOCAL_NONLINEAR_FALSIFICATION"

            inner_r=min(float(r) if r is not None else safe_r,safe_r)
            if exact is None and inner_r>1e-9 and outer!="UNSAT":
                s,t,n=get("inner",inner_r)
                margin=float(rem or 0)*inner_margin_scale
                pred=_witness_predicate(question,t[key],lo,hi,margin)
                inner,angle,ok,delta=run_z3_dof_query(s,points,handedness,key,t[key],n,question,lo,hi,pred,full_radius,seg_tol)
                if ok:
                    exact,exact_delta=angle,delta
                    evidence="Z3_INNER_WITNESS_SEARCH"
                elif inner!="SAT" and margin>0:
                    raw,angle,ok,delta=run_z3_dof_query(s,points,handedness,key,t[key],n,question,lo,hi,_witness_predicate(question,t[key],lo,hi,0),full_radius,seg_tol)
                    inner=f"{inner}/RAW:{raw}"
                    if ok:
                        exact,exact_delta=angle,delta
                        evidence="Z3_INNER_WITNESS_SEARCH"

            if exact is None and (r is None or float(r)<full_radius-1e-12 or outer!="UNSAT"):
                w=find_exact_nonlinear_witness(points,handedness,key,J[key],A,full_radius,seg_tol,question,lo,hi,refine_samples,seed)
                if w is not None:
                    exact,exact_delta=w
                    evidence="NONLINEAR_REFINEMENT_SEARCH"

            if exact is not None and not soundness_alarm:
                result="EXACT_NONLINEAR_WITNESS_CONFIRMED"
            elif r is None:
                result,evidence="INCONCLUSIVE_EMPIRICAL_REMAINDER_UNSTABLE","ADAPTIVE_LOCAL_REMAINDER"
            elif outer=="UNKNOWN" and result not in {"SURROGATE_ROBUST_UNDER_EMPIRICAL_REMAINDER","EMPIRICAL_REMAINDER_CONTRADICTED"}:
                result="SOLVER_UNKNOWN"
            elif outer=="SAT" and result not in {"SURROGATE_ROBUST_UNDER_EMPIRICAL_REMAINDER","EMPIRICAL_REMAINDER_CONTRADICTED"}:
                result="INCONCLUSIVE_Z3_CANDIDATE_INVALID"

            witness_radius=None if exact_delta is None else float(np.max(np.linalg.norm(exact_delta,axis=1)))
            nominal_observability=angle_observability_ratio(points,handedness,key)
            witness_observability=None if exact_delta is None else angle_observability_ratio(points+exact_delta,handedness,key)
            results.append(VerificationRow(row.joint,row.movement,value,"WITHIN_ROM_MAXIMA" if nominal_ok else "EXCEEDS_ROM_MAXIMA",r,rem,outer,inner,evidence,result,exact,witness_radius,soundness_alarm,nominal_observability,witness_observability))
    finally:
        for cache in (outer_cache,inner_cache):
            for s,_,_ in cache.values():
                s.close()
    return results

# -----------------------------------------------------------------------------
# 5. Whole-hand shared-perturbation analysis
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class GlobalResult:
    full_uncertainty_radius_mm: float
    common_surrogate_radius_mm: Optional[float]
    inner_witness_search_radius_mm: float
    outer_cardinality_results: Tuple[Mapping[str,object],...]
    inner_cardinality_results: Tuple[Mapping[str,object],...]
    nominal_violation_keys: Tuple[str,...]
    local_surrogate_largest_sat: Optional[int]
    local_surrogate_upper_bound: Optional[int]
    local_surrogate_exact_maximum: Optional[int]
    z3_seeded_exact_lower_bound: int
    z3_seeded_violation_keys: Tuple[str,...]
    z3_seeded_induced_violation_keys: Tuple[str,...]
    full_radius_exact_lower_bound: int
    full_radius_violation_keys: Tuple[str,...]
    full_radius_induced_violation_keys: Tuple[str,...]
    unknown_query_ids: Tuple[str,...]

def _card_expr(theta: Mapping[AngleKey,str], remainders: Mapping[AngleKey,float], witness: bool) -> str:
    terms=[]
    for k,t in theta.items():
        lo,hi=rom_interval(*k)
        rem=float(remainders.get(k,0))
        pred=_witness_predicate("VIOLATION_EXISTS",t,lo,hi,rem) if witness else _surrogate_predicate("VIOLATION_EXISTS",t,lo,hi,rem)
        terms.append(f"(ite {pred} 1.0 0.0)")
    return _smt_sum(terms)

def _exact_violation_keys(points: np.ndarray, handedness: str, delta: np.ndarray, keys: Sequence[AngleKey]) -> Tuple[str,...]:
    try:
        raw=calculate_raw_angles(points+delta,handedness)
    except ValueError:
        return tuple()
    out=[]
    for k in keys:
        if raw.get(k) is None:
            continue
        lo,hi=rom_interval(*k)
        if not _inside(_wrap_deg(float(raw[k])),lo,hi):
            out.append(f"{k[0]}:{k[1]}")
    return tuple(out)

def _valid_global(points: np.ndarray, delta: np.ndarray, radius: float, seg_tol: float) -> bool:
    return bool(np.all(np.linalg.norm(delta,axis=1)<=radius+1e-7) and all(abs(v)<=seg_tol+1e-6 for v in segment_length_changes(points,delta).values()))

def _cardinality_status_by_k(records: Sequence[Mapping[str,object]]) -> Dict[int,str]:
    """Collapse repeated attempts at the same threshold to one decisive status.

    A later retry may resolve an earlier UNKNOWN.  SAT and UNSAT for the same k
    would indicate an implementation/solver inconsistency and are rejected.
    """
    seen: Dict[int,set] = {}
    for r in records:
        k=int(r["k"])
        status=str(r["solver_result"])
        seen.setdefault(k,set()).add(status)
    out: Dict[int,str] = {}
    for k,statuses in seen.items():
        decisive={s for s in statuses if s in {"SAT","UNSAT"}}
        if len(decisive)>1:
            raise RuntimeError(f"Contradictory cardinality results at k={k}: {sorted(decisive)}")
        out[k]=next(iter(decisive)) if decisive else "UNKNOWN"
    return out


def _cardinality_bounds(records: Sequence[Mapping[str,object]], n: int) -> Tuple[int,int,Optional[int],Tuple[int,...]]:
    status_by_k=_cardinality_status_by_k(records)
    largest=max((k for k,s in status_by_k.items() if s=="SAT"),default=0)
    smallest=min((k for k,s in status_by_k.items() if s=="UNSAT"),default=n+1)
    if smallest<=largest:
        raise RuntimeError(f"Non-monotone cardinality results: SAT at {largest}, UNSAT at {smallest}")
    upper=min(n,smallest-1)
    unresolved=tuple(k for k in range(largest+1,smallest) if status_by_k.get(k)!="SAT" and status_by_k.get(k)!="UNSAT")
    exact=largest if smallest==largest+1 else None
    return largest,upper,exact,unresolved


def _cardinality_search(solver: SharedZ3Solver, expr: str, value_names: Sequence[str], n: int, label: str, max_queries: int, keep_models: bool, timeout_ms: Optional[int]=None):
    records=[]
    models={}
    largest=0
    smallest_unsat=None
    queried=set()
    pending=[(n+1)//2]
    while pending and len(queried)<max(1,max_queries):
        k=pending.pop(0)
        if not 1<=k<=n or k in queried:
            continue
        # Monotonicity: once CARD>=u is UNSAT, all k>=u are UNSAT; once
        # CARD>=l is SAT, all k<=l are SAT.  Do not spend solver time there.
        if k<=largest or (smallest_unsat is not None and k>=smallest_unsat):
            continue
        queried.add(k)
        qid=f"{label}__CARD_GE_{k}"
        status,values=solver.check(f"(>= {expr} {k}.0)",value_names,qid)
        reason=solver.last_reason_unknown if status=="UNKNOWN" else ""
        records.append({"query_id":qid,"k":k,"solver_result":status,"reason_unknown":reason,"attempt":"initial","timeout_ms":timeout_ms})
        if status=="SAT":
            largest=max(largest,k)
            models[k]=_values_to_delta(values) if keep_models else None
        elif status=="UNSAT":
            smallest_unsat=k if smallest_unsat is None else min(smallest_unsat,k)
        low=largest+1
        high=(smallest_unsat-1) if smallest_unsat is not None else n
        if low<=high:
            for c in ((low+high)//2,high,low):
                if c not in queried and c not in pending:
                    pending.append(c)
        if status=="UNKNOWN":
            # Probe immediately around the unresolved threshold.  Larger values
            # are useful only until an UNSAT upper boundary is established.
            for c in (k-1,k+1,low,high):
                if 1<=c<=n and c not in queried and c not in pending:
                    pending.append(c)
        if smallest_unsat is not None and largest>=smallest_unsat-1:
            break
    _,upper,_,unresolved=_cardinality_bounds(records,n)
    unknown=[f"{label}__CARD_GE_{k}" for k in unresolved]
    return records,(None if largest==0 else largest),upper,models,unknown


def _retry_cardinality_boundary(points: np.ndarray, nominal: Mapping[AngleKey,float], J: Mapping[AngleKey,np.ndarray], radius: float, seg_tol: float, remainders: Mapping[AngleKey,float], witness: bool, kind: str, label: str, records: List[Mapping[str,object]], models: Dict[int,Optional[np.ndarray]], n_dofs: int, keep_models: bool, retry_timeout_ms: int):
    """Retry only the unresolved decision boundary with a longer timeout.

    For a monotone CARD>=k property, if the current decisive results are SAT at
    l and UNSAT at u, only k in (l,u) can change the final maximum.  We retry
    l+1 first; when u=l+2 this is the unique unresolved boundary.
    """
    largest,upper,exact,unresolved=_cardinality_bounds(records,n_dofs)
    if exact is not None or not unresolved:
        return records,models,largest,upper,exact,tuple()
    boundary=largest+1
    if boundary not in unresolved:
        boundary=unresolved[0]
    s,t,names=_make_solver(points,nominal,J,radius,seg_tol,retry_timeout_ms,kind)
    try:
        expr=_card_expr(t,remainders,witness)
        qid=f"{label}__CARD_GE_{boundary}__BOUNDARY_RETRY"
        status,values=s.check(f"(>= {expr} {boundary}.0)",list(names)+[t[k] for k in nominal],qid)
        reason=s.last_reason_unknown if status=="UNKNOWN" else ""
        records.append({"query_id":qid,"k":boundary,"solver_result":status,"reason_unknown":reason,"attempt":"boundary-retry","timeout_ms":retry_timeout_ms})
        if status=="SAT" and keep_models:
            models[boundary]=_values_to_delta(values)
    finally:
        s.close()
    largest,upper,exact,unresolved=_cardinality_bounds(records,n_dofs)
    unknown=tuple(f"{label}__CARD_GE_{k}" for k in unresolved)
    return records,models,largest,upper,exact,unknown

def _best_model(points,handedness,keys,models,radius,seg_tol):
    best=np.zeros((21,3))
    best_keys=_exact_violation_keys(points,handedness,best,keys)
    for k in sorted(models,reverse=True):
        d=models[k]
        if d is None or not _valid_global(points,d,radius,seg_tol):
            continue
        vk=_exact_violation_keys(points,handedness,d,keys)
        if len(vk)>len(best_keys):
            best,best_keys=d,vk
    return best,best_keys

def _refine_global(points,handedness,initial,keys,J,radius,seg_tol,samples,seed):
    A=geometry_matrix(points)
    candidates=[initial]
    p=project_delta_to_geometry(initial,A,seg_tol,radius)
    candidates += [p*s for s in (1.,.9,.75,.6,.4,.2)]
    combined=np.zeros((21,3))
    raw=calculate_raw_angles(points,handedness)
    for k in keys:
        lo,hi=rom_interval(*k)
        v=float(raw[k])
        sign=-1. if abs(v-lo)<=abs(hi-v) else 1.
        g=J[k]
        n=float(np.linalg.norm(g))
        if n>1e-14:
            combined+=sign*g/n
    combined=project_delta_to_geometry(exact_ball_extreme_delta(combined,radius,1.),A,seg_tol,radius)
    candidates += [combined*s for s in (1.,.85,.7,.5)]
    rng=np.random.default_rng(seed)
    for _ in range(max(0,samples)):
        c=combined+.35*radius*rng.normal(size=(21,3))
        norms=np.linalg.norm(c,axis=1)
        for i,n in enumerate(norms):
            if n>radius and n>EPS:
                c[i]*=radius/n
        candidates.append(project_delta_to_geometry(c,A,seg_tol,radius))
    best=np.zeros((21,3))
    best_keys=_exact_violation_keys(points,handedness,best,keys)
    for c in candidates:
        if _valid_global(points,c,radius,seg_tol):
            vk=_exact_violation_keys(points,handedness,c,keys)
            if len(vk)>len(best_keys):
                best,best_keys=c.copy(),vk
    return best,best_keys

def run_global_cardinality_analysis(points: np.ndarray, handedness: str, nominal: Mapping[AngleKey,float], J: Mapping[AngleKey,np.ndarray], audit: Mapping[str,object], full_radius: float, seg_tol: float, timeout: int, boundary_timeout: int, max_queries: int, refinement_samples: int, seed: int) -> GlobalResult:
    keys=list(nominal)
    common=audit.get("common_stable_local_radius_mm")
    unknown=[]
    outer_records=[]
    inner_records=[]
    outer_largest=0
    upper=None
    exact_max=None
    zero=np.zeros((21,3))
    nominal_keys=_exact_violation_keys(points,handedness,zero,keys)
    nominal_set=set(nominal_keys)
    safe=maximum_inner_geometry_radius(points,seg_tol,full_radius)
    inner_r=min(safe,float(common) if common is not None else safe)
    z3_delta=zero.copy()
    z3_keys=nominal_keys
    remainders={k:0. for k in keys}
    if common is not None:
        common=float(common)
        ra=audit["per_radius"].get(f"{common:g}")
        if ra is not None and ra.get("all_stable",False):
            remainders={k:float(ra["encoded_remainder_bounds_deg"][f"{k[0]}:{k[1]}"]) for k in keys}
            s,t,n=_make_solver(points,nominal,J,common,seg_tol,timeout,"outer")
            try:
                outer_records,outer_largest0,upper,outer_models,_=_cardinality_search(s,_card_expr(t,remainders,False),list(n)+[t[k] for k in keys],len(keys),"Z3_OUTER_LOCAL",max_queries,False,timeout)
                outer_largest=0 if outer_largest0 is None else int(outer_largest0)
            finally:
                s.close()
            outer_records,outer_models,outer_largest,upper,exact_max,u=_retry_cardinality_boundary(points,nominal,J,common,seg_tol,remainders,False,"outer","Z3_OUTER_LOCAL",outer_records,outer_models,len(keys),False,boundary_timeout)
            unknown+=list(u)
    label="Z3_INNER_WITNESS" if common is not None else "Z3_INNER_WITNESS_NO_STABLE_REMAINDER"
    s,t,n=_make_solver(points,nominal,J,inner_r,seg_tol,timeout,"inner")
    try:
        inner_records,_,_,models,_=_cardinality_search(s,_card_expr(t,remainders,True),list(n)+[t[k] for k in keys],len(keys),label,max_queries,True,timeout)
    finally:
        s.close()
    inner_records,models,_,_,_,u=_retry_cardinality_boundary(points,nominal,J,inner_r,seg_tol,remainders,True,"inner",label,inner_records,models,len(keys),True,boundary_timeout)
    unknown+=list(u)
    z3_delta,z3_keys=_best_model(points,handedness,keys,models,full_radius,seg_tol)
    _,best_keys=_refine_global(points,handedness,z3_delta,keys,J,full_radius,seg_tol,refinement_samples,seed)
    z3_induced=tuple(k for k in z3_keys if k not in nominal_set)
    full_induced=tuple(k for k in best_keys if k not in nominal_set)
    return GlobalResult(float(full_radius),None if common is None else float(common),float(inner_r),tuple(outer_records),tuple(inner_records),nominal_keys,(None if outer_largest==0 else outer_largest),upper,exact_max,len(z3_keys),z3_keys,z3_induced,len(best_keys),best_keys,full_induced,tuple(unknown))

# -----------------------------------------------------------------------------
# 6. Printing
# -----------------------------------------------------------------------------

def render_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    text=[[str(x) for x in r] for r in rows]
    widths=[len(str(h)) for h in headers]
    for r in text:
        for i,x in enumerate(r):
            widths[i]=max(widths[i],len(x))
    border=lambda ch:"+"+"+".join(ch*(w+2) for w in widths)+"+"
    fmt=lambda r:"| "+" | ".join(str(x).ljust(widths[i]) for i,x in enumerate(r))+" |"
    return "\n".join([border("-"),fmt(headers),border("=")]+[fmt(r) for r in text]+[border("-")])

def joint_parts(joint: str) -> Tuple[str,str]:
    a,b=joint.split("_",1)
    return a.capitalize(),b.upper()

def movement_label(m: str) -> str:
    return "Flex/Ext" if m=="fe" else "Abd/Add"

def table_1(rows: Sequence[AngleRow]) -> str:
    body=[]
    for r in rows:
        f,j=joint_parts(r.joint)
        body.append([f,j,movement_label(r.movement),"--" if r.angle_deg is None else f"{r.angle_deg:.2f}",{"LANDMARK_PROXY":"Landmark proxy","ANATOMICAL_DOF_ESTIMATE":"Anatomical estimate","REFERENCE_DIRECTION":"Reference (0 deg by definition)","NOT_OBSERVABLE":"Not observable"}[r.measurement_status]])
    return render_table(["Finger","Joint","Movement","Angle (deg)","Measurement"],body)

def literature_rom_text(joint: str, movement: str) -> str:
    r=ROM_MAXIMA[joint]
    return f"Flex {r['flex']:g}°; Ext {r['ext']:g}°" if movement=="fe" else f"Abd/Add {r['aa']:g}°"

def table_2(rows: Sequence[VerificationRow]) -> str:
    body=[]
    for r in rows:
        f,j=joint_parts(r.joint)
        body.append([f,j,movement_label(r.movement),f"{r.nominal_angle:.2f}",literature_rom_text(r.joint,r.movement),"Within ROM" if r.nominal_result=="WITHIN_ROM_MAXIMA" else "Outside ROM","--" if r.selected_local_radius_mm is None else f"{r.selected_local_radius_mm:.2f}","--" if r.empirical_remainder is None else f"±{r.empirical_remainder:.2f}"])
    return render_table(["Finger","Joint","Movement","Angle","ROM maxima","Nominal","Local r (mm)","Empirical rem. (deg)"],body)

def _label(x: str) -> str:
    return {"NOT_RUN":"Not run","Z3_INNER_WITNESS_SEARCH":"Z3 inner","Z3_OUTER_LOCAL_SCREEN":"Z3 outer","NONLINEAR_REFINEMENT_SEARCH":"Nonlinear search","LOCAL_NONLINEAR_FALSIFICATION":"Local nonlinear falsification","ADAPTIVE_LOCAL_REMAINDER":"Local remainder","NONE":"None","EXACT_NONLINEAR_WITNESS_CONFIRMED":"Exact witness","SURROGATE_ROBUST_UNDER_EMPIRICAL_REMAINDER":"Locally robust (empirical)","EMPIRICAL_REMAINDER_CONTRADICTED":"REMAINDER CONTRADICTED","INCONCLUSIVE_REMAINDER_EXCEEDS_ROM_MARGIN":"Remainder exceeds ROM margin","INCONCLUSIVE_EMPIRICAL_REMAINDER_UNSTABLE":"No stable remainder","INCONCLUSIVE_Z3_CANDIDATE_INVALID":"Inconclusive","INCONCLUSIVE_Z3_OUTER_SAT":"Inconclusive outer SAT","SOLVER_UNKNOWN":"Solver unknown"}.get(x,x)

def table_3(rows: Sequence[VerificationRow]) -> str:
    body=[]
    for r in rows:
        f,j=joint_parts(r.joint)
        body.append([f,j,movement_label(r.movement),_label(r.outer_solver_result),_label(r.inner_solver_result),_label(r.evidence_source),_label(r.uncertainty_result),"--" if r.exact_witness_angle is None else f"{r.exact_witness_angle:.2f}","--" if r.exact_witness_radius_mm is None else f"{r.exact_witness_radius_mm:.3f}","YES" if r.soundness_alarm else "no"])
    return render_table(["Finger","Joint","Movement","Outer Z3","Inner Z3","Evidence","Result","Witness angle","Witness r (mm)","Alarm"],body)

def table_3_notes() -> str:
    return "Evidence notes:\n- Exact witness: nonlinear counterexample satisfying landmark and segment constraints.\n- Locally robust (empirical): Z3-UNSAT at the displayed local radius using an empirical remainder.\n- REMAINDER CONTRADICTED: an exact nonlinear reversal was found inside the same local radius after outer UNSAT.\n- Remainder exceeds ROM margin: the contracted nominal-valid interval collapsed, so no robustness certificate was attempted.\n- Inconclusive: neither an exact witness nor a defensible robustness conclusion was obtained."

def adaptive_remainder_summary(audit: Mapping[str,object]) -> str:
    body=[]
    for rt,ra in audit.get("per_radius",{}).items():
        stable=ra.get("stable_by_dof",{})
        obs=ra.get("final_observed_deg",{})
        bounds=ra.get("encoded_remainder_bounds_deg",{})
        body.append([rt,sum(bool(v) for v in stable.values()),len(stable),str(ra.get("stage_sample_counts_total",[])),ra.get("heldout_samples_total",0),f"{max(map(float,obs.values()),default=0):.3f}",f"{max(map(float,bounds.values()),default=0):.3f}"])
    return render_table(["Radius (mm)","Stable DOFs","Total DOFs","Calibration stages","Held-out","Max residual (deg)","Max encoded remainder (deg)"],body) if body else "No empirical remainder analysis required."

def selected_radius_table(audit: Mapping[str,object]) -> str:
    radii=audit.get("selected_local_radius_mm_by_dof",{})
    bounds=audit.get("selected_remainder_bound_deg_by_dof",{})
    body=[]
    for k in sorted(radii):
        r,b=radii[k],bounds.get(k)
        body.append([k,"--" if r is None else f"{float(r):.2f}","--" if b is None else f"{float(b):.3f}"])
    return render_table(["DOF","Selected stable local radius (mm)","Empirical remainder used (deg)"],body)

def affine_swing_table(J: Mapping[AngleKey,np.ndarray], selected_r: Mapping[AngleKey,Optional[float]], full_radius: float) -> str:
    body=[]
    for k in sorted(J):
        r=selected_r.get(k)
        local="--" if r is None else f"{exact_ball_affine_swing_bound(J[k],float(r)):.3f}"
        full=f"{exact_ball_affine_swing_bound(J[k],float(full_radius)):.3f}"
        body.append([f"{k[0]}:{k[1]}","--" if r is None else f"{float(r):.2f}",local,full])
    return render_table(["DOF","Local r (mm)","Ball-only affine swing at local r (deg)","Ball-only affine swing at full rho (deg)"],body)

def cardinality_table(records: Sequence[Mapping[str,object]], title: str) -> str:
    if not records:
        return f"{title}: not available"
    return title+"\n"+render_table(["k","Solver result","Attempt","Timeout (ms)","reason_unknown","Query ID"],[[r.get("k"),r.get("solver_result"),r.get("attempt","initial"),r.get("timeout_ms") if r.get("timeout_ms") is not None else "--",r.get("reason_unknown") or "--",r.get("query_id")] for r in records])

# -----------------------------------------------------------------------------
# 7. Main workflow
# -----------------------------------------------------------------------------

def main() -> None:
    if not HAVE_Z3:
        raise RuntimeError("Install z3-solver")
    total=time.perf_counter()
    pose=POSE_242499_2324
    points=validate_points(np.asarray(pose["points"],dtype=float))
    handedness=str(pose["handedness"])

    sign_test=run_sign_convention_self_test()
    observability_test=run_observability_self_test()
    print("SIGN-CONVENTION SELF-TEST: PASS")
    print("  "+", ".join(f"{k}={v:.2f} deg" for k,v in sign_test.items()))

    sigma2,sigma3,sv_gap,sv_rel=palm_svd_conditioning(points)
    print("\nPALM-FRAME SVD CONDITIONING")
    print(f"sigma2={sigma2:.6f}, sigma3={sigma3:.6f}, gap={sv_gap:.6f}, relative_gap={sv_rel:.6f}")
    if sv_rel<DEFAULT_SVD_RELATIVE_GAP_WARNING:
        print(f"WARNING: palm-normal SVD gap is small (relative gap < {DEFAULT_SVD_RELATIVE_GAP_WARNING:g}).")

    t=time.perf_counter()
    angle_rows=build_angle_rows(points,handedness)
    angles_ms=(time.perf_counter()-t)*1000
    nominal={(r.joint,r.movement):float(r.angle_deg) for r in angle_rows if r.z3_eligible and r.angle_deg is not None}
    expected=set(VERIFIED_DOF_KEYS)
    actual=set(nominal)
    missing=sorted(expected-actual)
    unexpected=sorted(actual-expected)
    if missing or unexpected:
        raise RuntimeError(f"Verified DOF set mismatch. Missing={missing}; unexpected={unexpected}")
    if len(nominal)!=EXPECTED_Z3_ANATOMICAL_DOFS:
        raise RuntimeError(f"Expected {EXPECTED_Z3_ANATOMICAL_DOFS} anatomical Z3 DOFs, found {len(nominal)}")
    print("\nTABLE 1. CALCULATED JOINT-ANGLE ESTIMATES")
    print(table_1(angle_rows))

    print("\nAdaptive empirical remainder analysis...")
    t=time.perf_counter()
    J=numerical_angle_jacobian(points,handedness,list(nominal),DEFAULT_FD_STEP_MM)
    jac_ms=(time.perf_counter()-t)*1000
    t=time.perf_counter()
    selected_r,selected_rem,audit=adaptive_local_remainder_analysis(points,handedness,nominal,J,DEFAULT_LANDMARK_RADIUS_MM,DEFAULT_ADAPTIVE_SURROGATE_RADII_MM,FULL_ANALYSIS_REMAINDER_STAGES,DEFAULT_REMAINDER_SEEDS,FULL_ANALYSIS_HELDOUT_REMAINDER_SAMPLES,DEFAULT_HELDOUT_SEEDS,DEFAULT_REMAINDER_SAFETY_FACTOR,DEFAULT_REMAINDER_FLOOR_DEG,DEFAULT_REMAINDER_STABILITY_REL,DEFAULT_REMAINDER_STABILITY_ABS_DEG)
    rem_ms=(time.perf_counter()-t)*1000
    if audit["unresolved_unstable_dofs"]:
        print("WARNING: no stable tested local radius for: "+", ".join(audit["unresolved_unstable_dofs"]))

    t=time.perf_counter()
    rows=verify_all_dofs(points,handedness,angle_rows,nominal,J,selected_r,selected_rem,DEFAULT_LANDMARK_RADIUS_MM,DEFAULT_SEGMENT_LENGTH_TOLERANCE_MM,FULL_ANALYSIS_TIMEOUT_MS,32,DEFAULT_RANDOM_SEED,DEFAULT_INNER_WITNESS_MARGIN_SCALE)
    z3_ms=(time.perf_counter()-t)*1000
    t=time.perf_counter()
    global_result=run_global_cardinality_analysis(points,handedness,nominal,J,audit,DEFAULT_LANDMARK_RADIUS_MM,DEFAULT_SEGMENT_LENGTH_TOLERANCE_MM,FULL_ANALYSIS_GLOBAL_TIMEOUT_MS,FULL_ANALYSIS_GLOBAL_BOUNDARY_TIMEOUT_MS,FULL_ANALYSIS_GLOBAL_MAX_QUERIES,DEFAULT_GLOBAL_REFINEMENT_SAMPLES,DEFAULT_RANDOM_SEED)
    global_ms=(time.perf_counter()-t)*1000

    print("\nTABLE 2. JOINT-ANGLE AND ROM RESULTS")
    print(table_2(rows))
    print("\nTABLE 3. Z3 VERIFICATION RESULTS")
    print(table_3(rows))
    print(table_3_notes())
    print("\nADAPTIVE REMAINDER SUMMARY")
    print(adaptive_remainder_summary(audit))
    print("\nSELECTED LOCAL SURROGATE RADIUS BY DOF")
    print(selected_radius_table(audit))
    print("\nBALL-ONLY AFFINE SWING BOUNDS")
    print(affine_swing_table(J,selected_r,DEFAULT_LANDMARK_RADIUS_MM))
    print("\n"+cardinality_table(global_result.outer_cardinality_results,"WHOLE-HAND OUTER-Z3 LOCAL SURROGATE CARDINALITY"))
    print("\n"+cardinality_table(global_result.inner_cardinality_results,"WHOLE-HAND INNER-Z3 WITNESS-SEARCH CARDINALITY"))
    print("\nWHOLE-HAND SUMMARY")
    print(f"Full uncertainty radius: {global_result.full_uncertainty_radius_mm:g} mm")
    print(f"Common local surrogate radius: {global_result.common_surrogate_radius_mm}")
    print(f"Inner Z3 candidate-search radius: {global_result.inner_witness_search_radius_mm:g} mm")
    print(f"Nominal ROM violation keys: {', '.join(global_result.nominal_violation_keys) or 'none'}")
    print(f"Z3-seeded exact nonlinear lower bound (total violations): {global_result.z3_seeded_exact_lower_bound}")
    print(f"Z3-seeded exact violation keys: {', '.join(global_result.z3_seeded_violation_keys) or 'none'}")
    print(f"Z3-seeded induced violation keys: {', '.join(global_result.z3_seeded_induced_violation_keys) or 'none'}")
    print(f"Full-radius exact nonlinear lower bound (total violations): {global_result.full_radius_exact_lower_bound}")
    print(f"Full-radius exact violation keys: {', '.join(global_result.full_radius_violation_keys) or 'none'}")
    print(f"Full-radius induced violation keys: {', '.join(global_result.full_radius_induced_violation_keys) or 'none'}")
    print(f"Local surrogate largest SAT k: {global_result.local_surrogate_largest_sat}")
    print(f"Local surrogate upper bound: {global_result.local_surrogate_upper_bound}")
    print(f"Local surrogate exact maximum: {global_result.local_surrogate_exact_maximum if global_result.local_surrogate_exact_maximum is not None else 'unresolved'}")
    print(f"UNKNOWN query IDs after boundary retry: {', '.join(global_result.unknown_query_ids) or 'none'}")

    counts={
        "Nominal ROM violations":sum(r.nominal_result=="EXCEEDS_ROM_MAXIMA" for r in rows),
        "Exact nonlinear witnesses":sum(r.uncertainty_result=="EXACT_NONLINEAR_WITNESS_CONFIRMED" for r in rows),
        "Locally robust (empirical)":sum(r.uncertainty_result=="SURROGATE_ROBUST_UNDER_EMPIRICAL_REMAINDER" for r in rows),
        "Remainder contradicted alarms":sum(r.soundness_alarm for r in rows),
        "Collapsed ROM margins":sum(r.uncertainty_result=="INCONCLUSIVE_REMAINDER_EXCEEDS_ROM_MARGIN" for r in rows),
        "Unstable remainder":sum(r.uncertainty_result=="INCONCLUSIVE_EMPIRICAL_REMAINDER_UNSTABLE" for r in rows),
        "Inconclusive Z3 candidates":sum(r.uncertainty_result=="INCONCLUSIVE_Z3_CANDIDATE_INVALID" for r in rows),
        "Solver unknown":sum(r.uncertainty_result=="SOLVER_UNKNOWN" for r in rows),
    }
    print("\nAGGREGATE EVIDENCE COUNTS")
    for k,v in counts.items():
        print(f"{k}: {v}")
    total_ms=(time.perf_counter()-total)*1000
    print("\nTIMING")
    print(f"Angle calculation: {angles_ms:.2f} ms")
    print(f"Jacobian calculation: {jac_ms:.2f} ms")
    print(f"Adaptive remainder analysis: {rem_ms:.2f} ms")
    print(f"Individual Z3 + exact validation: {z3_ms:.2f} ms")
    print(f"Whole-hand Z3 + exact refinement: {global_ms:.2f} ms")
    print(f"Total: {total_ms:.2f} ms")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nAnalysis cancelled.")
        raise SystemExit(130)
