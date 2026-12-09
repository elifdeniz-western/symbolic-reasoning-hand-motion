"""Convert ordinary landmark poses into exact-valued proof tasks."""
from fractions import Fraction as F
import math
import numpy as np
from hand_kinematics import Angle_calculation as angle
from analyses.neutral_to_target import Neutral_target_activation_final as paired
from validation.remainder import Certified_remainder_pilot as pilot
from .input_validation import validate_pose, validate_task


def make_rom_input(pose, joint, movement, radius='0.5', edge_tolerance='1', rom=None):
    """Freeze a pose into exact binary64 landmark values and rational settings.

    Radius and edge tolerance are decimal strings, in millimetres. The numerical
    Jacobian only guides subdivision; it is not a proof assumption.
    """
    points, hand = validate_pose(pose)
    key = joint, movement
    if key not in angle.VERIFIED_DOF_KEYS:
        raise ValueError(f'Unsupported joint/movement: {key}')
    r, tau = F(str(radius)), F(str(edge_tolerance))
    if r <= 0 or tau < 0:
        raise ValueError('Radius must be positive; edge tolerance must be nonnegative')
    nominal = angle.calculate_raw_angles(points, hand)[key]
    if nominal is None or not math.isfinite(nominal):
        raise ValueError('The requested nominal angle is not observable')
    bounds = angle.rom_interval(*key) if rom is None else rom
    if len(bounds) != 2:
        raise ValueError('ROM must have two endpoints in degrees')
    bounds = [F(str(v)) for v in bounds]
    if not -180 <= bounds[0] < bounds[1] <= 180:
        raise ValueError('ROM must be ordered inside [-180, 180] degrees')
    gradient = angle.numerical_angle_jacobian(points, hand, [key], angle.DEFAULT_FD_STEP_MM)[key]
    exact = lambda value: str(F.from_float(float(value)))
    return dict(case_id=f'{joint}__{movement}', joint=joint, movement=movement,
                handedness=hand, radius_mm=str(r), edge_tolerance_mm=str(tau),
                points_exact=[[exact(v) for v in row] for row in points],
                basis_exact=[[str(v) for v in row] for row in pilot.exact_basis(points, hand)],
                geometric_epsilon_exact=exact(angle.EPS),
                observability_threshold_exact=exact(angle.MIN_IN_PLANE_PROJECTION_RATIO),
                rom_exact=[str(v) for v in bounds], nominal_angle_deg=nominal,
                nominal_status='WITHIN ROM' if bounds[0] <= F.from_float(nominal) <= bounds[1] else 'OUTSIDE ROM',
                affine_coefficients_exact=[[exact(v) for v in row] for row in gradient],
                edge_nominal_lengths_exact={f'{a},{b}':exact(np.linalg.norm(points[b]-points[a]))
                                           for _,a,b in angle.GEOMETRY_SEGMENTS})


def make_whole_hand_input(pose, radius='0.5', edge_tolerance='1', upper_bound=3):
    """One landmark configuration is shared by all 15 angle calculations."""
    task = dict(id='whole_hand',kind='WHOLE_HAND',radius=float(radius),upper_bound=upper_bound,
                inputs=[[make_rom_input(pose,j,m,radius,edge_tolerance) for j,m in angle.VERIFIED_DOF_KEYS]])
    validate_task(task)
    return task


def make_paired_input(neutral, target, finger, kind, radius='0.5', edge_tolerance='1', threshold=5.0):
    """Independent neutral/target regions; all joints within one pose are shared."""
    if finger not in paired.FLEXION_KEYS:
        raise ValueError('finger must be T, I, M, R or L')
    if kind not in ('TARGET_ACTIVATION','OFF_TARGET_COMOVEMENT'):
        raise ValueError('Unknown paired score')
    groups = [[make_rom_input(pose,j,m,radius,edge_tolerance) for j,m in paired.FLEXION_KEYS[finger]]
              for pose in (neutral,target)]
    changes = [angle._circular_difference_deg(t['nominal_angle_deg'],n['nominal_angle_deg']) for n,t in zip(*groups)]
    nominal = sum(changes) if kind=='TARGET_ACTIVATION' else sum(abs(x) for x in changes)
    prop = dict(kind=kind,finger=finger,radius=float(radius),threshold=float(threshold),nominal=nominal)
    task = dict(id=f'{kind}__{finger}',kind='PAIRED',property=prop,inputs=groups)
    validate_task(task)
    return task
