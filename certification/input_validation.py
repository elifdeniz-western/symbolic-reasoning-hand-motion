"""Validate geometry, labels, shared regions and computation budgets."""
from fractions import Fraction as F
import math
import numpy as np
from hand_kinematics import Angle_calculation as angle
from . import refined


def validate_pose(pose):
    points = angle.validate_points(np.asarray(pose['points_mm'], dtype=float))
    hand = pose['handedness']
    if hand not in ('left', 'right'):
        raise ValueError('handedness must be left or right')
    if not np.isfinite(points).all():
        raise ValueError('Landmark coordinates must be finite')
    return points, hand


def validate_rom_input(inputs):
    """Reject malformed labels and domains before a computation is attempted."""
    if inputs['handedness'] not in ('left', 'right'):
        raise ValueError('Invalid handedness')
    if (inputs['joint'], inputs['movement']) not in angle.VERIFIED_DOF_KEYS:
        raise ValueError('Unsupported joint/movement')
    points = np.asarray([[float(F(v)) for v in row] for row in inputs['points_exact']])
    validate_pose(dict(points_mm=points, handedness=inputs['handedness']))
    bounds = [F(x) for x in inputs['rom_exact']]
    if len(bounds) != 2 or not -180 <= bounds[0] < bounds[1] <= 180:
        raise ValueError('Invalid ROM interval')
    value = angle.calculate_raw_angles(points, inputs['handedness'])[inputs['joint'], inputs['movement']]
    if value is None or not math.isfinite(value):
        raise ValueError('Nominal angle is not observable')
    expected = 'WITHIN ROM' if bounds[0] <= F.from_float(value) <= bounds[1] else 'OUTSIDE ROM'
    if inputs['nominal_status'] != expected:
        raise ValueError('Nominal status does not match the configured angle and ROM')
    if abs(float(inputs['nominal_angle_deg'])-value) > 1e-8:
        raise ValueError('Stored nominal angle does not match the landmarks')
    # Construction verifies exact orthogonality, radius, epsilon and threshold.
    refined.Context(inputs, bits=80)


def validate_task(task):
    if task['kind'] not in ('PAIRED', 'WHOLE_HAND'):
        raise ValueError('Unknown extension kind')
    groups = task['inputs']
    if len(groups) != (2 if task['kind'] == 'PAIRED' else 1) or not all(groups):
        raise ValueError('Incorrect number of input pose groups')
    for group in groups:
        for inputs in group:
            validate_rom_input(inputs)
        first = group[0]
        for item in group[1:]:
            for name in ('points_exact','basis_exact','radius_mm','edge_tolerance_mm','handedness'):
                if item[name] != first[name]:
                    raise ValueError('Angles in one group must use the same pose and domain')
    if task['kind'] == 'WHOLE_HAND':
        keys = [(x['joint'],x['movement']) for x in groups[0]]
        if len(keys) != 15 or set(keys) != set(angle.VERIFIED_DOF_KEYS):
            raise ValueError('Whole-hand tasks require all 15 distinct selected angles')
        if not isinstance(task['upper_bound'], int) or not 0 <= task['upper_bound'] <= 15:
            raise ValueError('Whole-hand upper_bound must be an integer in [0, 15]')
    else:
        prop = task['property']
        if prop['kind'] not in ('TARGET_ACTIVATION','OFF_TARGET_COMOVEMENT'):
            raise ValueError('Unknown paired score')
        keys = [[(x['joint'],x['movement']) for x in group] for group in groups]
        if keys[0] != keys[1] or len(set(keys[0])) != len(keys[0]):
            raise ValueError('Paired groups require the same distinct angles in the same order')
        if not math.isfinite(float(prop['threshold'])) or not math.isfinite(float(prop['nominal'])):
            raise ValueError('Paired threshold and nominal score must be finite')
        changes = [angle._circular_difference_deg(t['nominal_angle_deg'],n['nominal_angle_deg'])
                   for n,t in zip(*groups)]
        score = sum(changes) if prop['kind']=='TARGET_ACTIVATION' else sum(abs(x) for x in changes)
        if abs(score-float(prop['nominal'])) > 1e-8:
            raise ValueError('Paired nominal score does not match its component angles')


def guard(max_nodes, bits):
    if not __debug__:
        raise RuntimeError('Certification cannot run with Python assertions disabled')
    if not isinstance(max_nodes,int) or max_nodes < 1 or not isinstance(bits,int) or bits < 32:
        raise ValueError('max_nodes must be positive and bits must be at least 32')
