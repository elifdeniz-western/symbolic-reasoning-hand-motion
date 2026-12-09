"""Exact-real interval certificates for all fifteen selected angle definitions.

The moving-palm covariance/eigenvector proof and exact interval primitives are
reused from the existing pilot. This module extends the angle construction to
all long-finger MCP/PIP/DIP FE, thumb MCP/IP FE, and thumb MCP AA. It does not
certify bitwise NumPy execution, physiological validity or tracking accuracy.

For a unit palm normal n and parent u, let e=normalize(u-(u.n)n),
L=norm(u-(u.n)n), a=u.n, c=e.v, b=n.v for the child v. The hinge axis is e x n.
The exact FE angle is atan2(L*b-a*c, L*c+a*b). Long-finger MCP uses the palm-
projected reference, so positive factors cancel to give atan2(b,c).
Thumb AA is atan2(n.(u x v), u.v-(u.n)(v.n)), with sign reversed for left hands.
All omitted normalization factors are proved positive by the geometric guards.

The general atan2 implementation uses one open half-plane at a time. It fails
closed on a box meeting the origin or the negative-x branch cut; it never
unwraps across that cut implicitly. Exact ordinary-angle residual bounds also
bound the absolute circular residual used by the empirical pipeline.
"""
from fractions import Fraction
from functools import lru_cache

from hand_kinematics import Angle_calculation as angle
from validation.remainder import Certified_remainder_pilot as pilot
from validation.remainder.Certified_interval_arithmetic import Interval, pi_interval

VERSION = "all-15-dofs-moving-palm-interval-v1"
NotCertified = pilot.NotCertified
require = pilot.require
dot, cross, norm, project = pilot.dot, pilot.cross, pilot.interval_norm, pilot.project
record = pilot.interval_record


def atan2_general_degrees(y, x):
    """Principal-angle enclosure on a certified continuous open half-plane."""
    bits = min(y.bits, x.bits)
    if x.lo > 0:
        radians = (y / x).atan()
        branch = "positive cosine coordinate"
    elif y.lo > 0:
        radians = pi_interval(bits) / 2 - (x / y).atan()
        branch = "positive sine coordinate"
    elif y.hi < 0:
        radians = -pi_interval(bits) / 2 - (x / y).atan()
        branch = "negative sine coordinate"
    else:
        raise NotCertified("Cannot exclude the atan2 origin or principal-angle branch cut.")
    return radians * 180 / pi_interval(bits), branch


def segment(points, start, end, radius, bits):
    return [Interval(points[end][j] - points[start][j] - 2 * radius,
                     points[end][j] - points[start][j] + 2 * radius, bits=bits)
            for j in range(3)]


@lru_cache(maxsize=512)
def shared_geometry(points, basis, handedness, radius, bits):
    """Proof obligations shared by a pose/radius; cached immutable inputs only."""
    I = lambda value: Interval.point(value, bits=bits)
    eps = Fraction.from_float(float(angle.EPS))
    threshold = Fraction.from_float(float(angle.MIN_IN_PLANE_PROJECTION_RATIO))
    report = {"stage": "palm_normal", "ok": False}
    try:
        normal, second_lower, palm = pilot.moving_normal(points, basis, radius, bits)
        report["palm_certificate"] = palm
        report["stage"] = "shared_geometry"
        require(second_lower > eps * eps, "Palm noncollinearity is not certified.")
        seg = lambda a, b: segment(points, a, b, radius, bits)
        minimum = None
        for chain in ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12),
                      (13, 14, 15, 16), (17, 18, 19, 20)):
            for a, b in zip(chain, chain[1:]):
                lower = I(sum((points[b][j] - points[a][j]) ** 2 for j in range(3))).sqrt().lo - 2 * radius
                require(lower > eps, f"Segment {a}->{b} could become degenerate.")
                require(lower * threshold > eps, f"Segment {a}->{b} normalization guard is not certified.")
                minimum = lower if minimum is None else min(minimum, lower)
        preferred = cross(seg(0, 17), seg(0, 5))
        require(handedness in ("left", "right"), "Unknown handedness.")
        if handedness == "right":
            preferred = [-v for v in preferred]
        require(norm(preferred).lo > eps, "Preferred palm orientation could be degenerate.")
        alignment = dot(normal, preferred)
        require(alignment.lo > 0, "Could not certify the handed palm-normal orientation.")
        longitudinal = norm(project(seg(0, 9), normal))
        require(longitudinal.lo > eps, "Palm longitudinal axis could be degenerate.")
        descriptive = {}
        for a, b in ((0, 5), (0, 9), (0, 13), (0, 17), (1, 2)):
            length = norm(project(seg(a, b), normal))
            require(length.lo > eps, f"Descriptive reference {a}->{b} could have a zero palm projection.")
            require(length.lo * threshold > eps, f"Descriptive reference {a}->{b} normalization guard is not certified.")
            descriptive[f"{a}->{b}"] = record(length)
        report["shared_geometry_certificate"] = {
            "minimum_chain_segment_length_lower": pilot.fraction_text(minimum),
            "preferred_orientation_dot": record(alignment),
            "longitudinal_projection_length": record(longitudinal),
            "descriptive_reference_projection_lengths": descriptive,
        }
        report["ok"] = True
        report["stage"] = "shared_geometry_complete"
        # Interval objects are immutable and the returned report is never modified.
        report["normal"] = tuple(normal)
    except (NotCertified, ValueError, ZeroDivisionError) as error:
        report["failure_reason"] = str(error)
    return report


def segment_indices(key):
    joint, movement = key
    require(key in angle.VERIFIED_DOF_KEYS, "Angle definition is outside the 15 selected DOFs.")
    if joint == "thumb_mcp":
        return (1, 2), (2, 3), False
    if joint == "thumb_ip":
        return (2, 3), (3, 4), False
    finger, level = joint.split("_", 1)
    mcp, pip, dip, tip = angle.FINGERS[finger]
    if level == "mcp":
        return (0, mcp), (mcp, pip), True
    if level == "pip":
        return (mcp, pip), (pip, dip), False
    return (pip, dip), (dip, tip), False


def certify_angle(points, handedness, normal, radius, bits, key):
    parent_indices, child_indices, project_reference = segment_indices(key)
    parent = segment(points, *parent_indices, radius, bits)
    child = segment(points, *child_indices, radius, bits)
    eps = Fraction.from_float(float(angle.EPS))
    threshold = Fraction.from_float(float(angle.MIN_IN_PLANE_PROJECTION_RATIO))
    parent_length, child_length = norm(parent), norm(child)
    require(parent_length.lo > eps and child_length.lo > eps, "Joint segment could be degenerate.")
    reference = project(parent, normal)
    reference_length = norm(reference)
    require(reference_length.lo > eps, "Parent palm projection could vanish.")
    parent_ratio = reference_length / parent_length
    require(parent_ratio.lo >= threshold, "Parent projection observability is not certified.")
    require(reference_length.lo > eps, "Parent projected normalization guard is not certified.")
    if key[1] == "aa":
        child_projected = project(child, normal)
        child_projected_length = norm(child_projected)
        child_ratio = child_projected_length / child_length
        require(child_ratio.lo >= threshold, "Child projection observability is not certified.")
        require(child_projected_length.lo > eps, "Child palm projection could vanish.")
        sine = dot(normal, cross(parent, child))
        cosine = dot(parent, child) - dot(parent, normal) * dot(child, normal)
        formula = "atan2(n.(u x v), u.v-(u.n)(v.n)); left sign reversed"
    else:
        direction = [v / reference_length for v in reference]
        parent_normal = dot(parent, normal)
        child_normal = dot(child, normal)
        child_direction = dot(child, direction)
        child_projected_length = (child_normal.square() + child_direction.square()).sqrt()
        child_ratio = child_projected_length / child_length
        require(child_ratio.lo >= threshold, "Child projection observability is not certified.")
        require(child_projected_length.lo > eps, "Child hinge-plane projection could vanish.")
        if project_reference:
            sine, cosine = child_normal, child_direction
            formula = "atan2(n.v, e.v), palm-projected MCP reference"
        else:
            sine = reference_length * child_normal - parent_normal * child_direction
            cosine = reference_length * child_direction + parent_normal * child_normal
            formula = "atan2(L*b-a*c, L*c+a*b), unprojected parent reference"
    enclosure, branch = atan2_general_degrees(sine, cosine)
    if key[1] == "aa" and handedness == "left":
        enclosure = -enclosure
    return enclosure, {
        "parent_segment": list(parent_indices), "child_segment": list(child_indices),
        "formula": formula, "branch": branch,
        "parent_projection_ratio": record(parent_ratio), "child_projection_ratio": record(child_ratio),
        "atan2_sine_coordinate": record(sine), "atan2_cosine_coordinate": record(cosine),
        "angle_range_deg": record(enclosure),
    }


def evaluate(inputs, timeout_ms):
    key = (inputs["joint"], inputs["movement"])
    require(key in angle.VERIFIED_DOF_KEYS, "Unsupported DOF.")
    points = tuple(tuple(Fraction(v) for v in row) for row in inputs["points_exact"])
    basis = tuple(tuple(Fraction(v) for v in row) for row in inputs["basis_exact"])
    radius, bits = Fraction(inputs["radius_mm"]), inputs["bits"]
    require(radius > 0 and bits >= 32, "Positive radius and at least 32 bits required.")
    require(len(points) == 21 and all(len(row) == 3 for row in points), "Invalid landmarks.")
    require(Fraction(inputs["observability_threshold_exact"]) == Fraction.from_float(float(angle.MIN_IN_PLANE_PROJECTION_RATIO)), "Observability threshold changed.")
    require(Fraction(inputs["geometric_epsilon_exact"]) == Fraction.from_float(float(angle.EPS)), "Geometric epsilon changed.")
    report = {"status": "UNRESOLVED", "stage": "palm_normal", "inputs": inputs}
    context = shared_geometry(points, basis, inputs["handedness"], radius, bits)
    report.update({k: v for k, v in context.items() if k not in ("normal", "ok")})
    if not context["ok"]:
        return report
    try:
        report["stage"] = "joint_angle"
        enclosure, details = certify_angle(points, inputs["handedness"], context["normal"], radius, bits, key)
        report["angle_certificate"] = details
        lower, upper = (Fraction(v) for v in inputs["rom_exact"])
        nominal_within = inputs["nominal_status"] == "WITHIN ROM"
        direct = (enclosure.lo >= lower and enclosure.hi <= upper) if nominal_within else (enclosure.hi < lower or enclosure.lo > upper)
        report["direct_interval_certificate"] = direct
        if inputs["affine_coefficients_exact"] is not None:
            intercept = Fraction(inputs["affine_intercept_exact"])
            coefficients = [[Fraction(v) for v in row] for row in inputs["affine_coefficients_exact"]]
            require(len(coefficients) == 21 and all(len(row) == 3 for row in coefficients), "Invalid Jacobian dimensions.")
            require((lower <= intercept <= upper) == nominal_within, "Affine intercept classification mismatch.")
            affine = pilot.affine_range(intercept, coefficients, radius, bits)
            residual = enclosure - affine
            allowance = max(abs(residual.lo), abs(residual.hi))
            report["affine_range_deg"] = record(affine)
            report["residual_range_deg"] = record(residual)
            report["certified_remainder_exact_deg"] = pilot.fraction_text(allowance)
            report["stage"] = "outer_query"
            report["outer_query"] = pilot.certified_outer_query(intercept, coefficients, radius, allowance, (lower, upper), bits, timeout_ms)
        outer = report.get("outer_query", {}).get("status")
        report["status"] = ("CERTIFIED_DIRECT_AND_Z3" if direct and outer == "UNSAT" else
                            "CERTIFIED_DIRECT_ONLY" if direct else
                            "CERTIFIED_Z3_ONLY" if outer == "UNSAT" else "UNRESOLVED")
        report["stage"] = "complete"
        if report["status"] == "UNRESOLVED":
            report["failure_reason"] = "Rigorous enclosures do not exclude a ROM classification reversal."
    except (NotCertified, ValueError, ZeroDivisionError) as error:
        report["failure_reason"] = str(error)
        # A successfully established direct interval exclusion is independent
        # of failure of the optional surrogate construction.
        if report.get("direct_interval_certificate"):
            report["status"] = "CERTIFIED_DIRECT_ONLY"
    return report
