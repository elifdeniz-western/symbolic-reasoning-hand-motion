"""A rigorous, deliberately narrow pilot for representative index MCP flexion.

Run:    python -m validation.remainder.Certified_remainder_pilot
Replay: python -m validation.remainder.Certified_remainder_pilot --replay PATH/certificate.json

This certifies the REAL-VALUED mathematical formulas implemented by the angle
pipeline, not the bit-for-bit floating-point execution of NumPy's SVD. Inputs
are the exact binary values of the stored landmarks. The affine coefficients
are the exact decimal numbers used by the original SMT encoder.

Proof construction
------------------
1. Every landmark ranges over its Euclidean ball. We deliberately omit segment
   constraints, so the certified domain CONTAINS the original admissible set.
2. Build an exactly orthogonal rational basis Q near the nominal SVD basis.
   NumPy only suggests Q; exact rational identities check its orthogonality.
3. For the five centered palm points c_i in that basis, the covariance is
   C0 + sum(c_i e_i^T + e_i c_i^T) + E. Here ||e_i|| <= r, E is positive
   semidefinite and trace(E) <= 5 r^2. Thus its diagonal error lies in
   +/-2r sum|c_ij| + [0,5r^2], and each off-diagonal error lies in
   +/-(r sum sqrt(c_ij^2+c_ik^2) + 5r^2/2).
4. In Q coordinates write C = [[a,b^T],[b,D]]. If a <= aU < dL <= lambda_min(D),
   interlacing isolates the smallest eigenvalue. Its unit eigenvector (s,x),
   with s>0, satisfies ||x|| <= eta*s, eta=||b||/(dL-aU). This gives a certified
   cone for the moving palm normal, not a fixed-frame approximation.
5. Certify orientation, nondegeneracy, observability and the angle branch.
   With u=p5-p0, v=p6-p5, e=normalize(u-(u.n)n), the exact source formula is
   atan2(n.v,e.v). Cancellation of positive normalization factors proves this
   identity. We require e.v>0, which fixes the principal branch.
6. Enclose this angle and the actual fixed affine model. Their interval
   difference gives a (possibly loose) uniform REAL residual bound.
7. Query Z3 using a rigorously outward-rounded landmark-ball polytope and the
   certified bound. Omitting segment constraints makes exclusion harder, but
   avoids depending on floating-point geometric-relaxation coefficients.

If any proof check fails, this program reports NOT CERTIFIED. There is no
random sampling, empirical padding, or inference from failed witness search.
This implementation is a computer-assisted numerical certificate, not a
HOL Light proof or certification of tracking accuracy. The arithmetic/proof
implementation and Z3 remain part of its trusted computing base.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np
import z3

from hand_kinematics import Angle_calculation as angle
from validation.remainder.Certified_interval_arithmetic import Interval, atan2_degrees, decimal_exact


from project_paths import ROOT, DATA_DIR, source_path, source_matches
KEY = ("index_mcp", "fe")
PALM = (0, 5, 9, 13, 17)
VERSION = "index-mcp-moving-palm-rational-interval-v1"


class NotCertified(Exception):
    """An unresolved proof obligation, not evidence that a property is false."""


def require(condition, message):
    if not condition:
        raise NotCertified(message)


def fraction_text(value):
    value = Fraction(value)
    return f"{value.numerator}/{value.denominator}"


def interval_record(value):
    return {
        "lower_exact": fraction_text(value.lo),
        "upper_exact": fraction_text(value.hi),
        "display_bounds": list(value.to_float_bounds()),
    }


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dot(first, second):
    return sum(a * b for a, b in zip(first, second))


def subtract(first, second):
    return [a - b for a, b in zip(first, second)]


def cross(first, second):
    a, b, c = first
    x, y, z = second
    return [b * z - c * y, c * x - a * z, a * y - b * x]


def interval_norm(vector):
    return sum(component.square() for component in vector).sqrt()


def project(vector, unit_normal):
    coefficient = dot(vector, unit_normal)
    return [v - coefficient * n for v, n in zip(vector, unit_normal)]


def exact_identity(size):
    return [[Fraction(int(i == j)) for j in range(size)] for i in range(size)]


def exact_multiply(first, second):
    return [[sum(first[i][k] * second[k][j] for k in range(len(second)))
             for j in range(len(second[0]))] for i in range(len(first))]


def householder(direction):
    """An exact rational orthogonal reflection from a nonzero rational vector."""
    denominator = dot(direction, direction)
    if denominator == 0:
        return exact_identity(len(direction))
    return [[Fraction(int(i == j)) - 2 * direction[i] * direction[j] / denominator
             for j in range(len(direction))] for i in range(len(direction))]


def exact_basis(points, handedness):
    """Use numerical eigenvectors ONLY to propose an exactly checked basis."""
    palm = np.asarray(points, dtype=float)[list(PALM)]
    _, _, vectors = np.linalg.svd(palm - palm.mean(axis=0), full_matrices=False)
    normal = angle.palm_frame(np.asarray(points, dtype=float), handedness)[0]
    direction = [Fraction(int(i == 0)) - Fraction.from_float(float(normal[i]))
                 for i in range(3)]
    first = householder(direction)
    # A second reflection approximately diagonalizes the tangent 2x2 block.
    transformed = np.asarray(first, dtype=float).T @ vectors[-2]
    tangent = transformed[1:] / np.linalg.norm(transformed[1:])
    second_small = householder([
        Fraction(1) - Fraction.from_float(float(tangent[0])),
        -Fraction.from_float(float(tangent[1])),
    ])
    second = exact_identity(3)
    for i in range(2):
        for j in range(2):
            second[i + 1][j + 1] = second_small[i][j]
    result = exact_multiply(first, second)
    check_basis(result)
    return result


def check_basis(basis):
    require(len(basis) == 3 and all(len(row) == 3 for row in basis),
            "The normal-reference basis must be 3x3.")
    transpose = [list(column) for column in zip(*basis)]
    require(exact_multiply(transpose, basis) == exact_identity(3),
            "Reference basis is not exactly orthogonal.")


def moving_normal(points, basis, radius, bits):
    """Verified covariance, isolated eigenvalue and moving-normal enclosure."""
    check_basis(basis)
    I = lambda value: Interval.point(value, bits=bits)
    count = len(PALM)
    centre = [sum(points[i][j] for i in PALM) / count for j in range(3)]
    centered = [subtract(points[i], centre) for i in PALM]
    coordinates = [[sum(row[k] * basis[k][j] for k in range(3))
                    for j in range(3)] for row in centered]
    covariance = [[I(0) for _ in range(3)] for _ in range(3)]
    quadratic = count * radius * radius
    for j in range(3):
        for k in range(j, 3):
            nominal = sum(row[j] * row[k] for row in coordinates)
            if j == k:
                linear = 2 * radius * sum(abs(row[j]) for row in coordinates)
                value = Interval(nominal - linear, nominal + linear + quadratic, bits=bits)
            else:
                linear = I(radius) * sum(I(row[j] ** 2 + row[k] ** 2).sqrt()
                                        for row in coordinates)
                width = linear.hi + quadratic / 2
                value = Interval(nominal - width, nominal + width, bits=bits)
            covariance[j][k] = covariance[k][j] = value

    # This lower bound is valid for every symmetric 2x2 matrix in the box.
    d11, d22, d12 = covariance[1][1], covariance[2][2], covariance[1][2]
    discriminant_upper = ((d11 - d22).square() + 4 * d12.square()).sqrt().hi
    d_lower = (d11.lo + d22.lo - discriminant_upper) / 2
    a_upper = covariance[0][0].hi
    gap_lower = d_lower - a_upper
    require(gap_lower > 0, "Could not isolate the smallest palm-covariance eigenvalue.")
    beta_upper = (covariance[0][1].square() + covariance[0][2].square()).sqrt().hi
    eta = I(beta_upper / gap_lower)
    denominator = (I(1) + eta.square()).sqrt()
    s_lower = (I(1) / denominator).lo
    rho_upper = (eta / denominator).hi
    require(0 < s_lower <= 1 and 0 <= rho_upper < 1,
            "Could not produce a useful normal cone.")
    normal = []
    for j in range(3):
        q = basis[j][0]
        transverse_upper = (I(rho_upper) * I(1 - q * q).sqrt()).hi
        component = I(q) * Interval(s_lower, 1, bits=bits)
        component = component + Interval(-transverse_upper, transverse_upper, bits=bits)
        normal.append(Interval(max(-1, component.lo), min(1, component.hi), bits=bits))
    report = {
        "covariance_in_reference_basis": [[interval_record(v) for v in row] for row in covariance],
        "smallest_eigenvalue_upper": fraction_text(a_upper),
        "second_eigenvalue_lower": fraction_text(d_lower),
        "eigenvalue_gap_lower": fraction_text(gap_lower),
        "normal_transverse_norm_upper": fraction_text(rho_upper),
        "normal_components": [interval_record(v) for v in normal],
    }
    return normal, d_lower, report


def certify_geometry_and_angle(points, handedness, normal, second_eigenvalue_lower,
                               radius, bits):
    """Propagate the full moving frame and prove all relevant source guards."""
    I = lambda value: Interval.point(value, bits=bits)
    eps = Fraction.from_float(float(angle.EPS))
    threshold = Fraction.from_float(float(angle.MIN_IN_PLANE_PROJECTION_RATIO))
    require(second_eigenvalue_lower > eps * eps, "Palm noncollinearity is not certified.")

    # Difference of two landmark balls has radius 2r. Its coordinate box is
    # conservative; the shared-landmark dependencies need not be assumed away.
    def segment(start, end):
        return [Interval(points[end][j] - points[start][j] - 2 * radius,
                         points[end][j] - points[start][j] + 2 * radius, bits=bits)
                for j in range(3)]

    minimum_length = None
    for chain in ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12),
                  (13, 14, 15, 16), (17, 18, 19, 20)):
        for start, end in zip(chain, chain[1:]):
            nominal_length = I(sum((points[end][j] - points[start][j]) ** 2
                                   for j in range(3))).sqrt().lo
            lower = nominal_length - 2 * radius
            require(lower > eps, f"Segment {start}->{end} could become degenerate.")
            require(lower * threshold > eps,
                    f"Segment {start}->{end} cannot certify downstream normalization guards.")
            minimum_length = lower if minimum_length is None else min(minimum_length, lower)

    preferred = cross(segment(0, 17), segment(0, 5))
    if handedness == "right":
        preferred = [-v for v in preferred]
    else:
        require(handedness == "left", "Unknown handedness.")
    preferred_length = interval_norm(preferred)
    require(preferred_length.lo > eps, "Preferred palm orientation could be degenerate.")
    alignment = dot(normal, preferred)
    require(alignment.lo > 0, "Could not certify the handed palm-normal orientation.")
    longitudinal_length = interval_norm(project(segment(0, 9), normal))
    require(longitudinal_length.lo > eps, "Palm longitudinal axis could be degenerate.")
    # calculate_raw_angles also computes descriptive CMC/TMC quantities before
    # returning the selected angle. Their unconditional signed-angle calls
    # require nonzero palm projections, even though they are not verified DOFs.
    descriptive_projection_lengths = {}
    for start, end in ((0, 5), (0, 9), (0, 13), (0, 17), (1, 2)):
        length = interval_norm(project(segment(start, end), normal))
        require(length.lo > eps,
                f"Descriptive reference {start}->{end} could have a zero palm projection.")
        require(length.lo * threshold > eps,
                f"Reference {start}->{end} cannot certify downstream normalization guards.")
        descriptive_projection_lengths[f"{start}->{end}"] = interval_record(length)

    parent, child = segment(0, 5), segment(5, 6)
    parent_norm, child_norm = interval_norm(parent), interval_norm(child)
    require(parent_norm.lo > eps and child_norm.lo > eps, "Joint segment could be degenerate.")
    reference = project(parent, normal)
    reference_norm = interval_norm(reference)
    require(reference_norm.lo > eps, "MCP reference projection could vanish.")
    parent_ratio = reference_norm / parent_norm
    require(parent_ratio.lo >= threshold, "Parent projection observability is not certified.")
    direction = [value / reference_norm for value in reference]

    # Mathematically equivalent to the source's projected, normalized atan2.
    sine_coordinate = dot(normal, child)
    cosine_coordinate = dot(direction, child)
    require(cosine_coordinate.lo > 0, "Could not certify a common atan2 branch.")
    projected_child_norm = (cosine_coordinate.square() + sine_coordinate.square()).sqrt()
    child_ratio = projected_child_norm / child_norm
    require(child_ratio.lo >= threshold, "Child projection observability is not certified.")
    require(projected_child_norm.lo > eps, "Projected child segment could vanish.")
    angle_range = atan2_degrees(sine_coordinate, cosine_coordinate)
    report = {
        "minimum_chain_segment_length_lower": fraction_text(minimum_length),
        "preferred_orientation_dot": interval_record(alignment),
        "longitudinal_projection_length": interval_record(longitudinal_length),
        "descriptive_reference_projection_lengths": descriptive_projection_lengths,
        "parent_projection_ratio": interval_record(parent_ratio),
        "child_projection_ratio": interval_record(child_ratio),
        "atan2_sine_coordinate": interval_record(sine_coordinate),
        "atan2_cosine_coordinate": interval_record(cosine_coordinate),
        "angle_range_deg": interval_record(angle_range),
        "principal_branch": "cosine coordinate is strictly positive; angle in (-90,90) degrees",
    }
    return angle_range, report


def affine_range(intercept, coefficients, radius, bits):
    """Exact-ball support bound for the fixed affine model, not a sampled bound."""
    bound = Interval.point(0, bits=bits)
    for row in coefficients:
        bound += Interval.point(sum(value * value for value in row), bits=bits).sqrt() * radius
    return Interval(intercept - bound.hi, intercept + bound.hi, bits=bits)


def certified_outer_query(intercept, coefficients, radius, remainder, rom, bits, timeout_ms):
    """An outer query with rigorous rational ball constraints and no edge pruning."""
    real = lambda value: z3.RealVal(fraction_text(value))
    solver = z3.Solver()
    solver.set(timeout=timeout_ms)
    variables = [[z3.Real(f"delta_{i}_{j}") for j in range(3)] for i in range(21)]
    for row in variables:
        for direction in angle.OUTER_DIRS:
            support = (Interval.point(sum(c * c for c in direction), bits=bits).sqrt()
                       * radius).hi
            expression = sum(c * value for c, value in zip(direction, row))
            solver.add(expression >= real(-support), expression <= real(support))
    theta = real(intercept) + sum(real(coefficients[i][j]) * variables[i][j]
                                  for i in range(21) for j in range(3))
    lower, upper = rom
    if lower <= intercept <= upper:
        reversal = z3.Or(theta < real(lower + remainder), theta > real(upper - remainder))
    else:
        reversal = z3.And(theta >= real(lower - remainder), theta <= real(upper + remainder))
    solver.add(reversal)
    status = solver.check()
    return {
        "status": str(status).upper(),
        "reason_unknown": solver.reason_unknown() if status == z3.unknown else "",
        "smt2": solver.to_smt2(),
        "domain": "outward-rounded ball polytope; segment constraints omitted conservatively",
        "affine_coefficients": "same exact decimals and coefficient dropping as original encoder",
    }


def make_inputs(radius, bits):
    pose = angle.POSE_242499_2324
    points_float = np.asarray(pose["points"], dtype=float)
    handedness = str(pose["handedness"])
    points = [[Fraction.from_float(float(value)) for value in row] for row in points_float]
    nominal = angle.calculate_raw_angles(points_float, handedness)[KEY]
    if nominal is None:
        raise NotCertified("Nominal angle is unavailable.")
    gradient = angle.numerical_angle_jacobian(points_float, handedness, [KEY],
                                            angle.DEFAULT_FD_STEP_MM)[KEY]
    coefficients = [[decimal_exact(angle._decimal(float(value))) if abs(value) > 1e-14
                     else Fraction(0) for value in row] for row in gradient]
    return {
        "frame": int(pose["frame"]), "joint": KEY[0], "movement": KEY[1],
        "handedness": handedness, "radius_mm": fraction_text(radius), "bits": bits,
        "points_exact": [[fraction_text(v) for v in row] for row in points],
        "basis_exact": [[fraction_text(v) for v in row] for row in exact_basis(points_float, handedness)],
        "affine_intercept_exact": fraction_text(decimal_exact(angle._decimal(nominal))),
        "affine_coefficients_exact": [[fraction_text(v) for v in row] for row in coefficients],
        "rom_exact": [fraction_text(Fraction.from_float(v)) for v in angle.rom_interval(*KEY)],
        "source_nominal_angle_deg": nominal,
        "source_observability_threshold_exact": fraction_text(Fraction.from_float(angle.MIN_IN_PLANE_PROJECTION_RATIO)),
        "source_epsilon_exact": fraction_text(Fraction.from_float(angle.EPS)),
    }


def evaluate(inputs, timeout_ms):
    """Replayable mathematical checks, with no use of a numerical eigensolver."""
    require((inputs["joint"], inputs["movement"]) == KEY, "Only index MCP FE is implemented.")
    radius, bits = Fraction(inputs["radius_mm"]), int(inputs["bits"])
    require(radius > 0 and bits >= 32, "Positive radius and at least 32 arithmetic bits are required.")
    points = [[Fraction(v) for v in row] for row in inputs["points_exact"]]
    basis = [[Fraction(v) for v in row] for row in inputs["basis_exact"]]
    coefficients = [[Fraction(v) for v in row] for row in inputs["affine_coefficients_exact"]]
    intercept = Fraction(inputs["affine_intercept_exact"])
    rom = tuple(Fraction(v) for v in inputs["rom_exact"])
    require(len(points) == 21 and all(len(row) == 3 for row in points), "Invalid pose dimensions.")
    require(len(coefficients) == 21 and all(len(row) == 3 for row in coefficients), "Invalid affine dimensions.")
    require(rom[0] < rom[1], "Invalid ROM interval.")
    require(Fraction(inputs["source_observability_threshold_exact"]) == Fraction.from_float(angle.MIN_IN_PLANE_PROJECTION_RATIO),
            "Source observability threshold changed.")
    require(Fraction(inputs["source_epsilon_exact"]) == Fraction.from_float(angle.EPS),
            "Source geometric epsilon changed.")
    report = {"status": "NOT_CERTIFIED", "stage": "palm_normal", "inputs": inputs}
    try:
        normal, second_lower, palm_report = moving_normal(points, basis, radius, bits)
        report["palm_certificate"] = palm_report
        report["stage"] = "angle_geometry"
        angle_range, geometry = certify_geometry_and_angle(
            points, inputs["handedness"], normal, second_lower, radius, bits)
        report["geometry_certificate"] = geometry
        affine = affine_range(intercept, coefficients, radius, bits)
        residual = angle_range - affine
        allowance = max(abs(residual.lo), abs(residual.hi))
        report["affine_range_deg"] = interval_record(affine)
        report["real_residual_range_deg"] = interval_record(residual)
        report["certified_remainder_deg"] = fraction_text(allowance)
        report["certified_remainder_display_deg"] = Interval.point(allowance, bits=bits).to_float_bounds()[1]
        nominal_within = rom[0] <= intercept <= rom[1]
        direct_robust = ((angle_range.lo >= rom[0] and angle_range.hi <= rom[1]) if nominal_within
                         else (angle_range.hi < rom[0] or angle_range.lo > rom[1]))
        report["direct_angle_range_excludes_reversal"] = direct_robust
        report["stage"] = "outer_query"
        query = certified_outer_query(intercept, coefficients, radius, allowance, rom, bits, timeout_ms)
        report["outer_query"] = query
        report["status"] = ("CERTIFIED_LOCAL_ROM_ROBUSTNESS" if query["status"] == "UNSAT"
                            else "CERTIFIED_ANGLE_RANGE_ONLY" if direct_robust
                            else "REMAINDER_CERTIFIED_ROM_NOT_EXCLUDED")
        report["stage"] = "complete"
    except (NotCertified, ValueError, ZeroDivisionError) as error:
        report["failure_reason"] = str(error)
    return report


def current_hashes():
    return {name: file_hash(source_path(name)) for name in
            [Path(__file__).name, "Certified_interval_arithmetic.py", "Angle_calculation.py"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--radius-mm", default="0.25", help="Exact decimal local radius (default 0.25 mm).")
    parser.add_argument("--bits", type=int, default=96, help="Outward dyadic arithmetic precision.")
    parser.add_argument("--timeout-ms", type=int, default=10000)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/validation/remainder/certified_pilot")
    parser.add_argument("--replay", type=Path, help="Recheck an existing certificate using its saved exact basis and inputs.")
    args = parser.parse_args()
    if args.bits < 32 or args.timeout_ms <= 0:
        parser.error("Use at least 32 bits and a positive solver timeout.")
    before = current_hashes()
    if args.replay:
        saved = json.loads(args.replay.read_text())
        if saved["source_sha256"] != before:
            parser.error("A certificate source changed. Re-run the pilot rather than silently replaying different code.")
        result = evaluate(saved["result"]["inputs"], args.timeout_ms)
        # The SMT timeout is not a proof input. UNKNOWN may vary with resources.
        comparable = lambda r: {k: v for k, v in r.items() if k != "outer_query"}
        match = comparable(result) == comparable(saved["result"])
        if result.get("outer_query", {}).get("status") != saved["result"].get("outer_query", {}).get("status"):
            match = False
        print(f"Certificate replay: {'PASS' if match else 'MISMATCH'}")
        print(f"Outcome: {result['status']}")
        return 0 if match else 1
    try:
        radius = decimal_exact(args.radius_mm)
        if radius <= 0:
            parser.error("Radius must be positive.")
        inputs = make_inputs(radius, args.bits)
        result = evaluate(inputs, args.timeout_ms)
    except (NotCertified, ValueError, ZeroDivisionError) as error:
        result = {"status": "NOT_CERTIFIED", "failure_reason": str(error), "stage": "input_preparation"}
    if before != current_hashes():
        raise RuntimeError("A source file changed during the pilot.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output_dir / stamp
    output.mkdir(parents=True, exist_ok=False)
    certificate = {
        "version": VERSION, "created_utc": stamp, "source_sha256": before,
        "python_version": sys.version, "numpy_version": np.__version__, "z3_version": z3.get_version_string(),
        "scope": "One representative index-MCP FE case; mathematical real-valued angle model, not NumPy execution.",
        "domain": "All 21 independent Euclidean landmark balls; no segment constraints needed.",
        "result": result,
    }
    (output / "certificate.json").write_text(json.dumps(certificate, indent=2, allow_nan=False) + "\n")
    if "outer_query" in result:
        (output / "certified_outer_query.smt2").write_text(result["outer_query"]["smt2"])
    lines = ["CERTIFIED REMAINDER PILOT", f"Outcome: {result['status']}",
             "Case: representative frame 242499 / index MCP flexion-extension",
             f"Per-landmark Euclidean radius: {args.radius_mm} mm"]
    if "geometry_certificate" in result:
        lower, upper = result["geometry_certificate"]["angle_range_deg"]["display_bounds"]
        lines.append(f"Certified nonlinear angle enclosure: [{lower:.9f}, {upper:.9f}] degrees")
        lines.append("Configured ROM: [-40, 90] degrees")
        lines.append(f"Certified real residual allowance: {result['certified_remainder_display_deg']:.9f} degrees")
        lines.append(f"Z3 outer result with certified allowance: {result['outer_query']['status']}")
    if "failure_reason" in result:
        lines.append(f"Unresolved check: {result['failure_reason']}")
    lines += ["", "The palm normal varies throughout the certified landmark region.",
              "The certificate concerns the mathematical formulas, not floating-point SVD execution.",
              "No empirical remainder or random sampling was used in the certificate.",
              "Other poses, joints, radii and existing dataset categories are unchanged.",
              f"Results: {output.resolve()}"]
    (output / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if result["status"] == "CERTIFIED_LOCAL_ROM_ROBUSTNESS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
