"""Constrained, dependency-preserving interval proof search.

Proofs concern the exact-real angle definitions, not bitwise floating-point
execution. An exactly orthogonal proper basis is used only as a coordinate
change. The palm normal remains variable. A successful tree covers the entire
original ball/edge-constrained region; subdivision never reduces that radius.
"""
from fractions import Fraction as F
from functools import lru_cache

from hand_kinematics import Angle_calculation as angle
from validation.remainder import Certified_remainder_pilot as pilot
from validation.remainder.Certified_interval_arithmetic import Interval
from certification.interval_engine import atan2_general_degrees, segment_indices
from .affine import Affine, EmptyDomain, Symbols, intersect

VERSION = "constrained-affine-moving-normal-v1"
PALM = (0, 5, 9, 13, 17)
dot, cross = pilot.dot, pilot.cross
record, require = pilot.interval_record, pilot.require
EDGES = tuple((a, b) for _, a, b in angle.GEOMETRY_SEGMENTS)


def determinant(q):
    return dot(q[0], cross(q[1], q[2]))


def proper_basis(q):
    q = tuple(tuple(F(v) for v in row) for row in q)
    pilot.check_basis(q)
    if determinant(q) == -1:
        q = tuple((row[0], row[1], -row[2]) for row in q)
    require(determinant(q) == 1, "Reference basis is not a proper orthogonal matrix.")
    return q


def square_norm(v):
    return sum(x.square() for x in v)


def min_square(interval):
    return interval.square().lo


class Context:
    def __init__(self, inputs, bits=80):
        self.inputs, self.bits = inputs, bits
        self.I = lambda x: Interval.point(x, bits=bits)
        self.r = F(inputs["radius_mm"])
        self.tau = F(inputs["edge_tolerance_mm"])
        self.eps = F(inputs["geometric_epsilon_exact"])
        self.threshold = F(inputs["observability_threshold_exact"])
        require(self.r > 0 and self.tau >= 0 and bits >= 32, "Invalid precision or uncertainty settings.")
        require(self.eps == F.from_float(angle.EPS), "Geometric epsilon changed.")
        require(self.threshold == F.from_float(angle.MIN_IN_PLANE_PROJECTION_RATIO), "Observability threshold changed.")
        self.points = tuple(tuple(F(x) for x in p) for p in inputs["points_exact"])
        require(len(self.points) == 21 and all(len(p) == 3 for p in self.points), "Invalid landmarks.")
        self.q = proper_basis(inputs["basis_exact"])
        # Translate by the *fixed nominal* wrist, then rotate. Perturbations
        # are not wrist-relative and retain their independent ball bounds.
        self.p = tuple(tuple(sum((p[k] - self.points[0][k]) * self.q[k][j]
                                  for k in range(3)) for j in range(3)) for p in self.points)
        self.key = (inputs["joint"], inputs["movement"])
        self.parent, self.child, self.projected = segment_indices(self.key)
        self.handedness = inputs["handedness"]
        require(self.handedness in ("left", "right"), "Invalid handedness.")
        self.rom = tuple(F(x) for x in inputs["rom_exact"])
        self.within = inputs["nominal_status"] == "WITHIN ROM"
        require(inputs["nominal_status"] in ("WITHIN ROM", "OUTSIDE ROM"), "Unobservable nominal angle.")
        self.lengths = {}
        for a, b in EDGES:
            exact = self.I(sum((self.points[b][j] - self.points[a][j]) ** 2 for j in range(3))).sqrt()
            # The original edge constraints use stored binary64 nominal lengths.
            # Hull with exact-real lengths conservatively covers both conventions.
            stored = self.I(F(inputs["edge_nominal_lengths_exact"][f"{a},{b}"]))
            nominal = Interval(min(exact.lo, stored.lo), max(exact.hi, stored.hi), bits=bits)
            allowed = Interval(max(0, nominal.lo - self.tau), nominal.hi + self.tau, bits=bits)
            self.lengths[a, b] = allowed
        self.covariance_global, self.d_global, self.a_global = self.global_covariance()
        involved = sorted(set(PALM + self.parent + self.child))
        self.split_indices = tuple(3 * i + j for i in involved for j in range(3))
        gradient = inputs.get("affine_coefficients_exact")
        self.weights = [1.0] * 63
        if gradient is not None:
            rotated = [abs(float(sum(F(gradient[i][k]) * self.q[k][j] for k in range(3))))
                       for i in range(21) for j in range(3)]
            scale = max(rotated) or 1.0
            self.weights = [0.15 + v / scale for v in rotated]

    def global_covariance(self):
        centre = [sum(self.p[i][j] for i in PALM) / 5 for j in range(3)]
        rows = [[self.p[i][j] - centre[j] for j in range(3)] for i in PALM]
        cov, nominal = [[None] * 3 for _ in range(3)], [[None] * 3 for _ in range(3)]
        for j in range(3):
            for k in range(j, 3):
                value = sum(p[j] * p[k] for p in rows)
                nominal[j][k] = nominal[k][j] = value
                if j == k:
                    width = 2 * self.r * sum(abs(p[j]) for p in rows)
                    bound = Interval(value - width, value + width + 5 * self.r ** 2, bits=self.bits)
                else:
                    width = (self.r * sum(self.I(p[j] ** 2 + p[k] ** 2).sqrt() for p in rows)).hi + 5 * self.r ** 2 / 2
                    bound = Interval(value - width, value + width, bits=self.bits)
                cov[j][k] = cov[k][j] = bound
        discriminant = self.I((nominal[1][1] - nominal[2][2]) ** 2 + 4 * nominal[1][2] ** 2).sqrt()
        eig = (nominal[1][1] + nominal[2][2] - discriminant.hi) / 2
        # Singular-value perturbation of centered landmark coordinates:
        # ||H E||_2 <= ||E||_F <= sqrt(5)*r.
        perturb = self.I(5 * self.r ** 2).sqrt().hi
        sigma = self.I(max(0, eig)).sqrt().lo
        d_lower = max(0, sigma - perturb) ** 2
        a_upper = (self.I(nominal[0][0]).sqrt().hi + perturb) ** 2
        return cov, d_lower, a_upper

    def root(self):
        return [Interval(-self.r, self.r, bits=self.bits) for _ in range(63)]

    def contract(self, box):
        box = list(box)
        for _ in range(2):
            for i in range(21):
                terms = [min_square(box[3 * i + j]) for j in range(3)]
                if sum(terms) > self.r ** 2:
                    raise EmptyDomain("Landmark ball excludes this box.")
                for j in range(3):
                    cap = self.I(self.r ** 2 - sum(terms) + terms[j]).sqrt().hi
                    box[3 * i + j] = intersect(box[3 * i + j], Interval(-cap, cap, bits=self.bits))
            for (a, b), allowed in self.lengths.items():
                delta = [self.p[b][j] - self.p[a][j] for j in range(3)]
                edge = [delta[j] + box[3 * b + j] - box[3 * a + j] for j in range(3)]
                intersect(square_norm(edge), allowed.square())
                terms = [min_square(v) for v in edge]
                for j in range(3):
                    remaining = allowed.hi ** 2 - sum(terms) + terms[j]
                    if remaining < 0:
                        raise EmptyDomain("Edge upper length excludes this box.")
                    cap = self.I(remaining).sqrt().hi
                    span = Interval(-cap, cap, bits=self.bits)
                    box[3 * b + j] = intersect(box[3 * b + j], box[3 * a + j] - delta[j] + span)
                    box[3 * a + j] = intersect(box[3 * a + j], box[3 * b + j] + delta[j] + span)
        return box

    def forms(self, box):
        return [[Affine(self.p[i][j] + box[3 * i + j].midpoint,
                        {3 * i + j: box[3 * i + j].radius}, bits=self.bits)
                 for j in range(3)] for i in range(21)]

    def normal(self, points, symbols):
        centre = [sum(points[i][j] for i in PALM) / 5 for j in range(3)]
        centered = [[points[i][j] - centre[j] for j in range(3)] for i in PALM]
        cov = [[None] * 3 for _ in range(3)]
        for j in range(3):
            for k in range(j, 3):
                expression = sum(row[j] * row[k] for row in centered)
                cov[j][k] = cov[k][j] = intersect(expression.bound, self.covariance_global[j][k])
        d11, d22, d12 = cov[1][1], cov[2][2], cov[1][2]
        discriminant = ((d11 - d22).square() + 4 * d12.square()).sqrt().hi
        d_lower = max(self.d_global, (d11.lo + d22.lo - discriminant) / 2)
        a_upper = min(self.a_global, cov[0][0].hi)
        gap = d_lower - a_upper
        require(gap > 0, "Smallest palm eigenvalue is not isolated.")
        require(d_lower > self.eps ** 2, "Palm noncollinearity is not certified.")
        beta = (cov[0][1].square() + cov[0][2].square()).sqrt().hi
        eta = beta / gap
        w = [Interval(-eta, eta, bits=self.bits) for _ in range(2)]
        eigenvalue = Interval(0, a_upper, bits=self.bits)
        denom = [d11 - eigenvalue, d22 - eigenvalue]
        require(all(v.lo > 0 for v in denom), "Normal direction denominator is not positive.")
        for _ in range(6):
            w[0] = intersect(w[0], (-cov[0][1] - d12 * w[1]) / denom[0])
            w[1] = intersect(w[1], (-cov[0][2] - d12 * w[0]) / denom[1])
        n = [Affine(1, bits=self.bits), symbols.enclosure(w[0]), symbols.enclosure(w[1])]
        details = {"eigenvalue_gap_lower": str(gap), "second_eigenvalue_lower": str(d_lower),
                   "normal_direction": [record(self.I(1))] + [record(v) for v in w]}
        return n, details

    def segment(self, points, pair):
        a, b = pair
        return [points[b][j] - points[a][j] for j in range(3)]

    def length_squared(self, vector, pair):
        result = square_norm(vector)
        if pair in self.lengths:
            result = result.cap(self.lengths[pair].square())
        return result

    def leaf(self, box):
        report = {}
        try:
            box = self.contract(box)
            points, symbols = self.forms(box), Symbols(self.bits)
            n, report["palm"] = self.normal(points, symbols)
            n2 = square_norm(n)
            seg = lambda pair: self.segment(points, pair)
            preferred = cross(seg((0, 17)), seg((0, 5)))
            if self.handedness == "right":
                preferred = [-x for x in preferred]
            require(dot(n, preferred).bound.lo > 0, "Handed normal orientation is not certified.")
            require(square_norm(preferred).bound.lo > self.eps ** 2, "Preferred normal is degenerate.")
            # All source normalization guards, including descriptive quantities
            # calculated before the selected angle, remain strictly positive.
            for pair, length in self.lengths.items():
                require(length.lo > self.eps / self.threshold, "Edge normalization is not certified.")
            for pair in ((0, 5), (0, 9), (0, 13), (0, 17), (1, 2)):
                h2 = square_norm(cross(seg(pair), n)).bound
                require(h2.lo > (self.eps / self.threshold) ** 2 * n2.bound.hi,
                        "Descriptive palm projection is not certified.")
            u, v = seg(self.parent), seg(self.child)
            u2, v2 = self.length_squared(u, self.parent), self.length_squared(v, self.child)
            h = cross(u, n)
            h2 = square_norm(h)
            parent_ratio_lower = h2.bound.lo / (u2.bound.hi * n2.bound.hi)
            require(parent_ratio_lower >= self.threshold ** 2, "Parent observability is not certified.")
            require(h2.bound.lo > self.eps ** 2 * n2.bound.hi, "Parent projection could vanish.")
            if self.key[1] == "aa":
                child_h2 = square_norm(cross(v, n))
                child_ratio_lower = child_h2.bound.lo / (v2.bound.hi * n2.bound.hi)
                require(child_h2.bound.lo > self.eps ** 2 * n2.bound.hi, "Child projection could vanish.")
            else:
                forbidden = dot(v, h).square().bound
                denominator_lower = v2.bound.lo * h2.bound.lo
                require(denominator_lower > 0, "Child hinge-plane denominator could vanish.")
                child_ratio_lower = 1 - forbidden.hi / denominator_lower
                require(child_ratio_lower * v2.bound.lo > self.eps ** 2, "Child projection could vanish.")
            require(child_ratio_lower >= self.threshold ** 2, "Child observability is not certified.")
            uv = dot(u, v)
            if self.key[1] == "aa":
                sine = symbols.sqrt(n2) * dot(n, cross(u, v))
                cosine = n2 * uv - dot(u, n) * dot(v, n)
                formula = "atan2(norm(n)*n.(u x v), (n.n)*(u.v)-(u.n)*(v.n))"
            elif self.projected:
                sine = symbols.sqrt(h2) * dot(n, v)
                cosine = n2 * uv - dot(u, n) * dot(v, n)
                formula = "atan2(norm(u x n)*(n.v), (n.n)*(u.v)-(u.n)*(v.n))"
            else:
                sine = dot(h, cross(u, v))
                cosine = symbols.sqrt(h2) * uv
                formula = "atan2((u x n).(u x v), norm(u x n)*(u.v))"
            enclosure, branch = atan2_general_degrees(sine.bound, cosine.bound)
            if self.key[1] == "aa" and self.handedness == "left":
                enclosure = -enclosure
            lower, upper = self.rom
            safe = ((enclosure.lo >= lower and enclosure.hi <= upper) if self.within
                    else (enclosure.hi < lower or enclosure.lo > upper))
            report.update({"angle_range_deg": record(enclosure), "branch": branch, "formula": formula,
                           "parent_ratio_squared_lower": str(parent_ratio_lower),
                           "child_ratio_squared_lower": str(child_ratio_lower),
                           "sine": record(sine.bound), "cosine": record(cosine.bound)})
            report["status"] = "SAFE" if safe else "UNRESOLVED"
            if not safe:
                report["reason"] = "Angle enclosure does not exclude a classification reversal."
        except EmptyDomain as error:
            report.update(status="INFEASIBLE", reason=str(error))
        except (pilot.NotCertified, ZeroDivisionError, ValueError) as error:
            report.update(status="UNRESOLVED", reason=str(error))
        return box, report

    def split_coordinate(self, box, reason):
        indices = self.split_indices
        if "palm" in reason.lower() or "normal" in reason.lower():
            indices = tuple(3 * i + j for i in PALM for j in range(3))
        # Float values choose a split only; exact midpoints and child coverage
        # determine the proof. Width reduction prevents repeatedly choosing an
        # already narrow high-sensitivity coordinate.
        return max(indices, key=lambda k: (float(box[k].hi - box[k].lo) * self.weights[k], -k))


def evaluate(inputs, *, max_nodes=15, bits=80):
    require(max_nodes >= 1, "At least one node is required.")
    context = Context(inputs, bits)
    pending = [("", context.root())]
    nodes, safe, infeasible = [], 0, 0
    while pending and len(nodes) < max_nodes:
        address, box = pending.pop()
        contracted, report = context.leaf(box)
        item = {"address": address, **report}
        if report["status"] == "SAFE":
            safe += 1
        elif report["status"] == "INFEASIBLE":
            infeasible += 1
        elif len(nodes) + len(pending) + 3 <= max_nodes:
            k = context.split_coordinate(contracted, report["reason"])
            middle = contracted[k].midpoint
            left, right = list(contracted), list(contracted)
            left[k] = Interval(contracted[k].lo, middle, bits=bits)
            right[k] = Interval(middle, contracted[k].hi, bits=bits)
            item.update(status="SPLIT", coordinate=k, midpoint=str(middle))
            pending.extend(((address + "1", right), (address + "0", left)))
        nodes.append(item)
    unresolved = sum(n["status"] == "UNRESOLVED" for n in nodes) + len(pending)
    certified = unresolved == 0 and safe > 0
    return {"status": "CERTIFIED" if certified else "UNRESOLVED", "version": VERSION,
            "bits": bits, "max_nodes": max_nodes, "nodes_visited": len(nodes),
            "safe_leaves": safe, "infeasible_leaves": infeasible, "unresolved_leaves": unresolved,
            "nodes": nodes}
