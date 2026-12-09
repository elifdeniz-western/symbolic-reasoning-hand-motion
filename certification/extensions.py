"""Fail-closed exact-real proof search using the existing angle enclosures.

No empirical remainder is used. Each Context encloses the original nonlinear
angle, including its moving palm frame and observability guards. Paired trees
cover the Cartesian product of the two ball/edge regions. Whole-hand trees
use one shared perturbation box. Every terminal cell must prove the requested
property or be geometrically infeasible. Exhausted budgets are not proofs.
"""
from fractions import Fraction as F
from .ball_bounds import Context
from validation.remainder.Certified_interval_arithmetic import Interval
from validation.remainder.Certified_remainder_pilot import interval_record

VERSION = 'extension-direct-nonlinear-ball-support-v2'


def unpack(record, bits=80):
    return Interval(F(record['lower_exact']), F(record['upper_exact']), bits=bits)


def abs_interval(x):
    return Interval(0 if x.lo <= 0 <= x.hi else min(abs(x.lo), abs(x.hi)),
                    max(abs(x.lo), abs(x.hi)), bits=x.bits)


def circular_interval(x):
    """Enclose principal circular differences without silently crossing a cut.

    At +/-180 both endpoint conventions are enclosed. If a cut is crossed,
    the full principal interval is returned. This loses sharpness, not safety.
    """
    k = (x.midpoint + 180) // 360
    y = x - 360*k
    if y.lo > -180 and y.hi < 180:
        return y
    return Interval(-180, 180, bits=x.bits)


def paired_score(neutral, target, kind):
    changes = [circular_interval(t-n) for n, t in zip(neutral, target)]
    terms = changes if kind == 'TARGET_ACTIVATION' else [abs_interval(x) for x in changes]
    return sum(terms), changes


class Problem:
    def __init__(self, task, bits=80):
        self.task, self.bits = task, bits
        self.contexts = [[Context(x, bits) for x in group] for group in task['inputs']]
        for group in self.contexts:
            assert group and all(c.q == group[0].q and c.points == group[0].points
                                 and c.r == group[0].r for c in group)
        self.cached = {}
        self.global_safe = {}
        self.first_leaf = True

    def root(self):
        return [group[0].root() for group in self.contexts]

    def leaf(self, boxes):
        reports, ranges, contracted = [], [], []
        for gi, group in enumerate(self.contexts):
            group_reports, group_ranges = [], []
            box = boxes[gi]
            for ki, c in enumerate(group):
                if (gi,ki) in self.global_safe:
                    # A root ROM enclosure remains valid on every child.
                    r = dict(self.global_safe[gi,ki], enclosure_scope='original_root_region')
                else:
                    cache_key = (gi, ki, tuple((x.lo, x.hi) for x in box))
                    if cache_key not in self.cached:
                        self.cached[cache_key] = c.leaf(box)
                    box, r = self.cached[cache_key]
                    if self.first_leaf and self.task['kind']=='WHOLE_HAND' and r['status']=='SAFE' and c.within:
                        self.global_safe[gi,ki] = r
                group_reports.append(r)
                if r['status'] == 'INFEASIBLE':
                    return boxes, dict(status='INFEASIBLE', group=gi, joint=ki, report=r)
                group_ranges.append(unpack(r['angle_range_deg'], self.bits)
                                    if 'angle_range_deg' in r else None)
            reports.append(group_reports)
            ranges.append(group_ranges)
            contracted.append(box)
        validity = all(x is not None for g in ranges for x in g)
        self.first_leaf = False
        report = dict(status='UNRESOLVED', angle_reports=reports, all_angles_valid=validity)
        if self.task['kind'] == 'WHOLE_HAND':
            safe = [x is not None and x.lo >= c.rom[0] and x.hi <= c.rom[1]
                    for c, x in zip(self.contexts[0], ranges[0])]
            possible = len(safe)-sum(safe)
            report.update(potential_violations=possible, within_rom=safe)
            if validity and possible <= self.task['upper_bound']:
                report['status'] = 'SAFE'
        elif validity:
            score, differences = paired_score(ranges[0], ranges[1], self.task['property']['kind'])
            threshold = F(str(self.task['property']['threshold']))
            nominal_state = self.task['property']['nominal'] > self.task['property']['threshold']
            safe = score.lo > threshold if nominal_state else score.hi <= threshold
            report.update(score=interval_record(score), differences=[interval_record(x) for x in differences])
            if safe:
                report['status'] = 'SAFE'
        return contracted, report

    def split(self, boxes, report):
        # Floating-point weights select a split only. Coverage uses exact
        # midpoints and inclusive children, independently of these heuristics.
        candidates = []
        for gi, group in enumerate(self.contexts):
            weights = [0.0]*63
            relevant = list(range(len(group)))
            if self.task['kind']=='WHOLE_HAND' and report.get('all_angles_valid'):
                uncertain = [ki for ki in relevant if not report['within_rom'][ki]]
                def difficulty(ki):
                    x=unpack(report['angle_reports'][gi][ki]['angle_range_deg'])
                    lo,hi=group[ki].rom
                    return float((max(F(0),lo-x.lo)+max(F(0),x.hi-hi))/(x.hi-x.lo))
                # Focus on the few almost-safe angles needed to meet the bound,
                # rather than repeatedly splitting genuinely reversible ones.
                relevant = sorted(uncertain,key=difficulty)[:max(1,len(uncertain)-self.task['upper_bound'])]
            for ki, c in enumerate(group):
                if ki not in relevant:
                    continue
                for k in c.split_indices:
                    weights[k] += c.weights[k]
            for k, weight in enumerate(weights):
                candidates.append((float(boxes[gi][k].hi-boxes[gi][k].lo)*weight, -gi, -k))
        _, gi, k = max(candidates)
        return -gi, -k


def evaluate(task, max_nodes=31, bits=80):
    assert max_nodes >= 1
    p = Problem(task, bits)
    pending = [('', p.root())]
    nodes = []
    while pending:
        address, boxes = pending.pop()
        boxes, report = p.leaf(boxes)
        item = dict(address=address, **report)
        if report['status']=='UNRESOLVED' and len(nodes)+len(pending)+3 <= max_nodes:
            gi, k = p.split(boxes, report)
            middle = boxes[gi][k].midpoint
            left, right = [list(b) for b in boxes], [list(b) for b in boxes]
            left[gi][k] = Interval(boxes[gi][k].lo, middle, bits=bits)
            right[gi][k] = Interval(middle, boxes[gi][k].hi, bits=bits)
            item.update(status='SPLIT', group=gi, coordinate=k, midpoint=str(middle))
            pending.extend([(address+'1', right), (address+'0', left)])
        nodes.append(item)
    assert len(nodes) <= max_nodes
    unresolved = sum(x['status']=='UNRESOLVED' for x in nodes)
    safe = sum(x['status']=='SAFE' for x in nodes)
    # A weaker whole-hand upper bound can be certified even if the requested
    # bound fails, provided every nonempty leaf proves all angle guards.
    upper = None
    if task['kind']=='WHOLE_HAND':
        leaves = [x for x in nodes if x['status'] not in ('SPLIT','INFEASIBLE')]
        if leaves and all(x['all_angles_valid'] for x in leaves):
            upper = max(x['potential_violations'] for x in leaves)
    return dict(version=VERSION, status='CERTIFIED' if unresolved==0 and safe else 'UNRESOLVED',
                max_nodes=max_nodes, bits=bits, nodes_visited=len(nodes), safe_leaves=safe,
                unresolved_leaves=unresolved, certified_whole_hand_upper=upper, nodes=nodes)
