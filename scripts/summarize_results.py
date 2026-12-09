"""Check saved outcomes and export the Table 13/14 and Figure 7 summaries.

This is a records audit, not a new certification run. Uses only Python's standard
library. Run from any directory; optional output directory must be new.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'reproducibility'


def read(name):
    with (DATA / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize():
    rows = read('instance_outcomes.csv')
    if len(rows) != 1530 or len({r['case_id'] for r in rows}) != 1530:
        raise ValueError('Expected 1530 unique pose-angle instances.')
    counts = Counter(r['outcome'] for r in rows)
    expected = dict(VALIDATED_REVERSAL=578, CERTIFIED_ROBUSTNESS=560,
                    CONDITIONAL_ROBUSTNESS=177, INCONCLUSIVE=176, UNOBSERVABLE=39)
    if dict(counts) != expected:
        raise ValueError(f'Outcome counts changed: {counts}')
    certs = read('certification_outcomes.csv')
    instances = {r['case_id']: r for r in rows}
    if len(certs) != 737 or len({r['case_id'] for r in certs}) != 737:
        raise ValueError('Expected 737 distinct certification tasks.')
    for row in certs:
        instance = instances[row['case_id']]
        if float(row['radius_mm']) != float(instance['selected_radius_mm']):
            raise ValueError('Radius mismatch: ' + row['case_id'])
        wanted = 'CERTIFIED_ROBUSTNESS' if row['status'] == 'CERTIFIED' else 'CONDITIONAL_ROBUSTNESS'
        if instance['outcome'] != wanted:
            raise ValueError('Outcome mismatch: ' + row['case_id'])
        if row['certificate_file']:
            path = ROOT / row['certificate_file']
            if hashlib.sha256(path.read_bytes()).hexdigest() != row['certificate_sha256']:
                raise ValueError('Certificate checksum mismatch: ' + row['case_id'])
    stages = read('stage_outcomes.csv')
    stage_counts = Counter(r['stage'] for r in stages if r['status'] == 'CERTIFIED')
    if dict(stage_counts) != dict(baseline_31=497, subdivision_127=16,
                                  subdivision_511_pilot=4, tightened_127=62):
        raise ValueError('Stage counts changed.')
    union = {r['case_id'] for r in stages if r['status'] == 'CERTIFIED'}
    if union != {r['case_id'] for r in certs if r['status'] == 'CERTIFIED'}:
        raise ValueError('Stage union differs from the final certificate set.')
    observable = [r for r in rows if r['outcome'] != 'UNOBSERVABLE']
    table13 = []
    for nominal in ('WITHIN ROM', 'OUTSIDE ROM'):
        group = [r for r in observable if r['nominal_status'] == nominal]
        values = Counter(r['outcome'] for r in group)
        table13.append(dict(nominal_status=nominal, total=len(group), **{k: values[k] for k in expected if k != 'UNOBSERVABLE'}))
    table14 = []
    for outcome in ('VALIDATED_REVERSAL', 'CERTIFIED_ROBUSTNESS', 'CONDITIONAL_ROBUSTNESS', 'INCONCLUSIVE'):
        scopes = ('complete_2_mm', 'below_2_mm') if 'ROBUSTNESS' in outcome else ('all',)
        for scope in scopes:
            n = sum(r['outcome'] == outcome and (scope == 'all' or
                    (float(r['selected_radius_mm']) == 2 if scope == 'complete_2_mm' else float(r['selected_radius_mm']) < 2)) for r in observable)
            table14.append(dict(outcome=outcome, scope=scope, count=n, percentage=round(100*n/1491, 1)))
    table14.append(dict(outcome='SOLVER_UNKNOWN', scope='all', count=0, percentage=0.0))
    figure7 = []
    for nominal in ('WITHIN ROM', 'OUTSIDE ROM'):
        for distance in ('<2', '2-5', '5-10', '>=10'):
            group = [r for r in observable if r['nominal_status'] == nominal and r['boundary_bin'] == distance]
            values = Counter(r['outcome'] for r in group)
            figure7.append(dict(nominal_status=nominal, boundary_distance_deg=distance, total=len(group), **{k: values[k] for k in expected if k != 'UNOBSERVABLE'}))
    return table13, table14, figure7


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    tables = summarize()
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        for name, rows in zip(('table13.csv', 'table14.csv', 'figure7.csv'), tables):
            write(args.output_dir/name, rows)
    print('Observable instances: 1491 (39 additional instances are unobservable)')
    print('Validated reversals: 578; certified: 560; conditional: 177; inconclusive: 176')
    print('Certificate stages: 497 baseline + 63 unique additions = 560')
    print('PASS: saved outcomes, stage union, radii and 560 certificate checksums agree.')
    print(json.dumps({'table13': tables[0], 'table14': tables[1]}, indent=2))


if __name__ == '__main__':
    main()
