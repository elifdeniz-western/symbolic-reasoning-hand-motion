"""Recompute one historical positive record and compare its exact proof tree.

The checksum is verified against the saved index. Replay shares the numerical
implementation with proof generation; it is not an independent arithmetic check.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certification import constrained, refined, interval_engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case-id', required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Assertions must be enabled; do not use -O or -OO.')
    with (ROOT/'reproducibility/certification_outcomes.csv').open(newline='') as stream:
        rows = {r['case_id']: r for r in csv.DictReader(stream)}
    row = rows.get(args.case_id)
    if row is None or row['status'] != 'CERTIFIED':
        parser.error('Select a positive case from certification_outcomes.csv.')
    path = ROOT/row['certificate_file']
    if hashlib.sha256(path.read_bytes()).hexdigest() != row['certificate_sha256']:
        raise ValueError('Saved certificate checksum mismatch.')
    saved = json.loads(path.read_text())
    result = saved['result']
    engine = refined if row['proof_source'] == 'tightened_127' else constrained
    rebuilt = engine.evaluate(saved['inputs'], max_nodes=result['max_nodes'], bits=result['bits'])
    if rebuilt != result:
        raise ValueError('Exact nonlinear proof tree differs from the saved record.')
    retained = saved.get('retained_baseline')
    if retained:
        fresh = interval_engine.evaluate(retained['inputs'], 3000)
        if not fresh['status'].startswith('CERTIFIED'):
            raise ValueError('Retained interval certificate was not reproduced.')
        # The supplementary Z3 query can vary; compare the nonlinear evidence.
        for key in ('palm_certificate', 'shared_geometry_certificate',
                    'angle_certificate', 'direct_interval_certificate'):
            if fresh[key] != retained[key]:
                raise ValueError('Retained interval evidence differs: ' + key)
    elif rebuilt['status'] != 'CERTIFIED':
        raise ValueError('The regenerated tree is not positive.')
    print('PASS: saved checksum and exact nonlinear certificate replay agree.')
    print('Case: ' + args.case_id)


if __name__ == '__main__':
    main()
