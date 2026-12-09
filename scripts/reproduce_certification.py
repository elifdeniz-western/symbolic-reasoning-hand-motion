"""Re-run the frozen certification stages at their original radii and budgets.

Select one case for a short check, or --all for a complete stage. The cohort and
511-node pilot are frozen before this run; failures are never silently removed.
Results are compared with the saved stage outcomes, not forced to match them.
"""
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certification import constrained, refined, interval_engine

DATA = ROOT/'reproducibility'
STAGES = {'baseline_31': (constrained, 31), 'subdivision_127': (constrained, 127),
          'subdivision_511_pilot': (constrained, 511), 'tightened_127': (refined, 127)}


def calculate(job):
    stage, inputs, expected, output = job
    engine, budget = STAGES[stage]
    result = engine.evaluate(inputs, max_nodes=budget, bits=80)
    status = 'CERTIFIED' if result['status'] == 'CERTIFIED' else 'UNRESOLVED'
    fallback = None
    if stage == 'baseline_31' and status == 'UNRESOLVED' and expected['prior_interval_certified'] == 'True':
        fallback = interval_engine.evaluate(inputs, 3000)
        if fallback['status'].startswith('CERTIFIED'):
            status = 'CERTIFIED'
    path = Path(output)/(inputs['case_id']+'.json')
    path.write_text(json.dumps(dict(stage=stage, inputs=inputs, result=result,
                                   retained_interval=fallback, status=status), indent=2)+'\n')
    return dict(case_id=inputs['case_id'], status=status, expected_status=expected['status'],
                matches_expected=status == expected['status'], nodes=result['nodes_visited'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=STAGES, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--case-id')
    group.add_argument('--all', action='store_true')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if not __debug__:
        parser.error('Do not run with -O or -OO; assertions must be enabled.')
    with (DATA/'stage_outcomes.csv').open(newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['stage'] == args.stage]
    if args.case_id:
        rows = [r for r in rows if r['case_id'] == args.case_id]
    if not rows:
        parser.error('The selected case is not in the frozen cohort for this stage.')
    inputs = {r['case_id']: r for r in json.loads((ROOT/'data/reference/rom_inputs.json').read_text())}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    jobs = [(args.stage, inputs[r['case_id']], r, str(args.output_dir)) for r in rows]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(calculate, jobs):
            results.append(result)
            print(f"{len(results)}/{len(rows)} {result['case_id']}: {result['status']} (expected {result['expected_status']})", flush=True)
    summary = dict(stage=args.stage, attempted=len(results),
                   certified=sum(r['status'] == 'CERTIFIED' for r in results),
                   mismatches=[r['case_id'] for r in results if not r['matches_expected']],
                   results=results)
    (args.output_dir/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    if summary['mismatches']:
        raise SystemExit('FAIL: one or more outcomes differ; inspect summary.json.')
    print(f"PASS: {len(results)} regenerated outcomes match the saved stage.")


if __name__ == '__main__':
    main()
