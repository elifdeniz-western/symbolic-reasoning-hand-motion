"""Audit saved reassessment artifacts; replay every reported nonlinear witness."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from .run import ROOT,angle,nt,sha,read_store,write,VALIDATION_SEEDS,PAIRED_SEEDS

def check(d):
    protocol=json.loads((d/'protocol.json').read_text())
    for path,h in protocol['source_sha256'].items():
        assert sha(ROOT/path)==h,f'Source changed: {path}'
    for path,h in json.loads((d/'finish_source_hashes.json').read_text()).items():
        assert sha(ROOT/path)==h,path
    inputs={x['id']:x for x in json.loads((d/'component_inputs.json').read_text())}
    results=json.loads((d/'component_results.json').read_text())
    assert len(results)==len(inputs)==82
    for x in results:
        p=d/'components'/x['id']
        frozen=json.loads((p/'frozen_model.json').read_text())
        task=inputs[x['id']]
        assert x['frozen_sha256']==sha(p/'frozen_model.json')
        assert frozen['task']==task
        assert x['allowance']>=x['original_allowance']-1e-12
        assert abs(x['allowance']-(1.25*frozen['calibration_max']+.05))<1e-12
        assert frozen['calibration_sha256']==sha(p/'calibration.json')
        for i,seed in enumerate(VALIDATION_SEEDS,1):
            v=json.loads((p/f'validation_{i}.json').read_text())
            assert v['summary']['seed']==seed and v['summary']['fresh_random_samples']==4096
            assert v['summary']['allowance_tested_deg']==x['allowance']
            assert not v['summary']['known_audit_points_included']
            assert v['frozen_model_sha256']==x['frozen_sha256']
    poses=read_store(d/'poses.pkl')
    summary=json.loads((d/'summary.json').read_text())
    rows=summary['paired']
    props={p['id']:p for p in json.loads((d/'properties.json').read_text())}
    assert len(rows)==21 and {x['property']['id'] for x in rows}==set(props)
    replayed=0
    for x in rows:
        p=x['property']
        assert p==props[p['id']]
        if p['radius'] is None:
            assert x['updated_outer']=='NOT_RUN'
            witnesses=[x['baseline']['witness']] if x['baseline']['witness'] else []
        else:
            folder=d/'paired'/p['id']
            assert x['frozen_pair_sha256']==sha(folder/'frozen_pair.json')
            assert x['updated_allowance']>=x['original_allowance']-1e-10
            for i,seed in enumerate(PAIRED_SEEDS,1):
                v=json.loads((folder/f'validation_{i}.json').read_text())
                assert v['seed']==seed and v['fresh_samples']==4096
            if x['outcome']=='CONDITIONAL LOCAL ROBUSTNESS':
                assert x['updated_outer']=='UNSAT' and x['component_checks_supported'] and x['paired_checks_supported']
                assert x['conditional_exclusion_supported'] and not x['same_radius_witness']
                assert all(a['sufficient_conditions_pass'] for a in x['conditional_branch_clearance'])
            witnesses=x['witnesses']
        for w in witnesses:
            checked=nt.make_witness(poses['N'],poses[p['target']],p['target'],p['kind'],p['finger'],p['nominal']>p['threshold'],p['threshold'],np.array(w['neutral_delta']),np.array(w['target_delta']),'AUDIT_REPLAY',w['witness_radius_mm'])
            assert checked is not None
            assert abs(checked.exact_change_deg-w['exact_change_deg'])<1e-7
            replayed+=1
    wh=json.loads((d/'whole_hand/result.json').read_text())
    pa=poses['W']
    assert wh['radius']==.5 and wh['frozen_sha256']==sha(d/'whole_hand/frozen_whole_hand.json')
    for w in wh['witnesses']:
        delta=np.array(w['delta'])
        assert angle._valid_global(pa.pose.points,delta,w['radius'],1.)
        keys=angle._exact_violation_keys(pa.pose.points,'right',delta,list(pa.gradients))
        assert len(keys)==w['count'] and list(keys)==w['violations']
    if wh['conditional_upper_bound'] is not None:
        assert wh['component_checks_supported'] and all(r['supported'] for r in wh['conditional_branch_clearance'])
        assert wh['conditional_upper_bound']==wh['updated']['outer']['surrogate_upper']
        assert wh['witnesses'][0]['count']<=wh['conditional_upper_bound']
    receipt=dict(passed=True,components=len(results),properties=len(rows),paired_witness_replays=replayed,whole_hand_witness_replays=len(wh['witnesses']),
                 paired_outcomes=dict(Counter(x['outcome'] for x in rows)),original_sources_unchanged=True,
                 scope='Artifact integrity and original scalar-model witness replay, not formal certification or independent arithmetic implementation.')
    write(d/'audit_receipt.json',receipt)
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    a=p.parse_args()
    check(a.run)
