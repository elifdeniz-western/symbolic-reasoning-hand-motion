"""Fixed-radius reassessment. Original analysis modules are imported, never edited.

Stages: prepare, components, finish. Every run has its own directory.
This is empirical reassessment, not interval certification.
"""
from __future__ import annotations

import argparse
import copy
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import pickle
from types import SimpleNamespace

import numpy as np
from hand_kinematics import Angle_calculation as angle
from analyses.neutral_to_target import Neutral_target_activation_final as nt
from validation.remainder import Strengthened_remainder_pilot as pilot
from project_paths import ROOT

FOLDER = ROOT / 'results/validation/extensions'
CALIBRATION_SEED = 2026110901
VALIDATION_SEEDS = [2026110902, 2026110903, 2026110904]
PAIRED_SEEDS = [2026110912, 2026110913, 2026110914]
SOURCES = [Path(__file__), Path(angle.__file__), Path(nt.__file__),
           Path(pilot.__file__), Path(pilot.audit.__file__)]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def plain(x):
    if is_dataclass(x):
        return plain(asdict(x))
    if isinstance(x, dict):
        return {(':'.join(k) if isinstance(k, tuple) else str(k)): plain(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, np.generic):
        return plain(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, Path):
        return str(x)
    return x

def write(path, data):
    path=Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plain(data),indent=2,allow_nan=False)+'\n')

def store(path, data):
    with Path(path).open('wb') as f:
        pickle.dump(data,f)

def read_store(path):
    # Only load artifacts generated locally by this script.
    with Path(path).open('rb') as f:
        return pickle.load(f)

def settings():
    return dict(segment_tolerance_mm=angle.DEFAULT_SEGMENT_LENGTH_TOLERANCE_MM,
                fd_step_mm=angle.DEFAULT_FD_STEP_MM,
                safety_factor=angle.DEFAULT_REMAINDER_SAFETY_FACTOR,
                floor_deg=angle.DEFAULT_REMAINDER_FLOOR_DEG,
                samples=4096, starts=4, search_steps=24, proposals=32,
                exceedance_tolerance_deg=1e-7)

def analyze(code):
    if code!='W':
        return code,nt.analyze_pose(nt.POSES[code])
    points=np.asarray(angle.POSE_242499_2324['points']).copy()
    rows=angle.build_angle_rows(points,'right')
    nominal={(r.joint,r.movement):float(r.angle_deg) for r in rows if r.z3_eligible and r.angle_deg is not None}
    J=angle.numerical_angle_jacobian(points,'right',list(nominal),angle.DEFAULT_FD_STEP_MM)
    _,_,audit=angle.adaptive_local_remainder_analysis(points,'right',nominal,J,
        angle.DEFAULT_LANDMARK_RADIUS_MM, angle.DEFAULT_ADAPTIVE_SURROGATE_RADII_MM,
        angle.FULL_ANALYSIS_REMAINDER_STAGES,angle.DEFAULT_REMAINDER_SEEDS,
        angle.FULL_ANALYSIS_HELDOUT_REMAINDER_SAMPLES,angle.DEFAULT_HELDOUT_SEEDS,
        angle.DEFAULT_REMAINDER_SAFETY_FACTOR,angle.DEFAULT_REMAINDER_FLOOR_DEG,
        angle.DEFAULT_REMAINDER_STABILITY_REL,angle.DEFAULT_REMAINDER_STABILITY_ABS_DEG)
    return code,nt.PoseAnalysis(nt.Pose('W','Representative',242499,points),
                               {nt.key_text(k):v for k,v in nominal.items()},J,audit)

def baseline_target(job):
    directory,code=job
    directory=Path(directory)
    poses=read_store(directory/'poses.pkl')
    signed,excursion=nt.response_matrices(poses)
    summary,results=nt.verify_pose(poses['N'],poses[code],signed,excursion,code)
    store(directory/f'baseline_{code}.pkl',results)
    write(directory/f'baseline_{code}.json',dict(summary=summary,results=results))
    return code,[(r.property_kind,r.finger,r.local_radius_mm,r.outer_z3,nt.outcome_category(r)) for r in results]

def prepare(workers):
    d=FOLDER/'runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    d.mkdir(parents=True,exist_ok=False)
    protocol=dict(created_utc=datetime.now(timezone.utc).isoformat(),settings=settings(),
        calibration_seed=CALIBRATION_SEED,validation_seeds=VALIDATION_SEEDS,paired_seeds=PAIRED_SEEDS,
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in SOURCES},
        reference_seeds=list(angle.DEFAULT_REMAINDER_SEEDS)+list(angle.DEFAULT_HELDOUT_SEEDS),
        policy='Reconstruct original models first; freeze radii/nominals/Jacobians; strengthen component allowances with unchanged 1.25*max+0.05 rule. Freeze before three fresh validation searches. No enlargement or radius reduction after validation. Full-radius witnesses remain separate.',
        scope='Empirical whole-hand and paired reassessment, not mathematical certification. Published witness counts are not assumed reproduced.')
    write(d/'protocol.json',protocol)
    for p in SOURCES:
        dest=d/'source_snapshot'/p.relative_to(ROOT)
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(p.read_bytes())
    print('RUN',d,flush=True)
    poses={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(analyze,c) for c in ['W','N',*nt.FINGER_ORDER]]):
            code,pa=fut.result()
            poses[code]=pa
            print('POSE',code,'complete',flush=True)
    store(d/'poses.pkl',poses)
    write(d/'original_pose_models.json',poses)
    props=[]
    signed,excursion=nt.response_matrices(poses)
    for code in nt.FINGER_ORDER:
        i=nt.FINGER_ORDER.index(code)
        for kind,finger in [('TARGET_ACTIVATION',code)]+[('OFF_TARGET_COMOVEMENT',f) for f in nt.off_target_fingers(code)]:
            value=float(signed[i,i] if kind=='TARGET_ACTIVATION' else excursion[i,nt.FINGER_ORDER.index(finger)])
            radius=nt.common_stable_radius(poses['N'],poses[code],finger) if math.isfinite(value) else None
            props.append(dict(id=f'{code}__{kind}__{finger}',target=code,kind=kind,finger=finger,
                              nominal=value,threshold=5.,radius=radius))
    write(d/'properties.json',props)
    tasks={}
    def add(code,r,keys):
        pa=poses[code]
        entry=pa.remainder_audit['per_radius'][f'{r:g}']
        for key in keys:
            kt=nt.key_text(key)
            ident=f'{code}__r{r:g}__{key[0]}__{key[1]}'
            tasks[ident]=dict(id=ident,code=code,key=key,radius=r,points=pa.pose.points,
                nominal=pa.joint_angles[kt],gradient=pa.gradients[key],
                original_allowance=entry['encoded_remainder_bounds_deg'][kt],
                original_max=entry['final_observed_deg'][kt])
    wr=float(poses['W'].remainder_audit['common_stable_local_radius_mm'])
    if wr!=0.5:
        raise RuntimeError(f'Published whole-hand radius not reproduced: {wr}')
    add('W',wr,poses['W'].gradients)
    for p in props:
        if p['radius'] is not None:
            for code in ['N',p['target']]:
                add(code,p['radius'],nt.FLEXION_KEYS[p['finger']])
    write(d/'component_inputs.json',list(tasks.values()))
    print('PREPARED',len(props),'properties;',len(tasks),'distinct pose/radius/angle components',flush=True)
    with ProcessPoolExecutor(max_workers=min(workers,3)) as pool:
        for f in as_completed([pool.submit(baseline_target,(str(d),c)) for c in nt.FINGER_ORDER]):
            print('BASELINE',f.result(),flush=True)
    print('PREPARE COMPLETE',d,flush=True)

def component(job):
    directory,task=job
    directory=Path(directory)
    cfg=settings()
    out=directory/'components'/task['id']
    out.mkdir(parents=True,exist_ok=False)
    args=SimpleNamespace(starts=cfg['starts'],search_steps=cfg['search_steps'],proposals=cfg['proposals'],exceedance_tolerance_deg=cfg['exceedance_tolerance_deg'])
    data=dict(summary=dict(case_id=task['id'],handedness='right',radius_mm=task['radius']),
              input_points_mm=task['points'],frozen_gradient=task['gradient'],frozen_nominal_angle_deg=task['nominal'],validated_candidates={})
    # run_search extracts joint/movement from the final two identifier components.
    data['summary']['case_id']=task['code']+f"_r{task['radius']:g}__"+'__'.join(task['key'])
    cal=pilot.run_search(data,cfg,task['original_allowance'],CALIBRATION_SEED,cfg['samples'],args,False)
    write(out/'calibration.json',cal)
    maximum=max(task['original_max'],cal['summary']['max_ball_residual_deg'])
    bound=cfg['safety_factor']*maximum+cfg['floor_deg']
    frozen=dict(task=task,allowance=bound,calibration_max=maximum,calibration_sha256=sha(out/'calibration.json'),validation_seeds=VALIDATION_SEEDS)
    write(out/'frozen_model.json',frozen)
    frozen_hash=sha(out/'frozen_model.json')
    vals=[]
    for i,seed in enumerate(VALIDATION_SEEDS,1):
        v=pilot.run_search(data,cfg,bound,seed,cfg['samples'],args,False)
        v['frozen_model_sha256']=frozen_hash
        write(out/f'validation_{i}.json',v)
        vals.append(v['summary'])
    assert sha(out/'frozen_model.json')==frozen_hash
    # A component's ROM reversal is not a paired-score/whole-hand contradiction.
    # Only error and angle-validity checks gate its use as a component allowance.
    supported=cal['summary']['unobservable_or_nonfinite_evaluations']==0 and all(not v['ball_allowance_exceeded'] and not v['unobservable_or_nonfinite_evaluations'] for v in vals)
    result=dict(id=task['id'],code=task['code'],key=task['key'],radius=task['radius'],original_allowance=task['original_allowance'],allowance=bound,
                original_exceeded_ball=cal['summary']['max_ball_residual_deg']>task['original_allowance']+1e-7,
                original_exceeded_admissibly=cal['summary']['max_admissible_residual_deg']>task['original_allowance']+1e-7,
                supported=supported,calibration_summary=cal['summary'],validation_summaries=vals,frozen_sha256=frozen_hash)
    write(out/'result.json',result)
    return result

def components(d,workers):
    tasks=json.loads((d/'component_inputs.json').read_text())
    pending=[t for t in tasks if not (d/'components'/t['id']/'result.json').exists()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fs=[pool.submit(component,(str(d),t)) for t in pending]
        for i,f in enumerate(as_completed(fs),1):
            r=f.result()
            print('COMPONENT',i,'/',len(pending),r['id'],'supported',r['supported'],flush=True)
    results=[json.loads((d/'components'/t['id']/'result.json').read_text()) for t in tasks]
    write(d/'component_results.json',results)
    print('COMPONENTS COMPLETE',len(results),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['prepare','components','finish'])
    p.add_argument('--run-dir',type=Path)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.stage=='prepare':
        prepare(a.workers)
    elif a.stage=='components':
        components(a.run_dir,a.workers)
    else:
        from .finish import finish
        finish(a.run_dir,a.workers)

if __name__=='__main__':
    main()
