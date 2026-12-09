"""Fixed-radius extension queries and independent paired-score checks."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from .run import (angle,nt,pilot,settings,write,sha,read_store,PAIRED_SEEDS,ROOT)

def component_id(code,r,key):
    return f'{code}__r{r:g}__{key[0]}__{key[1]}'

def normalized_category(result):
    c=nt.outcome_category(result)
    return 'CONDITIONAL LOCAL ROBUSTNESS' if c=='LOCAL ROBUSTNESS UNDER EMPIRICAL REMAINDER MODEL' else c

def branch_conditions(n,t,p,comps):
    """Sufficient branch clearances conditional on the component allowances.

    Ball support bounds the affine angle/change. An enclosing interval strictly
    inside (-180,180) avoids wraps, provided the empirical component bounds
    actually hold. This is not an unconditional nonlinear branch certificate.
    """
    rows=[]
    for k in nt.FLEXION_KEYS[p['finger']]:
        widths=[]
        centers=[]
        safe=True
        for code,pa in [('N',n),(p['target'],t)]:
            allowance=comps[component_id(code,p['radius'],k)]['allowance']
            width=angle.exact_ball_affine_swing_bound(pa.gradients[k],p['radius'])+allowance
            center=pa.joint_angles[nt.key_text(k)]
            safe &= center-width>-180+1e-7 and center+width<180-1e-7
            widths.append(width)
            centers.append(center)
        diff=centers[1]-centers[0]
        width=sum(widths)
        safe &= diff-width>-180+1e-7 and diff+width<180-1e-7
        rows.append(dict(key=k,ordinary_difference=diff,enclosing_half_width=width,
                         sufficient_conditions_pass=bool(safe)))
    return rows

class PairedCheck:
    """Empirical score/branch/validity checks; preserve exact candidate arrays."""
    def __init__(self,n,t,prop,bound):
        self.n,self.t,self.p,self.bound=n,t,prop,bound
        self.keys=nt.FLEXION_KEYS[prop['finger']]
        self.r=float(prop['radius'])
        self.count=0
        self.invalid=0
        self.admissible_invalid=0
        self.branch=0
        self.admissible_branch=0
        self.maximum=0.
        self.maximum_admissible=0.
        self.worst=None
        self.witness=None
        self.witness_score=-math.inf
        self.helpers=[pilot.audit.ResidualSearch(pa.pose.points,'right',self.keys[0],pa.joint_angles[nt.key_text(self.keys[0])],pa.gradients[self.keys[0]],self.r,bound,1.,1e-7) for pa in [n,t]]
    def repair(self,d):
        return np.concatenate([h.contract_to_geometry(d[:,21*i:21*(i+1)]) for i,h in enumerate(self.helpers)],axis=1)
    def evaluate(self,d):
        actual=[]
        aff=[]
        branch=np.zeros(len(d),bool)
        valid=np.ones(len(d),bool)
        for i,pa in enumerate([self.n,self.t]):
            di=d[:,21*i:21*(i+1)]
            raw=angle._verified_angles_batch(pa.pose.points[None]+di,'right')
            av=np.stack([raw[k] for k in self.keys],axis=1)
            fv=np.stack([pa.joint_angles[nt.key_text(k)]+np.einsum('nij,ij->n',di,pa.gradients[k]) for k in self.keys],axis=1)
            # The component audit uses circular residuals: a wrap between an
            # angle and its affine model is a separate unclosed condition.
            residual=av-fv
            branch|=np.any(np.abs(residual-((residual+180)%360-180))>1e-7,axis=1)
            actual.append(av)
            aff.append(fv)
            valid &= self.helpers[i].geometry(di)[0]
        ordinary=actual[1]-actual[0]
        circular=(ordinary+180)%360-180
        circular=np.where(circular<=-180+1e-12,180,circular)
        branch|=np.any(np.abs(ordinary-circular)>1e-7,axis=1)
        change=aff[1]-aff[0]
        if self.p['kind']=='TARGET_ACTIVATION':
            exact=circular.sum(axis=1)
            model=change.sum(axis=1)
        else:
            exact=np.abs(circular).sum(axis=1)
            model=np.abs(change).sum(axis=1)
        finite=np.isfinite(exact)&np.isfinite(model)
        error=np.abs(exact-model)
        nominal_state=self.p['nominal']>self.p['threshold']
        margin=(self.p['threshold']-exact) if nominal_state else (exact-self.p['threshold'])
        opposite=(exact>self.p['threshold'])!=nominal_state
        self.count+=len(d)
        self.invalid+=int((~finite).sum())
        self.admissible_invalid+=int((valid&~finite).sum())
        self.branch+=int((branch&finite).sum())
        self.admissible_branch+=int((branch&finite&valid).sum())
        if finite.any():
            idx=int(np.argmax(np.where(finite,error,-np.inf)))
            if error[idx]>self.maximum:
                self.maximum=float(error[idx])
                self.worst={'delta':d[idx].tolist(),'score':float(exact[idx]),'affine':float(model[idx]),'error':float(error[idx]),'admissible':bool(valid[idx])}
        if (finite&valid).any():
            self.maximum_admissible=max(self.maximum_admissible,float(np.max(error[finite&valid])))
        candidates=np.flatnonzero(finite&valid&opposite)
        if len(candidates):
            idx=int(candidates[np.argmax(margin[candidates])])
            if margin[idx]>self.witness_score:
                w=nt.make_witness(self.n,self.t,self.p['target'],self.p['kind'],self.p['finger'],nominal_state,self.p['threshold'],d[idx,:21],d[idx,21:],'INDEPENDENT_PAIRED_REASSESSMENT',self.r)
                if w is None:
                    raise RuntimeError('Batch/scalar paired witness disagreement')
                self.witness=w
                self.witness_score=float(margin[idx])
        return np.where(finite,error,-np.inf),np.where(finite&valid,margin,-np.inf)
    def run(self,seed):
        identity=int.from_bytes(hashlib.sha256(self.p['id'].encode()).digest()[:4],'little')
        rng=np.random.default_rng(np.random.SeedSequence([seed,identity]))
        cfg=settings()
        def random(count,r):
            return np.concatenate([pilot.audit.random_displacements(rng,count,r),pilot.audit.random_displacements(rng,count,r)],axis=1)
        candidates=random(cfg['samples'],self.r)
        scores=self.evaluate(candidates)
        repaired=self.repair(candidates)
        rscores=self.evaluate(repaired)
        # Fresh optimization starts for score error (ball and constrained) and
        # opposite-state margin (constrained). No calibration/witness seeds.
        for objective,pool,values,constrained in [(0,candidates,scores[0],False),(0,repaired,rscores[0],True),(1,repaired,rscores[1],True)]:
            inds=np.flatnonzero(np.isfinite(values))
            inds=inds[np.argsort(values[inds])[::-1]][:cfg['starts']]
            for idx in inds:
                current=pool[idx].copy()
                score=float(values[idx])
                for step in range(cfg['search_steps']):
                    proposal=current+random(cfg['proposals'],self.r*.5*(.75**(step//3)))
                    proposal=pilot.audit.clip_to_landmark_balls(proposal,self.r)
                    if constrained:
                        proposal=self.repair(proposal)
                    val=self.evaluate(proposal)[objective]
                    j=int(np.argmax(val))
                    if val[j]>score:
                        current=proposal[j].copy()
                        score=float(val[j])
        if self.worst is not None:
            d=np.array(self.worst['delta'])
            exact=nt.exact_property_change(self.n,self.t,d[:21],d[21:],self.p['kind'],self.p['finger'])
            if abs(exact-self.worst['score'])>1e-7:
                raise RuntimeError('Batch/scalar paired score disagreement')
        return dict(seed=seed,fresh_samples=cfg['samples'],evaluations=self.count,
                    max_error_ball=self.maximum,max_error_admissible=self.maximum_admissible,
                    ball_exceeded=self.maximum>self.bound+1e-7,admissible_exceeded=self.maximum_admissible>self.bound+1e-7,
                    invalid_ball=self.invalid,invalid_admissible=self.admissible_invalid,
                    branch_failures_ball=self.branch,branch_failures_admissible=self.admissible_branch,
                    witness=self.witness,worst=self.worst)

def query(n,t,p,bound,out):
    records=[]
    status='UNKNOWN'
    values={}
    for timeout in [5000,10000,60000,120000]:
        solver,nj,tj,nd,td=nt.paired_solver(n,t,p['radius'],'outer',[p['finger']],p['id'],timeout_ms=timeout)
        expr=nt.paired_property_expr(nj,tj,p['finger'],p['kind'])
        predicate=nt.outer_opposite_assertion(p['nominal']>p['threshold'],expr,p['threshold'],bound)
        try:
            status,values=solver.check(predicate,nd+td)
        finally:
            solver.close()
        records.append(dict(timeout_ms=timeout,status=status))
        if status!='UNKNOWN':
            break
    # Save an independently rerunnable query, including the exact allowances.
    nl,_,_=nt.pose_smt_block('N',n,p['radius'],'outer',[p['finger']])
    tl,_,_=nt.pose_smt_block('TGT',t,p['radius'],'outer',[p['finger']])
    (out/'outer.smt2').write_text('\n'.join([f'(set-option :timeout {timeout})','(set-logic QF_LRA)',*nl,*tl,f'(assert {predicate})','(check-sat)'])+'\n')
    candidate=None
    if status=='SAT':
        candidate=nt.make_witness(n,t,p['target'],p['kind'],p['finger'],p['nominal']>p['threshold'],p['threshold'],nt.values_to_delta(values,nd),nt.values_to_delta(values,td),'REASSESSED_OUTER_VALIDATED',p['radius'])
    return status,records,candidate

def paired_job(job):
    directory,p=job
    d=Path(directory)
    poses=read_store(d/'poses.pkl')
    n,t=poses['N'],poses[p['target']]
    baseline=next(r for r in read_store(d/f"baseline_{p['target']}.pkl") if r.property_kind==p['kind'] and r.finger==p['finger'])
    out=d/'paired'/p['id']
    out.mkdir(parents=True,exist_ok=False)
    if p['radius'] is None:
        result=dict(property=p,baseline=baseline,baseline_category=normalized_category(baseline),updated_outer='NOT_RUN',outcome=normalized_category(baseline),reason='Original local model unavailable; no replacement radius assigned')
        write(out/'result.json',result)
        return result
    comps={r['id']:r for r in json.loads((d/'component_results.json').read_text())}
    relevant=[comps[component_id(c,p['radius'],k)] for c in ['N',p['target']] for k in nt.FLEXION_KEYS[p['finger']]]
    branch_rows=branch_conditions(n,t,p,comps)
    bound=sum(r['allowance'] for r in relevant)
    original=sum(r['original_allowance'] for r in relevant)
    if not math.isclose(original,baseline.pair_remainder_deg,abs_tol=1e-9):
        raise RuntimeError('Baseline pair allowance mismatch')
    frozen=dict(property=p,original_allowance=original,updated_allowance=bound,component_ids=[r['id'] for r in relevant],component_hashes=[r['frozen_sha256'] for r in relevant],paired_validation_seeds=PAIRED_SEEDS)
    write(out/'frozen_pair.json',frozen)
    digest=sha(out/'frozen_pair.json')
    status,attempts,w=query(n,t,p,bound,out)
    vals=[]
    witnesses=[w] if w is not None else []
    if baseline.witness is not None:
        old=baseline.witness
        replay=nt.make_witness(n,t,p['target'],p['kind'],p['finger'],p['nominal']>p['threshold'],p['threshold'],old.neutral_delta,old.target_delta,'BASELINE_REPLAY',max(old.witness_radius_mm,p['radius']))
        if replay is None:
            raise RuntimeError('Baseline witness failed replay')
        witnesses.append(replay)
    for i,seed in enumerate(PAIRED_SEEDS,1):
        v=PairedCheck(n,t,p,bound).run(seed)
        write(out/f'validation_{i}.json',v)
        vals.append(v)
        if v['witness'] is not None:
            witnesses.append(v['witness'])
    pair_supported=all(not v['ball_exceeded'] and not v['invalid_ball'] and not v['branch_failures_ball'] for v in vals)
    components_supported=all(r['supported'] for r in relevant)
    if status!='UNSAT' and not witnesses:
        inner,w=nt.inner_witness(n,t,p['target'],p['kind'],p['finger'],p['nominal']>p['threshold'],p['threshold'],p['radius'],bound)
        if w is not None:
            witnesses.append(w)
    else:
        inner='NOT_NEEDED'
    same_radius=any(w.witness_radius_mm<=p['radius']+1e-7 for w in witnesses)
    contradicted=status=='UNSAT' and same_radius
    branch_supported=all(x['sufficient_conditions_pass'] for x in branch_rows)
    conditional=status=='UNSAT' and components_supported and pair_supported and branch_supported and not contradicted
    if witnesses:
        outcome='VALIDATED WITNESS'
    elif conditional:
        outcome='CONDITIONAL LOCAL ROBUSTNESS'
    elif status=='UNKNOWN':
        outcome='SOLVER UNKNOWN'
    else:
        outcome='INCONCLUSIVE'
    result=dict(property=p,baseline_outer=baseline.outer_z3,baseline_category=normalized_category(baseline),
                baseline_witness=baseline.witness,original_allowance=original,updated_allowance=bound,
                updated_outer=status,attempts=attempts,updated_inner=inner,
                component_checks_supported=components_supported,paired_checks_supported=pair_supported,
                conditional_branch_clearance=branch_rows,
                conditional_exclusion_supported=conditional,same_radius_witness=same_radius,
                empirical_exclusion_contradicted=contradicted,outcome=outcome,witnesses=witnesses,
                validation_summaries=[{k:v for k,v in x.items() if k not in ['worst','witness']} for x in vals],frozen_pair_sha256=digest)
    assert sha(out/'frozen_pair.json')==digest
    write(out/'result.json',result)
    return result

def whole_queries(pa,rem,r,label,out):
    nominal={k:pa.joint_angles[nt.key_text(k)] for k in pa.gradients}
    answers={}
    best=np.zeros((21,3))
    bestkeys=()
    for kind in ['outer','inner']:
        solver,theta,names=angle._make_solver(pa.pose.points,nominal,pa.gradients,r,1.,5000,kind)
        expr=angle._card_expr(theta,rem,kind=='inner')
        try:
            records,_,_,models,_=angle._cardinality_search(solver,expr,names,15,label+'_'+kind,12,kind=='inner',5000)
        finally:
            solver.close()
        records,models,largest,upper,exact,unknown=angle._retry_cardinality_boundary(pa.pose.points,nominal,pa.gradients,r,1.,rem,kind=='inner',kind,label,records,models,15,kind=='inner',60000)
        base,_,_=angle.build_shared_solver_smt2(pa.pose.points,nominal,pa.gradients,r,1.,60000,kind)
        for rec in records:
            (out/f"{label}_{kind}_k{rec['k']}_{rec['attempt']}.smt2").write_text(base+f"\n(assert (>= {expr} {rec['k']}.0))\n(check-sat)\n")
        if kind=='inner':
            best,bestkeys=angle._best_model(pa.pose.points,'right',list(nominal),models,r,1.)
        answers[kind]=dict(records=records,largest_sat=largest,surrogate_upper=upper,exact_surrogate_maximum=exact,unresolved=unknown)
    answers['candidate_delta']=best
    answers['candidate_violation_keys']=bestkeys
    return answers

def whole(d):
    poses=read_store(d/'poses.pkl')
    pa=poses['W']
    r=float(pa.remainder_audit['common_stable_local_radius_mm'])
    out=d/'whole_hand'
    out.mkdir(exist_ok=False)
    comps=json.loads((d/'component_results.json').read_text())
    cr=[x for x in comps if x['code']=='W']
    assert len(cr)==15
    old={tuple(x['key']):x['original_allowance'] for x in cr}
    new={tuple(x['key']):x['allowance'] for x in cr}
    write(out/'frozen_whole_hand.json',dict(radius=r,old=old,new=new,component_hashes=[x['frozen_sha256'] for x in cr]))
    digest=sha(out/'frozen_whole_hand.json')
    baseline=whole_queries(pa,old,r,'baseline',out)
    write(out/'baseline.json',baseline)
    updated=whole_queries(pa,new,r,'updated',out)
    write(out/'updated.json',updated)
    keys=list(pa.gradients)
    witnesses=[]
    # Fresh common-radius configurations test the whole-hand claim itself,
    # not only each component approximation error separately.
    direct_checks=[]
    direct_delta=np.zeros((21,3))
    direct_count=0
    helper=pilot.audit.ResidualSearch(pa.pose.points,'right',keys[0],pa.joint_angles[nt.key_text(keys[0])],pa.gradients[keys[0]],r,0.,1.,1e-7)
    for seed in PAIRED_SEEDS:
        rng=np.random.default_rng(np.random.SeedSequence([seed,242499]))
        ds=pilot.audit.random_displacements(rng,settings()['samples'],r)
        ds=np.concatenate([ds,helper.contract_to_geometry(ds)])
        raw=angle._verified_angles_batch(pa.pose.points[None]+ds,'right')
        finite=np.all(np.stack([np.isfinite(raw[k]) for k in keys],axis=1),axis=1)
        valid=helper.geometry(ds)[0]
        counts=np.sum(np.stack([(raw[k]<angle.rom_interval(*k)[0])|(raw[k]>angle.rom_interval(*k)[1]) for k in keys],axis=1),axis=1)
        candidates=np.where(valid&finite,counts,-1)
        idx=int(np.argmax(candidates))
        count=int(candidates[idx])
        if count>direct_count:
            direct_delta=ds[idx].copy()
            direct_count=count
        direct_checks.append(dict(seed=seed,fresh_samples=settings()['samples'],evaluated_with_repair=len(ds),
                                  admissible_unobservable=int((valid&~finite).sum()),max_validated_count=count,
                                  candidate=ds[idx],scalar_violation_keys=angle._exact_violation_keys(pa.pose.points,'right',ds[idx],keys)))
        assert count==len(direct_checks[-1]['scalar_violation_keys'])
    write(out/'independent_cardinality_checks.json',direct_checks)
    for radius in [r,2.]:
        best=np.zeros((21,3))
        bestkeys=()
        for initial in [baseline['candidate_delta'],updated['candidate_delta'],direct_delta]:
            # Recompute and save real configurations; never inherit a numerical
            # lower bound without an available validated perturbation.
            delta,vkeys=angle._refine_global(pa.pose.points,'right',initial,keys,pa.gradients,radius,1.,angle.DEFAULT_GLOBAL_REFINEMENT_SAMPLES,angle.DEFAULT_RANDOM_SEED)
            if len(vkeys)>len(bestkeys):
                best,bestkeys=delta,vkeys
        raw=angle.calculate_raw_angles(pa.pose.points+best,'right')
        assert angle._valid_global(pa.pose.points,best,radius,1.)
        actual=angle._exact_violation_keys(pa.pose.points,'right',best,keys)
        assert actual==bestkeys
        witnesses.append(dict(radius=radius,count=len(bestkeys),violations=bestkeys,delta=best,angles=raw,
                              max_displacement=float(np.linalg.norm(best,axis=1).max()),segment_changes=angle.segment_length_changes(pa.pose.points,best)))
    branch_rows=[]
    for x in cr:
        key=tuple(x['key'])
        center=pa.joint_angles[nt.key_text(key)]
        width=angle.exact_ball_affine_swing_bound(pa.gradients[key],r)+x['allowance']
        branch_rows.append(dict(key=key,lower=center-width,upper=center+width,
                               supported=center-width>-180+1e-7 and center+width<180-1e-7))
    supported=all(x['supported'] for x in cr) and all(x['supported'] for x in branch_rows) and all(not x['admissible_unobservable'] for x in direct_checks)
    upper=updated['outer']['surrogate_upper']
    local_count=witnesses[0]['count']
    contradicted=local_count>upper
    supported=supported and not contradicted
    result=dict(radius=r,baseline=baseline,updated=updated,
                component_checks_supported=all(x['supported'] for x in cr),
                conditional_branch_clearance=branch_rows,
                independent_cardinality_checks=direct_checks,
                conditional_upper_bound=upper if supported else None,
                empirical_upper_contradicted=contradicted,witnesses=witnesses,frozen_sha256=digest)
    assert sha(out/'frozen_whole_hand.json')==digest
    write(out/'result.json',result)
    return result

def finish(d,workers):
    write(d/'finish_source_hashes.json',{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__)]})
    props=json.loads((d/'properties.json').read_text())
    rows=[]
    # Whole-hand queries are run separately to avoid timeout contention.
    wh=whole(d)
    print('WHOLE HAND complete; conditional upper',wh['conditional_upper_bound'],flush=True)
    with ProcessPoolExecutor(max_workers=min(workers,3)) as pool:
        fs=[pool.submit(paired_job,(str(d),p)) for p in props]
        for f in as_completed(fs):
            x=f.result()
            rows.append(x)
            print('PAIRED',x['property']['id'],x['outcome'],flush=True)
    comps=json.loads((d/'component_results.json').read_text())
    summary=dict(whole_hand_conditional_upper=wh['conditional_upper_bound'],whole_hand_lower_bounds=[dict(radius=w['radius'],count=w['count']) for w in wh['witnesses']],
                 component_count=len(comps),original_allowances_exceeded_admissibly=sum(x['original_exceeded_admissibly'] for x in comps),unsupported_component_count=sum(not x['supported'] for x in comps),
                 paired_outcomes=dict(Counter(x['outcome'] for x in rows)),paired_outer=dict(Counter(x['updated_outer'] for x in rows)),
                 paired_original_conditional_changes=[dict(id=x['property']['id'],before=x['baseline_category'],after=x['outcome']) for x in rows if x.get('baseline_category')=='CONDITIONAL LOCAL ROBUSTNESS'],
                 scope='Empirical reassessment only; original radii fixed; not direct certification',paired=rows)
    protocol=json.loads((d/'protocol.json').read_text())
    for name,h in protocol['source_sha256'].items():
        if str(name)=='analyses/extension_reassessment/run.py':
            continue
        assert sha(ROOT/name)==h,f'Original source changed: {name}'
    write(d/'summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='paired'},indent=2),flush=True)
