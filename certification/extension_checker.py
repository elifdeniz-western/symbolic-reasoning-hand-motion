"""Check complete tree coverage without reusing the search's split heuristic.

Uses the same trusted interval kernel to re-evaluate leaf obligations, but
walks the recorded tree independently. Only complete covers justify a claim.
"""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path
import time
from . import extensions as engine


def check_tree(task,result):
    problem=engine.Problem(task,result['bits'])
    nodes={n['address']:n for n in result['nodes']}
    assert len(nodes)==len(result['nodes'])
    pending=[('',problem.root())]
    visited=set()
    leaves=[]
    while pending:
        address,boxes=pending.pop()
        saved=nodes[address]
        assert address not in visited
        visited.add(address)
        boxes,actual=problem.leaf(boxes)
        if saved['status']=='SPLIT':
            assert actual['status']=='UNRESOLVED'
            core={k:v for k,v in saved.items() if k not in ['address','group','coordinate','midpoint']}
            core['status']='UNRESOLVED'
            assert core==actual
            gi,k=saved['group'],saved['coordinate']
            middle=F(saved['midpoint'])
            assert 0<=gi<len(boxes) and 0<=k<len(boxes[gi])
            assert boxes[gi][k].lo < middle < boxes[gi][k].hi
            left,right=[list(x) for x in boxes],[list(x) for x in boxes]
            left[gi][k]=engine.Interval(boxes[gi][k].lo,middle,bits=result['bits'])
            right[gi][k]=engine.Interval(middle,boxes[gi][k].hi,bits=result['bits'])
            pending.extend([(address+'1',right),(address+'0',left)])
        else:
            assert {k:v for k,v in saved.items() if k!='address'}==actual
            leaves.append(actual)
    assert visited==set(nodes)
    feasible=[x for x in leaves if x['status']!='INFEASIBLE']
    certified=bool(feasible) and all(x['status']=='SAFE' for x in feasible)
    assert (result['status']=='CERTIFIED')==certified
    upper=None
    if task['kind']=='WHOLE_HAND' and feasible and all(x['all_angles_valid'] for x in feasible):
        upper=max(x['potential_violations'] for x in feasible)
    assert upper==result['certified_whole_hand_upper']
    bounds=None
    if task['kind']=='PAIRED' and certified:
        lo=min(F(x['score']['lower_exact']) for x in feasible)
        hi=max(F(x['score']['upper_exact']) for x in feasible)
        bounds=engine.interval_record(engine.Interval(lo,hi,bits=result['bits']))
    return dict(id=task['id'],status=result['status'],checked_nodes=len(visited),
                covered_original_domain=True,score_enclosure=bounds,certified_whole_hand_upper=upper)


