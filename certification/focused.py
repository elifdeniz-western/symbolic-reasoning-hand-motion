"""Same proof obligations, score-directed subdivision (all eight targets)."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
from fractions import Fraction as F
import json
import time
import zipfile
from . import extensions as engine


class Focused(engine.Problem):
    def split(self,boxes,report):
        if self.task['kind']=='WHOLE_HAND' or not report['all_angles_valid'] or self.task['property']['kind']=='TARGET_ACTIVATION':
            return super().split(boxes,report)
        # For an excursion sum, one sufficiently large absolute change can
        # prove the claim. Focus on the strongest signal-to-enclosure-width
        # component. This floating-point ranking has no role in acceptance.
        ranked=[]
        for ki,b in enumerate(report['differences']):
            x=engine.unpack(b,self.bits)
            n=self.task['inputs'][0][ki]['nominal_angle_deg']
            t=self.task['inputs'][1][ki]['nominal_angle_deg']
            nominal=abs((t-n+180)%360-180)
            ranked.append((nominal/max(float(x.hi-x.lo),1e-20),-ki))
        ki=-max(ranked)[1]
        candidates=[]
        for gi,group in enumerate(self.contexts):
            c=group[ki]
            for k in c.split_indices:
                candidates.append((float(boxes[gi][k].hi-boxes[gi][k].lo)*c.weights[k],-gi,-k))
        _,gi,k=max(candidates)
        return -gi,-k


def evaluate(task,max_nodes,bits):
    p=Focused(task,bits)
    pending=[('',p.root())]
    nodes=[]
    while pending:
        address,boxes=pending.pop()
        boxes,r=p.leaf(boxes)
        item=dict(address=address,**r)
        if r['status']=='UNRESOLVED' and len(nodes)+len(pending)+3<=max_nodes:
            gi,k=p.split(boxes,r)
            m=boxes[gi][k].midpoint
            left,right=[list(b) for b in boxes],[list(b) for b in boxes]
            left[gi][k]=engine.Interval(boxes[gi][k].lo,m,bits=bits)
            right[gi][k]=engine.Interval(m,boxes[gi][k].hi,bits=bits)
            item.update(status='SPLIT',group=gi,coordinate=k,midpoint=str(m))
            pending.extend([(address+'1',right),(address+'0',left)])
        nodes.append(item)
    assert len(nodes)<=max_nodes
    unresolved=sum(n['status']=='UNRESOLVED' for n in nodes)
    safe=sum(n['status']=='SAFE' for n in nodes)
    upper=None
    if task['kind']=='WHOLE_HAND':
        leaves=[n for n in nodes if n['status'] not in ('SPLIT','INFEASIBLE')]
        if leaves and all(n['all_angles_valid'] for n in leaves):
            upper=max(n['potential_violations'] for n in leaves)
    return dict(version=engine.VERSION+'-focused',status='CERTIFIED' if not unresolved and safe else 'UNRESOLVED',
        max_nodes=max_nodes,bits=bits,nodes_visited=len(nodes),safe_leaves=safe,unresolved_leaves=unresolved,
        certified_whole_hand_upper=upper,nodes=nodes)


