"""Independent traversal of v2 proof trees; arithmetic/leaf code is shared."""
from fractions import Fraction as F
from validation.remainder.Certified_interval_arithmetic import Interval
from .refined import Context, VERSION


def check_certificate(inputs, result):
    if result['status']!='CERTIFIED' or result['version']!=VERSION:
        raise ValueError('Not a positive v2 certificate.')
    ctx=Context(inputs,bits=result['bits'])
    nodes={n['address']:n for n in result['nodes']}
    if len(nodes)!=len(result['nodes']):
        raise ValueError('Duplicate nodes.')
    pending=[('',ctx.root())]
    visited=set()
    safe=0
    infeasible=0
    while pending:
        address,box=pending.pop()
        if address not in nodes or address in visited:
            raise ValueError('Missing or repeated child.')
        visited.add(address)
        saved=nodes[address]
        contracted,rebuilt=ctx.leaf(box)
        if saved['status']=='SPLIT':
            if rebuilt['status']!='UNRESOLVED':
                raise ValueError('Split obligation changed.')
            expected={'address':address,**rebuilt}
            expected.update(status='SPLIT',coordinate=saved['coordinate'],midpoint=saved['midpoint'])
            if expected!=saved:
                raise ValueError('Split bounds changed.')
            k=saved['coordinate']
            middle=F(saved['midpoint'])
            if not isinstance(k,int) or not 0<=k<63 or not contracted[k].lo<middle<contracted[k].hi:
                raise ValueError('Invalid bisection.')
            left,right=list(contracted),list(contracted)
            left[k]=Interval(contracted[k].lo,middle,bits=result['bits'])
            right[k]=Interval(middle,contracted[k].hi,bits=result['bits'])
            if left[k].hi<right[k].lo:
                raise ValueError('Uncovered gap.')
            pending.extend(((address+'0',left),(address+'1',right)))
        else:
            if saved!={'address':address,**rebuilt}:
                raise ValueError('Leaf failed exact replay.')
            if saved['status']=='SAFE':
                safe+=1
            elif saved['status']=='INFEASIBLE':
                infeasible+=1
            else:
                raise ValueError('Unresolved leaf cannot certify.')
    if visited!=set(nodes) or safe==0:
        raise ValueError('Orphan nodes or no safe leaf.')
    if (safe,infeasible,len(nodes),0)!=(result['safe_leaves'],result['infeasible_leaves'],result['nodes_visited'],result['unresolved_leaves']):
        raise ValueError('Tree count mismatch.')
    if len(nodes)>result['max_nodes']:
        raise ValueError('Budget count mismatch.')
    return {'passed':True,'nodes_checked':len(nodes),'safe_leaves':safe,'infeasible_leaves':infeasible}
