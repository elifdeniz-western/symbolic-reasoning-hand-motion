"""Nominal and recorded-witness reclassification under alternative ROM limits."""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from certification.cli import save


def inside(value, lower, upper=Decimal('80')):
    value,lower,upper = (Decimal(str(x)) for x in (value,lower,upper))
    if not all(x.is_finite() for x in (value,lower,upper)) or lower > upper:
        raise ValueError('Finite ordered bounds and a finite angle are required')
    return lower <= value <= upper


def reverses(nominal, witness, lower, upper=Decimal('80')):
    return inside(nominal,lower,upper) != inside(witness,lower,upper)


def summarize(rows, lower_limits, upper='80', baseline='0'):
    if not rows:
        raise ValueError('Input rows are empty')
    result=[]
    for lower in lower_limits:
        witness=[r for r in rows if r.get('exact_witness_angle_deg') not in ('',None)]
        original=[r for r in witness if reverses(r['nominal_angle_deg'],r['exact_witness_angle_deg'],baseline,upper)]
        result.append(dict(lower_deg=str(lower),upper_deg=str(upper),poses=len(rows),
            nominal_within=sum(inside(r['nominal_angle_deg'],lower,upper) for r in rows),
            nominal_changed=sum(inside(r['nominal_angle_deg'],lower,upper)!=inside(r['nominal_angle_deg'],baseline,upper) for r in rows),
            baseline_recorded_reversals=len(original),
            recorded_reversals_retained=sum(reverses(r['nominal_angle_deg'],r['exact_witness_angle_deg'],lower,upper) for r in original)))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--lower',nargs='+',default=['0','-2.5','-5'])
    p.add_argument('--upper',default='80')
    p.add_argument('--baseline',default='0')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    result=dict(results=summarize(json.loads(args.input.read_text()),args.lower,args.upper,args.baseline),
        input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        scope='Reclassification only. No new nonlinear witness search, geometry replay, Z3 query or certification. Losing a recorded reversal does not establish robustness.')
    save(args.output,result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
