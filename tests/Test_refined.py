import copy
from fractions import Fraction as F
import json
import random
import unittest
import numpy as np
from certification.affine import Affine
from certification.constrained import dot,cross
from validation.remainder.Certified_interval_arithmetic import Interval
from validation.remainder.Certified_remainder_pilot import exact_basis
from hand_kinematics import Angle_calculation as angle
from certification import refined as tightened
from certification.rom_checker import check_certificate
from project_paths import ROOT
from validation.remainder.Certified_interval_arithmetic import Interval
from certification.affine import Affine


class IdentityTests(unittest.TestCase):
    def test_exact_rational_identities(self):
        rng=random.Random(91827)
        for _ in range(400):
            u,v,n=([F(rng.randint(-20,20),rng.randint(1,9)) for _ in range(3)] for _ in range(3))
            N,U,V=dot(n,n),dot(u,u),dot(v,v)
            A,B,D=dot(u,n),dot(v,n),dot(u,v)
            h=cross(u,n)
            H=dot(h,h)
            C=N*D-A*B
            self.assertEqual(H,N*U-A*A)
            self.assertEqual(C,dot(h,cross(v,n)))
            self.assertEqual(dot(h,cross(u,v)),U*B-A*D)
            if N>0 and H>0:
                self.assertEqual(V-dot(v,h)**2/H,B*B/N+C*C/(N*H))

    def test_interval_intersections_contain_samples(self):
        rng=random.Random(2934)
        for _ in range(60):
            centres=[F(rng.randint(-30,30),7) for _ in range(6)]
            radii=[F(rng.randint(1,3),10) for _ in range(6)]
            variables=[Affine(c,{i:r},bits=64) for i,(c,r) in enumerate(zip(centres,radii))]
            u,n=variables[:3],variables[3:]
            bound=tightened.cross_norm_squared(u,n,tightened.square_norm(u),tightened.square_norm(n)).bound
            for _ in range(20):
                actual=[c+r*F(rng.randint(-10,10),10) for c,r in zip(centres,radii)]
                h=cross(actual[:3],actual[3:])
                value=dot(h,h)
                self.assertLessEqual(bound.lo,value)
                self.assertGreaterEqual(bound.hi,value)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows=json.loads((ROOT/'data/reference/rom_inputs.json').read_text())
        cls.selected={}
        for row in rows:
            cls.selected.setdefault((row['joint'],row['movement']),row)
        cls.good=json.loads((ROOT/'examples/rom_case.json').read_text())

    def test_nominal_formulas_all_15_both_hands(self):
        self.assertEqual(len(self.selected),15)
        for inputs in self.selected.values():
            points=np.asarray([[float(F(x)) for x in row] for row in inputs['points_exact']])
            for hand in ('left','right'):
                changed=copy.deepcopy(inputs)
                changed['handedness']=hand
                changed['basis_exact']=[[str(v) for v in row] for row in exact_basis(points,hand)]
                ctx=tightened.Context(changed)
                _,result=ctx.leaf([Interval.point(0,bits=80) for _ in range(63)])
                self.assertIn('angle_range_deg',result,result.get('reason'))
                value=angle.calculate_raw_angles(points,hand)[inputs['joint'],inputs['movement']]
                lo,hi=result['angle_range_deg']['display_bounds']
                self.assertLessEqual(lo-1e-9,value)
                self.assertGreaterEqual(hi+1e-9,value)

    def test_certificate_replay_and_tamper(self):
        result=tightened.evaluate(self.good,max_nodes=31)
        self.assertEqual(result['status'],'CERTIFIED')
        self.assertTrue(check_certificate(self.good,result)['passed'])
        broken=copy.deepcopy(result)
        broken['nodes'][0]['child_ratio_squared_lower']='1'
        with self.assertRaises(ValueError):
            check_certificate(self.good,broken)

    def test_unresolved_cannot_be_certified(self):
        inputs=copy.deepcopy(self.good)
        inputs['rom_exact']=['0','0']
        result=tightened.evaluate(inputs,max_nodes=7)
        self.assertEqual(result['status'],'UNRESOLVED')
        result['status']='CERTIFIED'
        with self.assertRaises(ValueError):
            check_certificate(inputs,result)


if __name__=='__main__':
    unittest.main()
