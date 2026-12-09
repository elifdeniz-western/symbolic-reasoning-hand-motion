"""Regression and finite corroboration tests; samples are not certificates."""
import unittest
from fractions import Fraction as F
import numpy as np
from certification import extensions as engine
from project_paths import ROOT
import json
from hand_kinematics import Angle_calculation as angle
from analyses.neutral_to_target import Neutral_target_activation_final as nt
def prepare():
    return json.loads((ROOT/'examples/extension_tasks.json').read_text())
from certification.constrained import proper_basis
from certification.affine import Affine
from certification.ball_bounds import support


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks=prepare()

    def test_circular_and_absolute_intervals(self):
        for lo,hi in [(-181,-179),(179,181),(190,210),(-400,-370),(-1,2),(180,180)]:
            x=engine.Interval(lo,hi)
            y=engine.circular_interval(x)
            for value in np.linspace(lo,hi,31):
                wrapped=nt.wrap_deg(float(value))
                self.assertLessEqual(float(y.lo)-1e-10,wrapped)
                self.assertLessEqual(wrapped,float(y.hi)+1e-10)
        self.assertEqual(engine.abs_interval(engine.Interval(-3,2)).lo,0)
        self.assertEqual(engine.abs_interval(engine.Interval(-3,2)).hi,3)

    def test_targets_and_radii(self):
        self.assertEqual(len(self.tasks),8)
        for t in self.tasks:
            r=.5 if t['kind']=='WHOLE_HAND' else t['property']['radius']
            for g in t['inputs']:
                for x in g:
                    self.assertEqual(F(x['radius_mm']),F(str(r)))

    def test_ball_support(self):
        box=[engine.Interval(-1,1) for _ in range(63)]
        a=Affine(2,{0:3,1:4,63:2})
        b=support(a,box,F(1))
        self.assertEqual(b.lo,-5)
        self.assertEqual(b.hi,9)
        # Off-centre subbox: input noise is not the raw displacement.
        box[0]=engine.Interval(F(1,4),F(3,4))
        a=Affine(F(1,2),{0:F(1,4)})
        b=support(a,box,F(1))
        self.assertEqual(b.lo,F(1,4))
        self.assertEqual(b.hi,F(3,4))

    def test_root_and_point_enclosures(self):
        rng=np.random.default_rng(2026110920)
        for task in self.tasks:
            problem=engine.Problem(task)
            _, root=problem.leaf(problem.root())
            self.assertTrue(root['all_angles_valid'])
            for trial in range(4):
                angles=[]
                boxes=[]
                for group in problem.contexts:
                    c=group[0]
                    r=float(c.r)
                    # Small feasible changes, plus the nominal configuration.
                    delta=np.zeros((21,3)) if trial==0 else rng.uniform(-r/10,r/10,(21,3))
                    original=np.asarray([[float(v) for v in row] for row in c.points])
                    q=np.asarray(c.q,dtype=float)
                    raw=angle.calculate_raw_angles(original+delta@q.T,'right')
                    angles.append([raw[k.key] for k in group])
                    boxes.append([engine.Interval.point(F.from_float(float(v))) for v in delta.ravel()])
                _, point=problem.leaf(boxes)
                self.assertTrue(point['all_angles_valid'])
                for gi,group in enumerate(problem.contexts):
                    for ki,c in enumerate(group):
                        for rep in [root,point]:
                            bounds=engine.unpack(rep['angle_reports'][gi][ki]['angle_range_deg'])
                            self.assertLessEqual(float(bounds.lo)-1e-7,angles[gi][ki])
                            self.assertLessEqual(angles[gi][ki],float(bounds.hi)+1e-7)
                if task['kind']=='PAIRED':
                    changes=[nt.circular_difference(t,n) for n,t in zip(*angles)]
                    score=sum(changes) if task['property']['kind']=='TARGET_ACTIVATION' else sum(abs(x) for x in changes)
                    b=engine.unpack(point['score'])
                    self.assertLessEqual(float(b.lo)-1e-7,score)
                    self.assertLessEqual(score,float(b.hi)+1e-7)

    def test_split_coverage_and_budget(self):
        task=next(t for t in self.tasks if t['id']=='T__OFF_TARGET_COMOVEMENT__L')
        result=engine.evaluate(task,3)
        self.assertEqual(result['nodes_visited'],3)
        self.assertEqual({n['address'] for n in result['nodes']},{'','0','1'})
        self.assertEqual(result['nodes'][0]['status'],'SPLIT')
        # A root certificate for a nonempty original domain must not depend
        # on a subdivision budget or on empirical allowance values.
        good=self.tasks[0]
        self.assertEqual(engine.evaluate(good,1)['status'],'CERTIFIED')


if __name__=='__main__':
    unittest.main()
