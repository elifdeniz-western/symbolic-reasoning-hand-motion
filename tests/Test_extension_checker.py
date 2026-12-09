"""Proof-checker rejection tests, separate from enclosure corroboration."""
import copy
import unittest
from tests.Test_extensions import prepare
from certification import focused as focused_run
from certification.extension_checker import check_tree


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks=prepare()

    def test_valid_root_and_tampered_score(self):
        task=self.tasks[0]
        result=focused_run.evaluate(task,1,80)
        self.assertTrue(check_tree(task,result)['covered_original_domain'])
        bad=copy.deepcopy(result)
        bad['nodes'][0]['score']['lower_exact']='999/1'
        with self.assertRaises(AssertionError):
            check_tree(task,bad)

    def test_missing_child_and_false_certificate(self):
        task=next(t for t in self.tasks if t['id']=='T__OFF_TARGET_COMOVEMENT__L')
        result=focused_run.evaluate(task,3,80)
        self.assertEqual(len(result['nodes']),3)
        self.assertTrue(check_tree(task,result)['covered_original_domain'])
        bad=copy.deepcopy(result)
        bad['nodes'].pop()
        with self.assertRaises(KeyError):
            check_tree(task,bad)
        bad=copy.deepcopy(result)
        bad['status']='CERTIFIED'
        with self.assertRaises(AssertionError):
            check_tree(task,bad)


if __name__=='__main__':
    unittest.main()
