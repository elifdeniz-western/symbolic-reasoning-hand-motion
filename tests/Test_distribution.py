"""Standalone input, command, provenance and certificate safety checks."""
import copy
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from project_paths import ROOT, source_matches
from run import COMMANDS
from certification import api
from certification.cli import proof_record, replay, save
from validation.limit_sensitivity import summarize, inside, reverses


class DistributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pose=json.loads((ROOT/'examples/representative.json').read_text())
        cls.rom=json.loads((ROOT/'examples/rom_case.json').read_text())

    def test_commands_import(self):
        for module in set(COMMANDS.values()):
            with self.subTest(module=module):
                importlib.import_module(module)

    def test_source_checks_fail_closed(self):
        self.assertFalse(source_matches('Angle_calculation.py','0'*64))

    def test_json_dataset_loads(self):
        dataset=importlib.import_module('analyses.dataset_102.102final')
        poses=dataset.load_dataset(ROOT/'data/poses','right',None)
        self.assertEqual(len(poses),102)
        self.assertEqual(sum(p['handedness']=='left' for p in poses),55)

    def test_prepare_and_certify_custom_rom(self):
        inputs=api.make_rom_input(self.pose,'index_mcp','fe','0.25')
        result,coverage=api.certify_rom(inputs,max_nodes=1)
        self.assertEqual(result['status'],'CERTIFIED')
        self.assertTrue(coverage['passed'])

    def test_invalid_custom_pose_and_domain(self):
        for field,value in [('points_mm',[[0,0,0]]),('handedness','unknown')]:
            bad=dict(self.pose)
            bad[field]=value
            with self.assertRaises(ValueError):
                api.make_rom_input(bad,'index_mcp','fe')
        with self.assertRaises(ValueError):
            api.make_rom_input(self.pose,'index_mcp','fe','0')
        with self.assertRaises(ValueError):
            api.make_rom_input(self.pose,'index_mcp','fe',rom=[10,0])

    def test_invalid_nominal_label(self):
        bad=copy.deepcopy(self.rom)
        bad['nominal_status']='OUTSIDE ROM'
        with self.assertRaises(ValueError):
            api.certify_rom(bad,max_nodes=1)

    def test_prepare_paired_input(self):
        neutral=json.loads((ROOT/'examples/paired/N.json').read_text())
        target=json.loads((ROOT/'examples/paired/I.json').read_text())
        task=api.make_paired_input(neutral,target,'I','TARGET_ACTIVATION','0.25')
        result,coverage=api.certify_extension(task,max_nodes=1)
        self.assertEqual(result['status'],'CERTIFIED')
        self.assertTrue(coverage['covered_original_domain'])

    def test_nominal_pair_tamper(self):
        task=json.loads((ROOT/'examples/extension_tasks.json').read_text())[0]
        task['property']['nominal']+=20
        with self.assertRaises(ValueError):
            api.validate_task(task)

    def test_whole_hand_requires_all_dofs(self):
        task=api.make_whole_hand_input(self.pose)
        task['inputs'][0].pop()
        with self.assertRaises(ValueError):
            api.validate_task(task)

    def test_budgets(self):
        for budget,bits in [(0,80),(1,16),(-1,80)]:
            with self.assertRaises(ValueError):
                api.certify_rom(self.rom,budget,bits)

    def test_exact_replay_and_tamper(self):
        record=proof_record(self.rom,'ROM',1,80,'balanced')
        self.assertTrue(replay(record)['exact_replay_passed'])
        bad=copy.deepcopy(record)
        bad['result']['status']='UNRESOLVED'
        with self.assertRaises(ValueError):
            replay(bad)
        bad=copy.deepcopy(record)
        bad['source_sha256']={}
        with self.assertRaises(ValueError):
            replay(bad)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'result.json'
            save(path,{'original':True})
            with self.assertRaises(FileExistsError):
                save(path,{'replacement':True})
            self.assertTrue(json.loads(path.read_text())['original'])

    def test_optimization_rejected(self):
        result=subprocess.run([sys.executable,'-O',str(ROOT/'run.py'),'angles','--pose',str(ROOT/'examples/representative.json')],capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('optimization',result.stderr)

    def test_extension_limit_reference(self):
        data=json.loads((ROOT/'data/reference/thumb_extension_pairs.json').read_text())
        rows=summarize(data,['0','-2.5','-5'])
        self.assertEqual([x['nominal_within'] for x in rows],[100,102,102])
        self.assertEqual([x['recorded_reversals_retained'] for x in rows],[89,47,23])
        self.assertTrue(inside(-5,-5))
        self.assertFalse(reverses(1,-1,-2.5))
        with self.assertRaises(ValueError):
            inside('NaN',0)


if __name__=='__main__':
    unittest.main()
