"""Offline regression checks against the two published marked runs."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

P=runpy.run_path(str(Path(__file__).resolve().with_name('window.py')))
M=P['MIB']


class Window(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report,cls.data=P['group']()
        cls.results=P['summary']()

    def test_coverage_and_previous_answer_failures(self):
        self.assertEqual(self.report['forced_ids'],1600)
        self.assertEqual(len(self.report['agent_quality_failures']),3)
        self.assertFalse(self.report['quality_gain'])
        self.assertEqual([(v['total_sweeps'],v['inside_sweeps']) for v in self.results],[(101,35),(100,36)])
        self.assertEqual([v['other_sweeps_above_target'] for v in self.results],[0,0])
        for row in self.results:
            for c in row['by_chunk']:
                self.assertEqual(c['mapped_adjustments_at_max'],[8303869952])

    def test_required_windows(self):
        a,b=self.results
        self.assertEqual((a['process_chunk'],b['process_chunk']),(7,8))
        self.assertEqual((a['mlx_first'],b['mlx_first']),(6,6))
        self.assertEqual(a['process_chunks_above_target'],[7,8])
        self.assertEqual(b['process_chunks_above_target'],[3,4,5,6,7,8])
        self.assertEqual(a['latest_possible_start'],[7,4])
        self.assertEqual(b['latest_possible_start'],[3,4])
        self.assertEqual(b['prefix_headroom_bytes'][3][0],25378840)
        self.assertEqual([x['prefix_headroom_bytes'][4][1] for x in (a,b)],[42401792]*2)

    def test_exact_equality_meets_bound(self):
        rec,job=self.data['03.json'],self.report['jobs'][3]
        gap=self.results[1]['prefix_headroom_bytes'][3][0]
        at=P['limits'](rec,job,gap)
        over=P['limits'](rec,job,gap+1)
        self.assertNotIn(3,at['process_chunks_above_target'])
        self.assertIn(3,over['process_chunks_above_target'])
        self.assertEqual(at['latest_possible_start'][0],5)
        self.assertEqual(over['latest_possible_start'][0],3)

    def test_oversized_target(self):
        limits=P['limits'](self.data['02.json'],self.report['jobs'][2],12<<30)
        self.assertEqual(limits['latest_possible_start'],[None,None])
        self.assertEqual(limits['other_sweeps_above_target'],66)

    def test_bad_targets(self):
        for t in (True,0,-1,1.1,None):
            with self.assertRaises(ValueError):
                P['limits'](self.data['03.json'],self.report['jobs'][3],t)

    def test_lost_or_reordered_interval(self):
        for op in (lambda v:v.pop(),lambda v:v.reverse()):
            rec=deepcopy(self.data['02.json'])
            op(rec['sweep_ns'])
            with self.assertRaises(ValueError):
                P['sweep_window'](rec)

    def test_moved_boundary_or_wrong_allocator(self):
        for i in (3,6):
            rec=deepcopy(self.data['02.json'])
            rec['row']['chunk_marks']['marks'][1][i]+=1
            with self.assertRaises(ValueError):
                P['limits'](rec,self.report['jobs'][2])

    def test_counter_identity(self):
        sample=deepcopy(self.data['02.json']['trace']['samples'][0])
        sample['rows']['TOTAL']['dirty_bytes']+=1
        with self.assertRaises(ValueError):
            P['observation'](sample)

    def test_slot_swap(self):
        with self.assertRaises(ValueError):
            P['limits'](self.data['02.json'],self.report['jobs'][3])

    def test_missing_sweep(self):
        rec=deepcopy(self.data['03.json'])
        rec['trace']['missed']=[1]
        with self.assertRaises(ValueError):
            P['limits'](rec,self.report['jobs'][3])


if __name__=='__main__':
    unittest.main()
