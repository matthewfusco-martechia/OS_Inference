"""Offline mutation tests. No operator or device imports."""
from pathlib import Path
import runpy
import unittest

m = runpy.run_path(str(Path(__file__).with_name('replay.py')))


class Admission(unittest.TestCase):
    def fail_edit(self, path, value):
        x = m['evidence']()
        p = x
        for part in path[:-1]:
            p = p[part]
        p[path[-1]] = value
        with self.assertRaises(ValueError):
            m['replay'](x)

    def test_replay(self):
        r = m['replay'](m['evidence']())
        self.assertEqual(r['decision'], 'hold_fallback_gpu')
        self.assertFalse(r['complete'])
        self.assertEqual(r['memory'], dict(samples=14, sampled_peak_bytes=10194290320,
                         mlx_peak_bytes=9640897178, last_lag_ns=367120208, max_combined_bytes=0))
        self.assertEqual(r['last_minus_survey_bytes']['Pages free'], [-1165836288, -1117454336])

    def test_guard(self):
        self.fail_edit(('admission','cpu_idle_pct',1,0), 64)
        self.fail_edit(('admission','gpu_busy_pct',4), 16)
        self.fail_edit(('admission','window_free_pct',0), 31)
        self.fail_edit(('model_memory','swap_delta',0), 4)
        self.fail_edit(('model_memory','peak_mlx_bytes'), 12 << 30)
        self.fail_edit(('builds',0,'held'), False)

    def test_peak(self):
        self.assertEqual(m['peak']([10,4,1,3,0]), 12)
        for row in ([1,1,2,1,0], [12<<30,0,0,0,0], [1,1,0,2,0], [1,1,0,0,False]):
            with self.assertRaises(ValueError):
                m['peak'](row)
        self.fail_edit(('model_memory','peak_process_bytes'), 1)
        self.fail_edit(('model_memory','samples',13,'bytes',0), 12<<30)

    def test_endpoint(self):
        for key, val in [('sample',12), ('sample',True), ('stdout_ns',13200000000),
                         ('checked_ns',13000000000), ('exit_ns',15000000000), ('release_ns',0)]:
            self.fail_edit(('endpoint',key),val)
        self.fail_edit(('model_memory','phases_ns',5), 13018112001)
        self.fail_edit(('model_memory','rss_high_bytes',5), 1)
        self.fail_edit(('model_memory','samples',3,'at_ns'), 1000)

    def test_exact(self):
        for key in ('correct_answers','active_matches','full_id_matches','strict_stops'):
            self.fail_edit(('result','answer_checks',key),0)
        self.fail_edit(('result','processed'),8191)
        self.fail_edit(('result','reused'),1)
        self.fail_edit(('result','audit'),1)
        self.fail_edit(('result','output_ids'),63)
        self.fail_edit(('selected_limit_bytes',),192<<20)

    def test_no_promotion(self):
        for key, val in [('status','passed'),('independent_code',0),('wrapper',0),('spent',2),
                         ('latency_claim',True),('stock_acceptance',True),('supervisor',False)]:
            self.fail_edit(('closure',key),val)
        self.fail_edit(('fallback','gpu_busy_pct'),0)
        self.fail_edit(('fallback','reasons'),[])
        self.fail_edit(('fallback','launched'),True)
        self.fail_edit(('fallback','observed_rows'),1)
        self.fail_edit(('scope','power'),'battery')
        self.fail_edit(('pages_16k','last','Pages free'),[100,99])


if __name__ == '__main__':
    unittest.main()
