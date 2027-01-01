"""Test timing, attribution and rejection on CPU only."""
from pathlib import Path
from copy import deepcopy
import runpy
import unittest
import xml.etree.ElementTree as ET


HERE = Path(__file__).resolve().parent
a = runpy.run_path(str(HERE / 'audit.py'))
D = a['read'](HERE / 'observed.json', a['PIN'])


class Cost(unittest.TestCase):
    def reject(self, cases):
        for path, val in cases:
            with self.subTest(path=path, value=val):
                d = deepcopy(D)
                p = d
                for key in path[:-1]:
                    p = p[key]
                p[path[-1]] = val
                with self.assertRaises(ValueError):
                    a['audit'](d)

    def test_replay(self):
        r = a['audit'](D)
        self.assertEqual([x['delta_ns'] for x in r['pairs']], [179489250, 173008916])
        self.assertEqual(r['peak_bytes'], 2700609912)
        self.assertEqual(r['decision'], 'reject_elapsed')

    def test_guards(self):
        self.reject([(('before', 'launched'), True), (('before', 'swap_delta', 0), 0),
                     (('admission', 0, 0, 1), 64), (('admission', 1, 1), 16),
                     (('swap_delta', 1), 4), (('exits', 1), False),
                     (('survey', 'steady_ns'), 1), (('ac',), False)])

    def test_binding(self):
        self.reject([(('order', 1), 'control'), (('comparison', 1, 'control'), 0),
                     (('chunks', 1), 2044), (('windows', 1, 'waves'), 52),
                     (('windows', 3, 'index'), 2)])

    def test_parity(self):
        self.reject([(('checks', 'matched_plane_digests'), 343), (('checks', 'confirmed'), 207),
                     (('checks', 'dependencies'), 199),
                     (('checks', 'margins', 3, 'original_min_ticks'), -1),
                     (('checks', 'internal_casts'), True)])

    def test_host_accounting(self):
        self.reject([(('windows', 0, 'phase_ns', 'prepare'), 0),
                     (('windows', 3, 'wait_by_block_ns', 'down'), 0),
                     (('comparison', 1, 'elapsed_delta_ns'), -1),
                     (('outside_span_combined_ns',), 0), (('between_windows_ns', 0), 0)])

    def test_device_accounting(self):
        self.reject([(('windows', 0, 'span_ticks'), 0),
                     (('windows', 1, 'overlap_fraction', 0), 0),
                     (('comparison', 0, 'ready_pairs', 1, 'ceiling_ticks'), 0),
                     (('comparison', 0, 'ready_pairs', 2, 'jobs'), [1, 2]),
                     (('comparison', 1, 'ready_pairs', 5, 'relay_intersection_ticks'), 0)])

    def test_memory(self):
        self.reject([(('logical', 'relay', 'activation_bytes'), 84557168640),
                     (('sample_clocks_ns', 2), 1), (('peak',), 0),
                     (('sample_bytes', 7, 1), 12 << 30)])

    def test_no_promotion(self):
        for k in ('model', 'speed_credit', 'eligible'):
            self.reject([((k,), True)])
        self.reject([(('decision',), 'pass'), (('physical_read_bytes',), 0),
                     (('checks', 'simultaneous_issue'), True)])

    def test_chart(self):
        actual = runpy.run_path(str(HERE / 'chart.py'))['chart'](D)
        ET.fromstring(actual)
        self.assertEqual((HERE / 'time.svg').read_bytes(), (actual+'\n').encode())
