"""Consistency checks on the published observations. No runtime or private receipts."""
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = (ROOT/'observed.json').read_bytes()
ROWS = json.loads(DATA)
LABELS = json.loads((ROOT/'statuses.json').read_bytes())


class Evidence(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(hashlib.sha256(DATA).hexdigest(), '49f4d154ecce6935c164a04d5ea4202bea58e0e84315a24c3674286f79d0d95e')
        self.assertEqual([r['step'] for r in ROWS], [289, 290, 294, 295])
        self.assertEqual(len({r['journal_sha256'] for r in ROWS}), len(ROWS))
        for row in ROWS:
            for key in ('product_sha256', 'journal_sha256'):
                self.assertRegex(row[key], r'^[0-9a-f]{64}$')

    def test_bound_pairs(self):
        for before, after in (ROWS[:2], ROWS[2:]):
            self.assertFalse(before['worker'])
            self.assertEqual(before['compiler_exits'], [0, 0])
            self.assertEqual(before['commands'], 2)
            self.assertEqual((before['wrapper'], before['supervisor']), (0, 0))
            self.assertEqual(before['outcome'], 'build')
            self.assertEqual(before['product_sha256'], after['product_sha256'])
            self.assertTrue(after['worker'])
            self.assertTrue(after['no_group'])
            self.assertEqual(after['commands'], 1)
            self.assertEqual((after['stdout_bytes'], after['stderr_bytes']), (0, 0))
            self.assertTrue(0 < after['launch_to_wait_ns'] <= 5_000_000_000)
        self.assertNotEqual(ROWS[0]['source_sha256'], ROWS[2]['source_sha256'])
        self.assertNotEqual(ROWS[0]['product_sha256'], ROWS[2]['product_sha256'])

    def test_runtime(self):
        def exit_tuple(row):
            return row['outcome'], row['worker_exit'], row['supervisor'], row['wrapper']

        self.assertEqual(exit_tuple(ROWS[1]), ('refusal', 2, 1, 1))
        self.assertEqual(exit_tuple(ROWS[3]), ('refusal', 24, 1, 1))
        self.assertEqual(LABELS[str(ROWS[3]['worker_exit'])], "nonempty environment")

    def test_no_promotion(self):
        for row in ROWS:
            self.assertTrue(row['ac'])
            self.assertEqual(row['swap_delta'], [0, 0])
            self.assertGreaterEqual(row['guards'], 6)
            self.assertGreaterEqual(min(row['cpu_idle_percent']), 65)
            self.assertLessEqual(max(row['gpu_busy_percent']), 15)
            self.assertFalse(row['model'] or row['real_score'] or row['timing_credit'])
