import runpy
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
A = runpy.run_path(str(HERE/'audit.py'))


class TestIncomplete(unittest.TestCase):
    def setUp(self):
        self.doc = A['read'](HERE/'observed.json', A['OBS'])

    def reject(self):
        with self.assertRaises(ValueError):
            A['summarize'](self.doc)

    def test_partial_control(self):
        self.assertEqual(A['replay'](), dict(control_edges=50, min_original_ticks=458958,
            min_added_ticks=201667, first_gap_ticks=635917, elapsed_comparisons=0,
            selected_failure=None, decision='reject_block_clock', performance_eligible=False))

    def test_same_tick_and_unknown(self):
        f = A['failed_checks']
        self.assertIsNone(f(None))
        self.assertEqual(f([1, 2, 2, 3]), [])
        self.assertEqual(f([1, 1, 2, 3]), ['issue'])
        self.assertEqual(f([1, 3, 2, 3]), ['order'])
        self.assertEqual(f([1, 2, 3, 3]), ['confirmation'])
        self.assertEqual(f([3, 3, 2, 1]), ['issue', 'order', 'confirmation'])

    def test_bad_clock_types(self):
        for stamps in [[True, 2, 3, 4], [1, 2, 3, 2**64], [0, 1, 2, 3], [1, 2]]:
            with self.assertRaises(ValueError):
                A['failed_checks'](stamps)

    def test_reorder(self):
        self.doc['record']['gaps'].reverse()
        self.reject()

    def test_negative(self):
        self.doc['record']['gaps'][0][1] = -1
        self.reject()

    def test_ledger(self):
        self.doc['record']['ledger'] = 'f'*64
        self.reject()

    def test_hold_survives_offline_success(self):
        self.doc['failure']['acceptance_exit'] = 0
        self.reject()

    def test_cannot_infer_tied_timestamp(self):
        self.doc['failure']['raw_stamps'] = [1, 2, 3, 3]
        self.reject()

    def test_no_model_claims(self):
        self.doc['claims']['quality'] = True
        self.reject()

    def test_incomplete_coverage(self):
        self.doc['monitor']['full'] = True
        self.reject()

    def test_partial_memory_limit(self):
        self.doc['monitor']['bytes'][0] = self.doc['monitor']['partial_peak_bytes'] = 12 << 30
        self.reject()

    def test_crossed_refusal(self):
        self.doc['before']['ticket'] = True
        self.reject()

    def test_missing_sample(self):
        self.doc['monitor']['age_ns'].pop()
        self.reject()

    def test_changed_build(self):
        self.doc['build']['libraries'].reverse()
        self.reject()
