from pathlib import Path
import runpy
import unittest

M = runpy.run_path(str(Path(__file__).with_name("windows.py")))


class Windows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = M["analyze"]()

    def test_startup_unknown(self):
        self.assertEqual(self.result["startup"], dict(interval_ns=953836083,
                         observer_ns=0, inside=[], straddling=[]))
        self.assertEqual(self.result["first_begin_minus_pre_generation_ns"], 61001583)
        self.assertIsNone(self.result["interrupted_phase_coverage"])
        self.assertFalse(self.result["qualified"])

    def test_complete_intervals(self):
        self.assertEqual(self.result["generation_and_audit"], dict(interval_ns=11470197625,
                         observer_ns=342066375, inside=list(range(13)), straddling=[]))
        self.assertEqual(self.result["terminal_hold"], dict(interval_ns=302802958,
                         observer_ns=26656708, inside=[13], straddling=[]))

    def test_final_counter_directions(self):
        diff = self.result["last_minus_penultimate_bytes"]
        self.assertEqual(diff["mapped_wired"], 0)
        self.assertLess(diff["wired_other"], 0)
        self.assertEqual(diff["estimate"], 459328)

    def test_straddling_is_explicit(self):
        samples = [dict(start_ns=begin, at_ns=begin+1, end_ns=begin+2)
                   for begin in (1, 4, 7, 10, 13)]
        self.assertEqual(M["coverage"](samples, 5, 11), dict(interval_ns=6,
                         observer_ns=4, inside=[2], straddling=[1, 3]))
        self.assertEqual(M["coverage"](samples, 3, 4)["observer_ns"], 0)

    def test_missing_or_invalid_boundaries(self):
        row = dict(start_ns=1, at_ns=2, end_ns=3)
        for samples in ([row, row], [dict(row, at_ns=False)], [dict(row, end_ns=1)]):
            with self.assertRaises(ValueError):
                M["coverage"](samples, 0, 5)
        with self.assertRaises(ValueError):
            M["coverage"]([row], 1, 1)
