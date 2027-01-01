"""Pure public record replay and counterexamples for the descriptive join."""
from pathlib import Path
import runpy
import unittest

A = runpy.run_path(str(Path(__file__).with_name("align.py")))
normalize, align = A["normalize"], A["align"]


class Sampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = A["report"]()

    def test_public_classifications_and_bounds(self):
        self.assertEqual(self.data["decision"], "hold")
        self.assertFalse(self.data["qualified"] or self.data["mitigation_measured"])
        self.assertEqual(self.data["system_wired_delta_bytes"],
                         dict(before_stamp=248840192, after_stamp=247398400, last=247480320))
        self.assertEqual(self.data["overlapping_relative_windows"], list(range(1, 7)))
        self.assertEqual(self.data["largest_end_gap_ns"], 48475376)

    def test_truncation_changes_sign(self):
        interrupted = self.data["interrupted_nine_max"]
        self.assertEqual(interrupted - self.data["fresh_first_nine_max"], 8650800)
        self.assertEqual(interrupted - self.data["fresh_all_max"], -28213944)
        self.assertEqual(self.data["fresh_only_tail"], 5)

    def test_deltas_cover_every_position(self):
        rows = self.data["sample_deltas"]
        self.assertEqual([r["index"] for r in rows], list(range(1, 10)))
        self.assertEqual([r["mapped_wired"] for r in rows], [5354389504]*2+[8307916800]*7)
        self.assertEqual([r["estimate_delta"] for r in rows],
                         [750026800, 25362480, 66093104, 8634416, 8634416,
                          8634416, 8699952, 276660272, 8650800])
        self.assertTrue(all(r["other_resident_delta"] == r["estimate_delta"] for r in rows))
        self.assertTrue(any(r["other_wired_delta"] < 0 for r in rows))

    def test_estimator_branches(self):
        self.assertEqual(normalize(1, 2, [10, 20, 9, 2, 0])["estimate"], 20)
        self.assertEqual(normalize(1, 2, [30, 20, 9, 2, 0])["estimate"], 30)
        self.assertEqual(normalize(1, 2, [30, 20, 9, 12, 0])["estimate"], 33)
        for bad in ([10, 20, 11, 2, 0], [10, 20, 9, 21, 0], [10, 20, 9, 2, False],
                    [10, 20, 9, 2, 1]):
            with self.assertRaises(ValueError):
                normalize(1, 2, bad)

    def setUp(self):
        self.x = [normalize(j-1, j, [20, 20, 4, 5, 0]) for j in range(10, 150, 10)]
        self.y = [dict(t) for t in self.x[:9]]

    def test_requires_complete_streams(self):
        for x, y in ((self.x[:-1], self.y), (self.x, self.y[1:]), (self.x, self.y[::-1])):
            with self.assertRaises(ValueError):
                align(x, y)

    def test_nearest_and_tie(self):
        for end in (15, 17):
            self.y[0].update(begin=end-1, end=end)
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                align(self.x, self.y)

    def test_no_remapping(self):
        self.y[3]["mapped_wired"] += 1
        with self.assertRaisesRegex(ValueError, "mapped wiring"):
            align(self.x, self.y)
