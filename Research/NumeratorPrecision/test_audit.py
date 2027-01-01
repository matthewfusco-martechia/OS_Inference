from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).with_name("audit.py")))


class Aggregate(unittest.TestCase):
    def setUp(self):
        self.r, self.p = V["evidence"]()

    def check(self):
        return V["audit"](self.r, self.p)

    def test_decision(self):
        d = self.check()
        self.assertEqual((d["prior"], d["corrected"], d["introduced"], d["different"]),
                         (2661555, 2654308, 1959, 9206))
        self.assertFalse(d["timed"] or d["eligible"])

    def test_one_word(self):
        self.r["chunks"][0]["different"] -= 1
        with self.assertRaises(ValueError):
            self.check()

    def test_equal_digest(self):
        self.r["plain"][0] = self.r["observer"][0] = self.r["stock"][0]
        with self.assertRaises(ValueError):
            self.check()

    def test_suppressed_error(self):
        self.r["status"]["first_scoring_process"] = 0
        with self.assertRaises(ValueError):
            self.check()

    def test_cast(self):
        self.r["two_key"][0]["carry"][2] = 1
        with self.assertRaises(ValueError):
            self.check()

    def test_early_end(self):
        del self.r["events_ns"][-2]
        with self.assertRaises(ValueError):
            self.check()

    def test_guard(self):
        self.r["swaps_delta"][0] = 1
        with self.assertRaises(ValueError):
            self.check()

    def test_previous(self):
        self.p["contexts"][1]["unequal"] += 1
        with self.assertRaises(ValueError):
            self.check()

    def test_exchange(self):
        self.r["chunks"].reverse()
        with self.assertRaises(ValueError):
            self.check()

    def test_branch(self):
        self.r["timing"] = True
        with self.assertRaises(ValueError):
            self.check()
