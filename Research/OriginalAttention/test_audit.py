"""Changing a reported fact without changing the linked inputs must fail."""
from pathlib import Path
import runpy
import unittest

A = runpy.run_path(str(Path(__file__).with_name("audit.py")))


class Aggregate(unittest.TestCase):
    def setUp(self):
        self.d, self.p = A["evidence"]()

    def reject(self):
        self.assertRaises(ValueError, A["audit"], self.d, self.p)

    def test_scope(self):
        result = A["audit"](self.d, self.p)
        self.assertEqual(result["recovered"], 9206)
        self.assertFalse(result["eligible"])
        self.assertEqual(result["unexplained"], 4)

    def test_promote(self):
        for field in ("service", "timing", "model", "qualified", "intermediate_approval"):
            self.d[field] = True
            self.reject()
            self.d[field] = False

    def test_previous(self):
        self.p["chunks"][0]["different"] -= 1
        self.reject()

    def test_wrong_registration(self):
        self.d["shader"] = self.p["shader"]
        self.reject()

    def test_old_verifier(self):
        self.d["build"]["first_check"] = 0
        self.reject()

    def test_long_wait(self):
        self.d["events_ns"][-2][1] += 10**9
        self.reject()

    def test_clock(self):
        self.d["events_ns"][-4][1] = False
        self.reject()

    def test_omitted_poll(self):
        self.d["events_ns"].pop(4)
        self.reject()

    def test_first(self):
        self.d["chunks"][0]["first"] = [0, 0, 0]
        self.reject()

    def test_bool(self):
        self.d["chunks"][0]["introduced"] = False
        self.reject()

    def test_fresh(self):
        self.d["chunks"][1]["introduced"] = 1
        self.reject()

    def test_lost(self):
        self.d["observer"][1] = self.p["plain"][1]
        self.reject()

    def test_exit(self):
        self.d["exits"]["reap"] = 1
        self.reject()

    def test_stop(self):
        self.d["swaps_delta"] = [4, 0]
        self.reject()

    def test_admission(self):
        self.d["cpu"][1][1] = 64
        self.reject()

    def test_link(self):
        self.d["trace"]["bf16_stores"] -= 1
        self.reject()

    def test_panel(self):
        self.d["sites"][0]["panels"][0]["matches"] = ["chop_once"]
        self.reject()

    def test_nontrivial(self):
        self.d["sites"][0]["panels"][1]["nonzero_term"] = True
        self.reject()

    def test_coordinates(self):
        self.d["sites"][1]["coordinate"][2] += 1
        self.reject()

    def test_history(self):
        self.d["sites"][-1]["earlier_keys"] = 0
        self.reject()

    def test_reconstructed(self):
        self.d["two_key"][0]["observed"]["rtz"] = 1
        self.reject()

    def test_wrong_pin(self):
        self.assertRaises(ValueError, A["load"], Path(__file__).with_name("observed.json"), A["PRIOR"])


if __name__ == "__main__":
    unittest.main()
