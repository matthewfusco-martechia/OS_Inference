import runpy
import unittest
from pathlib import Path

A = runpy.run_path(str(Path(__file__).with_name("audit.py")))


class Fixture(unittest.TestCase):
    def setUp(self):
        self.r, self.s = A["read"]()

    def reject(self):
        self.assertRaises(ValueError, A["audit"], self.r, self.s)

    def test_valid(self):
        self.assertFalse(A["audit"](self.r, self.s)["live_eligible"])

    def test_guard(self):
        self.r["guards"] = 28
        self.reject()

    def test_claim(self):
        for field in ("collector_executed", "transport", "live_model"):
            self.r[field] = True
            self.reject()
            self.r[field] = False

    def test_both(self):
        self.r["vectors"].pop()
        self.reject()

    def test_frame(self):
        self.r["fixture_bytes"] += 1
        self.reject()

    def test_order(self):
        self.r["command_intervals_ns"][1][0] = 0
        self.reject()

    def test_omit(self):
        self.r["command_intervals_ns"].pop()
        self.reject()

    def test_failure(self):
        self.r["exit_codes"][-1] = False
        self.reject()

    def test_drift(self):
        self.s += b" "
        self.reject()

    def test_admission(self):
        self.r["admission"][0][1] = 16
        self.reject()

    def test_pressure(self):
        self.r["swap_changes"][0] = 1
        self.reject()

    def test_controls(self):
        self.r["natural"] = 1
        self.reject()

    def test_maps(self):
        self.r["disabled_maps"].reverse()
        self.reject()


if __name__ == "__main__":
    unittest.main()
