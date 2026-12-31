from copy import deepcopy
from decimal import Decimal
from pathlib import Path
import runpy
import tempfile
import unittest

R = runpy.run_path(str(Path(__file__).with_name("orders.py")))


class Orders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = R["panel"]()

    def test_exact_panel(self):
        for n, expected in [(8192, ("7.224331464525", "4.1281894083", 15, 1)),
                            (32704, ("37.9788545283", "21.7022025876", 4, 0))]:
            out = R["report"](self.rows, n)
            self.assertEqual((out["targets"]["30"]["ceiling_s"], out["targets"]["60"]["ceiling_s"],
                              out["correct_fields"], out["exact_tasks"]), expected)
            self.assertEqual(out["matched_pairs"], 4)
            self.assertEqual(out["unique_tasks"], 2)
            self.assertIsNone(out["natural_completion_rate"])
            self.assertFalse(any(out["timing_only"].values()) or out["promotion"])

    def test_order_denominators(self):
        for n, values in [(8192, (13.27697018, 25.62010724)), (32704, (15.56071077, 18.14863297))]:
            out = R["report"](self.rows, n)
            for label, expected in zip(("original_first", "current_first"), values):
                row = out["orders"][label]
                self.assertEqual(row["pairs"], 2)
                self.assertEqual(row["wins"], 2)
                self.assertAlmostEqual(float(row["reduction_pct"]), expected, places=7)

    def test_thresholds(self):
        require = R["timing_only"]
        for pct in (30, 60):
            base = 10**18
            line = base * (100-pct) // 100
            self.assertTrue(require(base, line)[str(pct)])
            self.assertFalse(require(base, line+1)[str(pct)])
        for v in (True, 0, -1, 1.0):
            self.assertRaises(ValueError, require, 2, v)
        self.assertRaises(ValueError, R["ns"], Decimal("4.1281894083"))

    def test_controls(self):
        key = "dictionary-current-8192-1"
        for k, v in (("reused_tokens", 1), ("completed", False), ("swapouts_pages", 1),
                     ("ttft_s", 0), ("peak_gib", 12), ("correct_positions", 6), ("arm", "original"),
                     ("token_ids", []), ("prompt_sha256", "0"*64)):
            data = deepcopy(self.rows)
            data[key][k] = v
            self.assertRaises(ValueError, R["report"], data, 8192)
        data = dict(self.rows)
        data.pop(key)
        self.assertRaises(ValueError, R["report"], data, 8192)

    def test_pairing(self):
        items = list(self.rows.items())
        for i, j in [(2, 3), (2, 4), (12, 14), (2, 7)]:
            bad = items[:]
            bad[i], bad[j] = bad[j], bad[i]
            self.assertRaises(ValueError, R["report"], dict(bad), 8192 if i < 10 else 32704)

    def test_digest(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d).resolve() / "example"
            f.write_bytes(b"untrusted")
            self.assertRaises(ValueError, R["pinned"], f, R["INDEX"])


if __name__ == "__main__":
    unittest.main()
