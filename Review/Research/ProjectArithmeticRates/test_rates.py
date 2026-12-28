"""Portable replay, arithmetic checks and synthetic evidence faults."""
from fractions import Fraction
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


R = runpy.run_path(str(Path(__file__).with_name("rates.py")))


class Rates(unittest.TestCase):
    def test_counts(self):
        for n, width in ((8192, 2048), (32704, 2044)):
            # Independently accumulate all chunk seams, valid rows and roles.
            roles = (5120, 1024, 1024, 5120, 17408, 17408)
            down = other = pairs = 0
            for start in range(0, n-1, width):
                m = min(width, n-1-start)
                down += 2*39*m*17408*5120
                other += sum(2*39*m*5120*cols for cols in roles)
                pairs += sum(range(start+1, start+m+1))
            result = R["work"](n)
            self.assertEqual(result["proj5120"], other)
            self.assertEqual(result["down17408"], down)
            for key in ("qk_chain4096", "pv_chain4096"):
                self.assertEqual(result[key], pairs*2*39*40*128)
        with self.assertRaises(ValueError):
            R["work"](32768)

    def test_gpu_median(self):
        plan, rows = R["trials"]("square-01")
        rates = list(R["medians"]("square-01", plan, rows))
        self.assertEqual(rates[1][1], Fraction(85899345920*2, 5278375*1000))
        # Host timing is a separate clock. An extreme GPU sample alone
        # must not win a class if its arm's median did not improve.
        series = rows[0]["trials"]
        min((t for t in series if t[0] == 1), key=lambda t:t[1])[1] = 1
        for t in series:
            t[2] *= 2
        self.assertEqual(rates, list(R["medians"]("square-01", plan, rows)))
        series[0][0] = 1
        with self.assertRaisesRegex(ValueError, "reordered"):
            list(R["medians"]("square-01", plan, rows))

    def test_changed_inputs(self):
        with patch.dict(R["PINS"], {R["AC"]: "0"*64}):
            with self.assertRaisesRegex(ValueError, "digest"):
                R["report"]()
        plan, rows = R["trials"]("hot-01")
        rows[-1]["source"] = "1"*64
        with self.assertRaisesRegex(ValueError, "source"):
            list(R["medians"]("hot-01", plan, rows))
        plan, rows = R["trials"]("collective-01")
        plan["settings"]["shapes"][0]["k"] //= 2
        with self.assertRaisesRegex(ValueError, "coverage"):
            list(R["medians"]("collective-01", plan, rows))

    def test_replay_and_cost(self):
        report = R["report"]()
        self.assertEqual(report, json.loads(Path(__file__).with_name("report.json").read_bytes()))
        lengths = report["lengths"]
        for key, value in (("8192", 7.37285104139), ("32704", 39.27477801752)):
            row = lengths[key]
            self.assertAlmostEqual(row["cumulative_s"], value)
            self.assertAlmostEqual(sum(row["by_class_s"].values()), value)
            self.assertLess(row["single_fastest_s"], row["cumulative_s"])
            self.assertGreater(row["targets"]["30"]["excess_s"], 0)
            self.assertGreater(row["targets"]["60"]["excess_s"], 0)
        self.assertLess(lengths["8192"]["targets"]["30"]["single_fastest_excess_s"], 0)
        self.assertGreater(lengths["32704"]["targets"]["30"]["single_fastest_excess_s"], 0)


if __name__ == "__main__":
    unittest.main()
