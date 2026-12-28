"""Small standard-library tests for the affine4 counterexample and cost scenarios."""
import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
p = runpy.run_path(str(HERE / "proof.py"))


class Proof(unittest.TestCase):
    def test_rounding(self):
        bf = p["bf"]
        self.assertEqual(bf(1+1/256), 1)
        self.assertEqual(bf(1+3/256), 1+2/128)
        self.assertEqual(bf(-1/15), -137/2048)
        self.assertRaises(ValueError, bf, float("inf"))

    def test_same_statistics_different_outputs(self):
        data = p["witness"]()
        self.assertEqual(data["shared_sum_dot_and_four_bits"], [0, -1, -1, 0, 0, 0])
        self.assertEqual(data["exact_outputs"], [17/256, 137/2048])
        self.assertEqual(data["after_dot"], 137/2048)
        self.assertEqual(data["minimum_remap_bits"], 12)
        s, b, v = p["levels"](128, 15)
        self.assertEqual([v[i]*2048 for i in data["codes"]], [2048, 1912, 130, -7])
        # Independent packed nibble positions, including the scaled high mask.
        word = 0xfe10
        for i in range(4):
            scale = s/16 if i % 2 else s
            code = (word >> (8*(i//2))) & (240 if i % 2 else 15)
            self.assertEqual(p["bf"](b + code*scale), v[data["codes"][i]])

    def test_grid_and_rank(self):
        row = [i/16 for i in range(16)]
        self.assertEqual(p["grid_bits"](row), 4)
        self.assertEqual(p["rank"]([row, row, [1]*16]), 2)
        self.assertRaises(ValueError, p["levels"], 127, 15)
        self.assertRaises(ValueError, p["grid_bits"], [0]*16)
        result = p["stress"]()
        self.assertEqual(result["rational_rank"], 15)
        counts = result["minimum_grid_bits_histogram"]
        self.assertEqual(sum(counts.values()), 1024)
        self.assertEqual(sum(n for k, n in counts.items() if int(k) > 8), 925)
        self.assertGreater(result["resident_12bit_ffn_bytes"], 12 << 30)

    def test_coverage(self):
        self.assertRaises(ValueError, p["coverage"], 1, 1, 1)
        y = p["coverage"](1, 2, 2)
        self.assertTrue(y["feasible_even_at_full_coverage"])
        self.assertEqual(y["illustrative_independent_group_rate"], 1)
        x = p["coverage"](2, 2, 2)
        self.assertFalse(x["feasible_even_at_full_coverage"])
        self.assertIsNone(x["illustrative_independent_group_rate"])
        self.assertEqual(x["remaining_s_at_full_coverage"], 1)

    def test_frozen(self):
        self.assertEqual(p["report"](), json.loads((HERE / "report.json").read_bytes()))
        self.assertRaises(ValueError, p["read"], HERE / "report.json", "0"*64)


if __name__ == "__main__":
    unittest.main()
