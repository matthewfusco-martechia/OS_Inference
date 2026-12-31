from pathlib import Path
import json
import unittest


class Witness(unittest.TestCase):
    def test_counts_and_status(self):
        r = json.loads(Path(__file__).with_name("witness.json").read_bytes())
        self.assertEqual(r["result"], dict(ok=True, passes=3, coefficients=64*128,
            prefixes=123*64*8, final_fp32=123*64*2, final_bf16=123*64*3))
        self.assertEqual((r["outer_exit"], r["child_exit"]), (0, 0))
        self.assertIs(r["contained"], True)
        self.assertIs(r["swaps_unchanged"], True)
        self.assertGreaterEqual(r["samples"], 2)
        self.assertTrue(0 < r["sampled_peak_bytes"] < 12 << 30)
        self.assertIs(r["timing_eligible"], False)


if __name__ == "__main__":
    unittest.main()
