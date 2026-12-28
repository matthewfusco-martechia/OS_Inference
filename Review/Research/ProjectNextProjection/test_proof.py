"""Pure CPU checks for the rank-seven feasibility screen."""
from pathlib import Path
import runpy
import unittest

D = runpy.run_path(str(Path(__file__).with_name("proof.py")))


class Tests(unittest.TestCase):
    def test_collision_even_with_exact_preadds(self):
        base = D["collision"](0.)
        lost = D["collision"](2.**-25)
        self.assertEqual(base["seven_fp32"], lost["seven_fp32"])
        self.assertEqual(lost["normal_bf16"], ["b300","3300","0000","0000"])
        self.assertEqual(base["normal_bf16"], lost["candidate_bf16"])
        # A full FP32 spacing above 1 must survive, unlike the quarter spacing.
        keep = D["collision"](2.**-23)
        self.assertNotEqual(keep["seven_fp32"], base["seven_fp32"])
        self.assertEqual(keep["normal_bf16"], keep["candidate_bf16"])
        with self.assertRaises(ValueError):
            D["collision"](1.000001)

    def test_guards(self):
        self.assertEqual(D["fixture"](False)["exact_blocks"], 8)
        mixed = D["fixture"](True)
        self.assertEqual(mixed["exact_blocks"], 0)
        self.assertEqual(sum(mixed["failed_preadds"]), 5024)
        with self.assertRaises(ValueError):
            D["weight"](2)

    def test_goals_and_coverage(self):
        result = D["report"]()
        self.assertFalse(result["advance"])
        for n,depth,ops in (("8192",2,211028929413120), ("32704",3,842544143400960)):
            row = result["lengths"][n]
            self.assertEqual(row["projection_ops"], ops)
            levels = row["levels"]
            self.assertGreater(min(levels[str(depth-1)]["ideal_s"]),row["goal30_s"])
            self.assertLess(max(levels[str(depth)]["ideal_s"]),row["goal30_s"])
            self.assertGreater(min(levels[str(depth)]["after_attempt_coverage_pct"]),91)
            self.assertGreater(levels[str(depth)]["padded_within_k16_ratio"],3)

    def test_intervals_and_missing_command(self):
        intervals = [[0]*7+[a,b] for a,b in ((7,9),(2,8),(1,4),(10,12))]
        self.assertEqual(D["union_ns"](intervals),10)
        data = D["load"](D["ROOT"])
        rows = data[D["TRACE"].format(8192,8192)]["rows"]
        rows.pop(next(i for i,r in enumerate(rows) if r[2] == 7))
        with self.assertRaisesRegex(ValueError, "missing projection"):
            D["budget"](data,8192,2048)


if __name__ == "__main__":
    unittest.main(verbosity=2)
