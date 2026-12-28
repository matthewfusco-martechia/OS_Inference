"""Read-only falsification checks. No model, Metal or test fixtures on disk."""
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


D = runpy.run_path(str(Path(__file__).with_name("maxima.py")))


class Maximum(unittest.TestCase):
    def test_lane_orientation_and_prior(self):
        # Move a unique winner through all 512 score positions. Test all
        # 32 receiving lanes, both rows per lane and both fragments.
        for col in range(32):
            for lid in range(32):
                for slot in (0, 1):
                    row, _ = D["lane"](lid, slot)
                    local = [[], []]
                    for f in range(2):
                        for flip in (0, 1, 8, 9):
                            i, j = D["lane"](lid ^ flip, slot)
                            self.assertEqual(row, i)
                            first = 16*f + j
                            local[f].append(1. if first <= col < first+4 else -2.)
                    self.assertEqual(sum(x == 1 for sub in local for x in sub), 1)
                    for fn in (D["original"], D["merged"]):
                        self.assertEqual(fn(*local, -1.), 1.)
                        self.assertEqual(fn(*local, 2.), 2.)

    def test_word_guard(self):
        # Both signs of the normal/subnormal and finite/infinite boundaries.
        for sign in (0, 0x80000000):
            for bits in (0, 1, 0x007fffff, 0x7f800000, 0x7fa00001, 0x7fffffff):
                self.assertFalse(D["normal"](sign | bits))
            for bits in (0x00800000, 0x3f800000, 0x7f7fffff):
                self.assertTrue(D["normal"](sign | bits))
        group = [[D["word"](-1.)]*6 for _ in range(32)]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            D["admit"](group[:31])
        group[31][5] = 0
        self.assertFalse(D["admit"](group))

    def test_signed_zero(self):
        # Physical lanes 0, 1, 8, 9 own these four local maxima for row zero.
        a = [-1., -0., -1., -1.]
        b = [0., -1., -1., -1.]
        group = [[D["word"](-1.)]*6 for _ in range(32)]
        for lane, x, y in zip((0, 1, 8, 9), a, b):
            group[lane][:2] = [D["word"](x), D["word"](y)]
        fn = D["merged"] if D["admit"](group) else D["original"]
        self.assertEqual(D["word"](fn(a, b, -1.)), 0x80000000)
        self.assertEqual(D["word"](D["merged"](a, b, -1.)), 0)

    def test_inputs_and_attribution(self):
        with patch.dict(D["PINS"], {D["TRACE"]: "0"*64}):
            with self.assertRaisesRegex(ValueError, "Changed study"):
                D["report"]()
        with self.assertRaisesRegex(ValueError, "Changed study"):
            D["report"](Path(__file__))
        read = lambda k: json.loads((D["ROOT"]/D[k]).read_bytes())
        trace = read("TRACE")
        first = next(r for r in trace["rows"] if r[:3] == [2, 0, 0])
        first[1] = 1
        with self.assertRaisesRegex(ValueError, "overlap"):
            D["clocks"](trace, read("BUDGET"))

    def test_report(self):
        r = D["report"]()
        self.assertEqual(r, json.loads(Path(__file__).with_name("report.json").read_bytes()))
        self.assertEqual(r["arithmetic"]["normal_grid_cases"], 3**9)
        self.assertEqual(r["arithmetic"]["rejected_group_cases"], 7*6*32)
        q = r["logical_counts"]
        self.assertEqual(q["eligible_simd_visits_before_guard"] + q["padded_simd_visits_excluded"],
                         q["full_slab_threadgroup_visits"]*4)
        self.assertEqual(q["max_lane_shuffles_removed"], 205901230080)
        self.assertEqual(r["timing"]["next_chunk_input_overlap_ns"], 348493709)
        for x in r["conditional"].values():
            self.assertLess(x["helper_gap_pct_of_resident"],
                            x["required_row_max_share_pct_for_ten_pct_operator"])
            self.assertGreater(x["zero_resident_floor_s"], x["goal_sixty_s"])


if __name__ == "__main__":
    unittest.main()
