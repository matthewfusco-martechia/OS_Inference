"""Standard-library failures and deterministic public-fixture regression."""
import itertools
import json
from fractions import Fraction as F
from pathlib import Path
import runpy
import unittest

D = Path(__file__).resolve().parent
B = runpy.run_path(str(D/"bulk.py"))
PANEL = B["PANEL"]


class Veto(unittest.TestCase):
    def test_noninteger_scaling_is_allowed(self):
        # Complementary odd factors can cancel in a product ratio.
        # e.g. (131*137) and (137*131) with arbitrary scale, and zeros.
        s = B["signature"]
        for limit in (15, 127):
            a = [s(131,limit),s(137,limit),s(0,limit)]
            b = [s(137,limit),s(131,limit),s(131,limit)]
            self.assertEqual(B["exceptions"]([x*y for x,y in zip(a,b)]),0)
            self.assertEqual(B["exceptions"]([131*137,137*137,0]),1)
        self.assertEqual(s(128,127),1)
        self.assertEqual(s(17,15),17)
        self.assertEqual(s(17,127),1)
        self.assertEqual(s(255,15),17)

    def test_packed_239_witness(self):
        # A=1, B has codes [0,1] with values 1 and 239/256 at each output.
        # Leave the next 48 positions for the remainder of the calibration levels.
        data = PANEL.pack(*([0x3f80]*256+[0x3f80,0x3f6f]*256))
        result = B["census"](data,1)
        for kind in ("fp8","s8"):
            self.assertEqual(result[kind]["vetoed_updates"],512)
            self.assertEqual(result[kind]["min_exception_terms"],4096)
        self.assertEqual(result["u8_common_grid"]["vetoed_updates"],0)

    def test_grid_zero_padding_sign_and_guard(self):
        self.assertTrue(B["too_wide"]([0,1,65026]))
        self.assertFalse(B["too_wide"]([0,3,3*65025]))
        self.assertFalse(B["too_wide"]([0,0]))
        easy = [0x8000,0,0x3f80,0xbf80]*192
        data = PANEL.pack(*easy)
        out = B["census"](data,1)
        self.assertEqual(out["s8"]["vetoed_panels"],0)
        self.assertEqual(out["fp8"]["any_rhs_max_support_histogram"],{"unknown":1})
        for raw in (data[2:],data+data,PANEL.pack(0x7fc0,*easy[1:]),PANEL.pack(0xff80,*easy[1:])):
            with self.assertRaises(ValueError):
                B["census"](raw,1)

    def test_rhs_independent_support_bound(self):
        # The first eight columns are proportional even with distinct prime factors.
        a = [[131,137]*4+[1]*8 for _ in range(16)]
        self.assertEqual(B["support_cap"](a),16)
        a[1][8:] = [137]*8
        self.assertEqual(B["support_cap"](a),8)
        a[5][0] = 0
        self.assertIsNone(B["support_cap"](a))

    def test_exceptions_and_strip_alignment(self):
        for tags in itertools.product((0,1,17,239),repeat=4):
            best = min(sum(t!=0 and t!=tag for t in tags) for tag in (1,17,239))
            self.assertEqual(B["exceptions"](tags),best)
            self.assertEqual(B["mixed"](tags*4,4),16*bool(best))
        self.assertEqual(B["mixed"]([1]*4+[239]*4+[0]*8,4),0)
        self.assertEqual(B["mixed"]([1]*4+[239]*4+[0]*8,8),8)
        with self.assertRaises(ValueError):
            B["mixed"]([1]*16,3)

    def test_budget_integer_and_rejection(self):
        price = B["price_alternatives"]
        groups = [(0,30),(3,2),(10,5)]
        # Required charge 11 reaches all five hot blocks then one colder block.
        exact = price(groups,F(11,2),2)
        self.assertEqual(exact["best_blocks_min"],6)
        self.assertEqual(price(groups,F(13,2),2)["best_blocks_min"],7)
        self.assertFalse(price(groups,F(13,2),2,F(1,100))["reachable"])
        self.assertIsNone(price(groups,14)["best_blocks_min"])
        for args in (([],1), ([(0,10)],1), ([(1,0)],1), (groups,1,1), (groups,1,2,-1)):
            with self.assertRaises(ValueError):
                price(*args)

    def test_source_and_overlap(self):
        key = "Research/ProjectSpeedFrontier/frontier.py"
        with self.assertRaisesRegex(ValueError,"digest"):
            B["frozen"](key,b"print('unexpected')")
        r = B["frozen"](key)
        # Each eligible active command shares nanoseconds once. An unrelated
        # concurrent command excludes the entire interval.
        h = r["spans"]([[0,0,i,0,0,0,0,a,b] for i,a,b in [(1,0,20),(2,4,12),(9,7,11)]])
        self.assertEqual(r["assign"](h,{1,2},True),{1:F(14),2:F(2)})

    def test_replay(self):
        result = B["report"]()
        self.assertEqual(result,json.loads((D/"report.json").read_bytes()))
        self.assertFalse(result["live_eligible"])
        for name,count in (("projection",320),("down",1088),("qk",8)):
            x = result["synthetic"][name]
            for fmt in ("s8","fp8","u8_common_grid"):
                self.assertEqual(x[fmt]["vetoed_panels"],count)
        for n,calls in [("8192",12881756160),("32704",51527024640)]:
            r = result["modeled"][n]
            self.assertEqual(r["padded_k16_calls"],calls)
            self.assertGreater(r["logical_bytes"]["byte_bulk_plus_active_excess_vs_12g"],0)
            self.assertFalse(r["gates"]["original60"]["x2"]["reachable"])
            self.assertEqual(r["gates"]["original60"]["x4"]["reachable"],n=="8192")
            self.assertEqual(r["signed_proxy_sensitivity"]["k4"]
                             ["x2_uniform_meets_30_if_proxy_transfers"],n=="8192")

if __name__ == "__main__":
    unittest.main()
