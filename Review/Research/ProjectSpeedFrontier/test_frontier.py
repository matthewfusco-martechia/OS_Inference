"""Independent small fixtures. Does not stage or launch a reader."""
from fractions import Fraction as F
from pathlib import Path
import runpy
import unittest


P = runpy.run_path(str(Path(__file__).with_name("frontier.py")))


def row(stage, a, b):
    return [0,0,stage,2048,0,0,0,a,b]


def brute(c, o, b, r, h):
    choices = [(c, 0)]
    if r:
        choices.extend((h+max(F(c*(b-k),b), F(o*k,b)/r), k) for k in range(1,b+1))
    return min(choices)


class TestFrontier(unittest.TestCase):
    def test_union_is_not_sum(self):
        hist = P["spans"]([row(1,0,8),row(4,4,10),row(0,6,8),row(1,10,12)])
        self.assertEqual(sum(hist.values()), 12)
        self.assertEqual(P["assign"](hist,(1,4),False), {1:8,4:4})
        self.assertEqual(P["assign"](hist,(1,4),True), {1:7,4:3})
        self.assertEqual(P["assign"](hist,(1,),True), {1:6})
        with self.assertRaises(ValueError):
            P["spans"]([row(1,2,2)])

    def test_discrete_optimum_including_bypass(self):
        for blocks in (8,16,80,272):
            for rate in (0, F(1,8), 1, F(11,7), 32, 9999):
                for h in (0,15,500):
                    args = (F(295,3), 473, blocks, rate, h)
                    self.assertEqual(P["split"](*args), brute(*args))

    def test_minimum_independently_enumerated(self):
        terms = [(95,450,7,3),(105,1150,4,9)]
        self.assertIsNone(P["minimum"](terms,12))
        self.assertEqual(P["minimum"](terms,200),(0,[0,0]))
        for limit in (13,41,123,184):
            rate, slots = P["minimum"](terms,limit)
            costs = [brute(c,o,b,F(rate,1000),h) for c,o,b,h in terms]
            self.assertEqual([x[1] for x in costs],slots)
            self.assertLessEqual(sum(x[0] for x in costs),limit)
            slower = sum(brute(c,o,b,F(rate-1,1000),h)[0] for c,o,b,h in terms)
            self.assertGreater(slower,limit)

    def test_prefix_certificate_scope(self):
        bound = P["prefix_bound"]
        self.assertIsNone(bound({},320,5120))
        self.assertEqual(bound({1:5120},320,5120),0)
        self.assertEqual(bound({1:2,3:4},4,4),F(1,4))
        self.assertEqual(bound({2:4},4,4),F(3,16))
        for bad in ({2:4,3:3},{0:1},{1:5},{1:True},{5:2}):
            with self.assertRaises(ValueError):
                bound(bad,4,4)
        # Two legal group-64 weight rows use the same codes but different
        # coefficients. The first nonzero product already distinguishes them.
        codes = [1]+[0]*63
        def decoded(scale):
            return [v*scale for v in codes]
        self.assertNotEqual(decoded(1)[:16],decoded(2)[:16])
        # Identical suffixes alone cannot repair different entering accumulators.
        self.assertEqual(decoded(1)[16:], decoded(2)[16:])
        self.assertNotEqual(sum(decoded(1)),sum(decoded(2)))

    def test_no_extra_work_or_wrong_pair(self):
        pair = P["read"](P["PROFILE"].format(8192))
        trace = P["read"](P["TRACE"].format(8192))
        rows = trace["rows"]
        item = next(r for r in rows if r[2]==7)
        for bad in (rows+[item], [r for r in rows if r is not item]):
            with self.assertRaises(ValueError):
                P["profile"](8192,dict(trace, rows=bad),pair)
        with self.assertRaises(ValueError):
            P["profile"](8192, trace, dict(pair,power="Battery Power"))
        with self.assertRaises(ValueError):
            P["read"](P["AC"],b"{}")

    def test_archived_decision(self):
        evidence = P["report"]()
        self.assertIsNone(evidence["prefix_census"])
        for n, pair in evidence["lengths"].items():
            r = int(n)-1
            ops = sum(v["useful_ops"] for v in pair["measured"].values())
            self.assertEqual(ops, 39*r*(2*330301440 + 2*5120*(r+1)))
            self.assertGreater(pair["hot_only_s"],pair["goals_s"]["original30"])
            self.assertEqual(pair["measured"]["qkv"]["useful_tops"],
                             29.3492 if n=="8192" else 29.9213)
            e = pair["scenarios"]["exclusive"]
            self.assertIsNone(e["attention"]["original60"])
            self.assertEqual(e["joint"]["original60"]["extra_50us"],
                             36.851 if n=="8192" else 38.016)
            for label, area in e.items():
                a = area["original30"]
                self.assertGreaterEqual(a["extra_50us"],a["extra_0us"])
                self.assertGreaterEqual(area["hot_plus_remaining_s"] if label=="joint"
                                        else pair["ac_s"]["current"], pair["hot_only_s"])
            x = pair["common_ffn_sensitivity"]
            self.assertEqual(x["extra_packed_weight_bytes"],39*9*(1152*5120*2+320*17408)//16)
            self.assertGreater(x["saved_pct_by_primary_delay_pct"]["0"],3)
            self.assertLess(x["saved_pct_by_primary_delay_pct"]["2"],3)


if __name__ == "__main__":
    unittest.main()
