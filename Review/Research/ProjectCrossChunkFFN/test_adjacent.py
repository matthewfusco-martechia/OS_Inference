"""Offline synthetic counterexamples and archived cost-accounting checks."""
import json
import math
from pathlib import Path
import runpy
from struct import pack, unpack
import unittest

DIR = Path(__file__).resolve().parent
A = runpy.run_path(str(DIR/"adjacent.py"))


def bf(x):
    bits, = unpack(">I", pack(">f",x))
    return (bits+0x7fff+((bits >> 16)&1)) >> 16


def val(w):
    return unpack(">f",pack(">I",w<<16))[0]


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data,cls.parent = A["archive"]()

    def test_pinned_report(self):
        r = A["report"]()
        self.assertEqual(r,json.loads((DIR/"report.json").read_bytes()))
        for d in r["lengths"].values():
            self.assertIsNone(d["cross_chunk_observed"])
            self.assertLess(d["upper_pct_with_64_MiB_payload"],3)
            self.assertIsNone(d["original60"]["min_hit_tiles"])
        self.assertFalse(r["reuse_authorized"] or r["device_trial"])

    def test_bad_census(self):
        p = self.parent
        data = self.data.copy()
        key = p["COUNT"]+"data/00.json"
        counts = [list(r) for r in data[key]["counts"]]
        counts[2][4] -= 1
        data[key]=dict(data[key],counts=counts)
        with self.assertRaises(ValueError):
            p["census"](8192,data)

    def test_real_coefficients_and_unsampled_collision(self):
        # Unsigned code 14 selects the only nonzero coefficient in its row.
        def weight(coef, code):
            return -coef*code+15*coef
        for scale in (16,1,1/16):
            self.assertEqual(weight(scale,15),0)
            self.assertEqual(weight(scale,14),scale)
        for i in range(64):
            for swap in (True,False):
                tags,post,out=A["toy"](i,swap)
                g=val(bf(weight(16,14)*val(post[0])))
                silu=val(bf(g/(1+math.exp(-g))))
                active=[bf(silu*weight(1,14)*val(post[c])) for c in (2,1)]
                self.assertEqual(active[1],tags[1][0])
                self.assertEqual(bf(weight(1/16,14)*val(active[0])),out)
        self.assertEqual(A["witness"]()["collision"], dict(
            both_tags_agree=64,full_inputs_agree=0,down_word_changes=64))

    def test_normalization_is_not_a_residual_key(self):
        # Two constant rows, unit norm weights and same device-rounded BF16 input.
        norm=[bf(x/math.sqrt(x*x+1e-6)) for x in (1,2)]
        self.assertEqual(norm,[0x3f80]*2)
        self.assertNotEqual(bf(1+1),bf(2+1))

    def test_veto_requires_both_tags_and_every_row(self):
        a=[A["toy"](i)[0] for i in range(128)]
        self.assertEqual(A["tag_upper"](a,a),2)
        self.assertEqual(A["tag_upper"](a,[A["toy"](i,True)[0] for i in range(128)]),2)
        self.assertEqual(A["tag_upper"](a,a[::-1]),0)
        def change(word):
            b=list(a)
            b[63]=(a[63][0],a[63][1][:-1]+(word,))
            return A["tag_upper"](a,b)
        self.assertEqual(change(0x8000),1)
        for bad in (0x7f80,0x7fc1,True,-1):
            with self.assertRaises(ValueError):
                change(bad)
        with self.assertRaises(ValueError):
            A["tag_upper"](a[:-1],a[:-1])

    def test_reject_only_counts_and_endpoints(self):
        for n,w in A["WIDTH"].items():
            _,total,costs=A["costs"](n,self.data,self.parent)
            self.assertEqual({c for c,l in costs},set(range(1,n//w-1)))
            check=lambda rows:A["count_screen"](n,costs,total,rows)
            full=[[c,l,w//64] for c,l in sorted(costs)]
            self.assertFalse(check(full)["eligible_for_reuse"])
            self.assertFalse(check(full)["below_three"])
            self.assertTrue(check([[c,l,0] for c,l in sorted(costs)])["below_three"])
            for bad in (full[:-1],full[::-1],[[1,0,True]]+full[1:],
                        [[1,0,w//64+1]]+full[1:],[[0,0,1]]+full[1:]):
                with self.assertRaises(ValueError):
                    check(bad)

    def test_most_expensive_hits_first(self):
        self.assertEqual(A["minimum"]([1,3,2],5),2)
        self.assertIsNone(A["minimum"]([1,3,2],7))


if __name__=="__main__":
    unittest.main()
