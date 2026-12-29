"""Portable arithmetic fixtures and negative replay checks. No CLI or model."""
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
P = runpy.run_path(str(HERE/"prefix.py"))


class Prefix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = P["inputs"]()

    def test_census(self):
        for n,count,pct,three,thirty,sixty in ((8192,620,.2513820839497329,490,2080,15867),
                                               (32704,2480,.21821044727344852,2648,14246,None)):
            x = P["analyze"](n,self.data)
            self.assertEqual(x["sites_excluding_first_qkv"],count)
            self.assertAlmostEqual(x["full_row_upper_pct"],pct)
            self.assertEqual([v["minimum_blocks"] for v in x["goals"].values()],[three,thirty,sixty])
            self.assertIsNone(x["goals"]["60pct_original"]["overhead_5pct_count"])

    def test_join(self):
        key = P["COUNT"]+"data/00.json"
        for edit in (lambda r:r.pop(), lambda r:r.reverse(),lambda r:r[1].__setitem__(4,2047),
                     lambda r:r[0].__setitem__(4,True)):
            d = dict(self.data)
            d[key] = deepcopy(d[key])
            edit(d[key]["counts"])
            with self.assertRaises(ValueError):
                P["census"](8192,d)
        key = P["GPU"].format(32704)
        d = dict(self.data)
        d[key] = deepcopy(d[key])
        d[key]["rows"][1][3] -= 1
        with self.assertRaises(ValueError):
            P["census"](32704,d)

    def test_ambiguous_prefixes(self):
        for k in (5120,17408):
            cut = P["cut"](k)
            self.assertEqual(cut%64,0)
            self.assertEqual([i for i in range(8) if 1+i*k//8>=cut],[7])
            self.assertLess(1+7*k//8,cut+16)
            for m in (2043,2044,2047,2048):
                v = P["indistinguishable"](k,m)
                self.assertEqual(v["distinct_tags"],m)
                self.assertEqual(v["possible_blocks"],[m//64,0])
                self.assertEqual(v["early_upper"],v["possible_blocks"])

    def test_fp32_relay_and_guard(self):
        for k in (5120,17408):
            f = P["fixture"](k)
            r = P["fork"](f,k)
            self.assertEqual(r["fp32_agree"],64)
            self.assertEqual(r["leader_fp32"],"3f804000")
            self.assertEqual((r["correct_bf16"],r["early_store_bf16"]),("3b00","0000"))
            old,new = r["k16_steps_per_output_column"]
            self.assertEqual(Fraction(old-new,old),P["SHARE"])
            for j,w in ((1,0x3f81),(2,0x8000),(4,0x7f80),(5,0xffc0),(k,0x3f80)):
                unsafe = deepcopy(f)
                unsafe[36][j] = w
                with self.assertRaises(ValueError):
                    P["fork"](unsafe,k)
            with self.assertRaises(ValueError):
                P["fork"](f[:-1],k)

    def test_upper(self):
        _,_,rows = P["census"](8192,self.data)
        empty = [r[:4]+[15] for r in rows]
        self.assertEqual(P["upper"](rows,empty),0)
        full = [r[:4]+[r[3]//4] for r in rows]
        one = deepcopy(empty)
        one[0][-1] = 16
        self.assertEqual(P["upper"](rows,one),Fraction(21*(rows[0][8]-rows[0][7]),1024))
        for edit in (lambda v:v.pop(),lambda v:v.reverse(),lambda v:v[1].__setitem__(4,False),
                     lambda v:v[8].__setitem__(4,-1),lambda v:v[-1].__setitem__(4,512)):
            bad = deepcopy(full)
            edit(bad)
            with self.assertRaises(ValueError):
                P["upper"](rows,bad)
        # A near-match in every row still gives no complete set of four.
        self.assertEqual(P["packs"]([i//3 for i in range(2048)]),0)
        self.assertEqual(P["packs"]([i//4 for i in range(64)]),1)

    def test_exact_threshold_and_report(self):
        cost = [(160,3),(320,2)]
        unit = 160*P["SHARE"]/32
        self.assertEqual(P["minimum"](cost,4*unit),2)
        self.assertEqual(P["minimum"](cost,4*unit+Fraction(1,1000)),3)
        self.assertIsNone(P["minimum"](cost,7*unit+Fraction(1,1000)))
        result = P["report"]()
        self.assertFalse(result["eligible"])
        self.assertIsNone(result["actual_eligible_blocks"])
        self.assertEqual(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n",
                         (HERE/"report.json").read_text())


if __name__=="__main__":
    unittest.main()
