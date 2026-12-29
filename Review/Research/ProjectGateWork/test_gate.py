"""Run with python3 -I -B -S Research/ProjectGateWork/test_gate.py."""
from fractions import Fraction as F
import json
from pathlib import Path
import runpy
import struct
import unittest

HERE = Path(__file__).resolve().parent
g = runpy.run_path(str(HERE/"gate.py"))
s = runpy.run_path(str(HERE/"suffix.py"))


def bf16(p):
    word = struct.unpack(">I",struct.pack(">f",p))[0]
    return (word + 32767 + ((word >> 16) & 1)) >> 16


class Budget(unittest.TestCase):
    def test_clock_exclusion(self):
        row = lambda a,b: [0]*7+[a,b]
        self.assertEqual(g["exclusive"]([row(0,8),row(2,5),row(4,7),row(8,10)]),[3,0,0,2])
        with self.assertRaises(ValueError):
            g["exclusive"]([row(1,1)])

    def test_precedent_identity_and_order(self):
        with self.assertRaises(ValueError):
            g["pinned"](g["HELPER"],"0"*64)
        _, studies, _ = g["load"]()
        row = next(r for r in studies["rolling-01"][0] if r["m"]==2048)
        row["times"]["ffn"][2][1] += 2000000
        with self.assertRaises(ValueError):
            g["bundles"](studies,8192,.04)

    def test_report(self):
        result = g["report"]()
        self.assertFalse(result["launch"])
        self.assertEqual(result,json.loads((HERE/"report.json").read_bytes()))
        for n,row in result["lengths"].items():
            self.assertLess(row["fastest_replay"]["role_m_layer"]["all_credit_pct"],3)
            self.assertGreater(row["joint_four_pct_projected_wait_saved_pct"],3)
            self.assertGreater(row["word_sensitivity"]["AB"]["required_attention_pct"],
                               row["word_sensitivity"]["pooled"]["required_attention_pct"])
            for case in row["real_weight_ffn"].values():
                for v in case.values():
                    self.assertLess(v["tested_saved_pct"], row["required_with_activation_pct"])
                    self.assertLess(v["stock_mosaic_saved_pct"],row["required_with_activation_pct"])
                    self.assertLess(v["stock_tops"],v["required_tops"])
            self.assertEqual(row["suffix_panels_including_partial"],3115008 if n=="8192" else 12460032)


class Suffix(unittest.TestCase):
    def test_asymmetric_gap_and_aggregate(self):
        # One BF16 input 1, weight -3/1024. All other suffix products zero.
        self.assertLess(3/1024,1/256)
        self.assertEqual([bf16(1),bf16(1-3/1024)],[0x3f80,0x3f7f])
        # Individually invisible terms across 65 successive K16 updates.
        self.assertEqual(bf16(1-2**-15),bf16(1))
        self.assertNotEqual(bf16(1-65*2**-15),bf16(1))
        for q in (1280,4352):
            veto = s["witness_veto"]
            self.assertTrue(veto(0x3f800000,q,1,-2**-15))
            self.assertTrue(veto(0x3f800000,q,1,-3/1024))
            self.assertTrue(veto(0x3f800000,q,1,float("inf")))
            self.assertFalse(veto(0x3f800000,q,1,2**-24))
            self.assertEqual(bf16(1-q*2**-24),bf16(1))
            self.assertNotEqual(struct.pack(">f",1),struct.pack(">f",1-q*2**-24))

    def test_deny_boundaries(self):
        for q in (1280,4352):
            for word in (0,0x80000000,1,0x7f800000,0x7fc00001,0x3f808000,0x7f7f0000):
                self.assertTrue(s["witness_veto"](word,q,0,0))
            t = s["tolerance"](0x3f800000,q)
            self.assertEqual(t,s["tolerance"](0xbf800000,q))
            self.assertTrue(s["witness_veto"](0x3f800000,q,t,1))
            self.assertEqual((F(1,512)-q*t)/(1+q*t),F(q,2**24-q))
        with self.assertRaises(ValueError):
            s["tolerance"](0x3f800000,64)

    def test_binade_count(self):
        # Independent count by forbidding both sides of each interior midpoint.
        for q in (1280,4352):
            excluded = 0
            for b in range(128,256):
                mid = 65536*b+32768
                left = F(mid*(2**24-q),2**24)
                right = F(mid*(2**24-q),2**24-2*q)
                excluded += int(right) + int(-left // 1) + 1
            self.assertEqual(excluded,s["veto_count"](q))


if __name__ == "__main__":
    unittest.main()
