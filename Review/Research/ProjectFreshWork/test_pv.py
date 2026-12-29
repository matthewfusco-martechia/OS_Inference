"""CPU fixtures. No source generation, device, model or runtime input."""
from copy import deepcopy
from fractions import Fraction
from itertools import product
from pathlib import Path
import runpy
import unittest

P = runpy.run_path(str(Path(__file__).with_name('pv.py')))


class ScoreFragments(unittest.TestCase):
    def test_masks(self):
        # Count K16 blocks with no real visible key by subgroup's last
        # valid query. Compare edge tiles, a mixed seam, and short tails.
        for n,c in ((8192,0),(8192,3),(32704,1),(32704,8),(32704,15)):
            m,total,masked,eligible,valid = P["shape"](n,c)
            off = c*P["WIDTH"][n]
            counts = [0,0,0]
            for q in range(0,m,64):
                end = min(m,q+64) + off
                for key in range(0,((end+31)//32)*32,16):
                    slab = key//32*32
                    for g in range(q,q+64,16):
                        counts[0] += 1
                        counts[1] += key >= min(off+m,off+g+16)
                        counts[2] += (q+64 <= m and slab != 0 and slab+32 <= off+q
                                      and not (slab < off < slab+32))
            self.assertEqual([total,masked,eligible],[v*40 for v in counts])
            self.assertEqual(valid,40*sum(range(off+1,off+m+1)))
        for n,c in ((9000,0),(8192,4),(32704,-1),(32704,True)):
            with self.assertRaises(ValueError):
                P["shape"](n,c)

    def test_exact_words(self):
        good = P["safe_words"]
        p,v,a = [0,0x80000000]*128, [0x3f80]*512, [0,0xbf800000]*256
        self.assertTrue(good(p,v,a))
        for late in (1,0x1f800000,0x7f800000,0x7fc00000):
            self.assertFalse(good(p[:-1]+[late],v,a))
        for late in (0x7f80,0xff80,0x7fc0):
            self.assertFalse(good(p,v[:-1]+[late],a))
        for late in (1,0x80000000,0xff800000,0x7fc00000):
            self.assertFalse(good(p,v,a[:-1]+[late]))
        with self.assertRaises(ValueError):
            good(p,v[1:],a)
        with self.assertRaises(ValueError):
            good(p,v,a[:-1]+[True])
        w = P["witness"]()
        self.assertEqual((w["denominator"],w["ordered_bf16"],w["dropped_bf16"]),(1.,"1f80","0000"))
        self.assertNotEqual(w["zero_added"],w["zero_omitted"])

    def test_best_placement_against_enumeration(self):
        items = [(Fraction(1,3),4), (Fraction(1,2),2), (Fraction(1,6),2)]
        options = [(i+j+k, sum(x*p for x,(p,_) in zip((i,j,k),items)))
                   for i,j,k in product(range(5),range(3),range(3))]
        for h in range(9):
            self.assertEqual(P["upper"](items,h),max(v for q,v in options if q<=h))
        for h in range(21):
            gap = Fraction(h,6)
            self.assertEqual(P["minimum"](items,gap),min((q for q,v in options if v>=gap),default=None))
        for h in (-1,9,True,3.0):
            with self.assertRaises(ValueError):
                P["upper"](items,h)

    def test_evidence(self):
        d = P["load"]()
        self.assertEqual(P["union"]([[0]*7+[1,5],[0]*7+[3,8]]),7)
        for n,cap,threshold in ((8192,198132480,89384964),(32704,3125778240,532368137)):
            x = P["budget"](d,n,threshold)
            self.assertEqual(x["eligible"],cap)
            t = x["goals"]["three_from_current"]
            self.assertEqual(t["minimum_if_half_credit"],threshold)
            self.assertGreaterEqual(x["supplied_best_half_credit_s"],t["gap_s"])
            self.assertLess(P["budget"](d,n,threshold-1)["supplied_best_half_credit_s"],t["gap_s"])
            self.assertIsNone(x["goals"]["sixty_from_original"]["minimum_if_all_stage_credit"])
            self.assertEqual(n==8192,x["geometry_is_proxy"])
            self.assertLess(x["masked_only_half_credit_s"],0.001*x["current_s"])
        bad = deepcopy(d)
        bad[P["GPU"].format(8192)]["rows"][3][3] -= 1
        with self.assertRaises(ValueError):
            P["budget"](bad,8192)
        bad = deepcopy(d)
        bad[P["AC"]]["lengths"]["32704"]["target30_s"] = 40.
        with self.assertRaises(ValueError):
            P["budget"](bad,32704)


if __name__ == "__main__":
    unittest.main()
