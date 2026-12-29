"""In-memory checks only. No subprocess, private assets or hardware."""
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"split.py"))
X = runpy.run_path(str(HERE/"fixture.py"))


class Test(unittest.TestCase):
    def test_affine_prefix_and_bf16(self):
        rows = X["main"]()
        self.assertTrue(all(r["prefix_words"]==8192 and r["compact_bytes"]==128*r["live"]
                            for r in rows))
        body = (json.dumps(rows,sort_keys=True)+"\n").encode()
        self.assertEqual(sha256(body).hexdigest(),
                         "235fb63048a61033afa1c2e98484da721c3041198462b94c8fcc0a042c5e5fab")
        for fault in ("swap","nibble","reset"):
            with self.assertRaisesRegex(ValueError,"wrong prefix"):
                X["fixture"](corrupt=fault)

    def test_rounding_edges(self):
        bf,decode = X["bf16"],X["decode"]
        self.assertEqual(bf(-0.),0x8000)
        for b in (0x3f80,0x3f81,0x3f82,0x3f83):
            for op in (0,0x8000):
                x=X["value"](b|op)
                halfway=x+(-1 if op else 1)/256
                self.assertEqual(bf(halfway),(b|op)+(b&1))
        self.assertEqual(decode(0xfedc9731,bf(-.25),bf(1)),
                         [bf(1-i*.25) for i in (1,3,7,9,12,13,14,15)])
        for x in (float("inf"),float("nan"),2.**-129):
            self.assertRaises(ValueError,bf,x)
        for s in (1,0x200,0x7d00,0x7f80):
            self.assertRaises(ValueError,decode,0,s,0)

    def test_entire_grid_and_pitch(self):
        geo=S["geometry"]
        for n,short in ((8192,True),(32704,False)):
            chunks=4 if short else 16
            self.assertEqual(sum(geo(n,c,38)["rows"] for c in range(chunks)),n-1)
            for chunk in (0,chunks-1):
                g=geo(n,chunk,0)
                x,y,z=g["lower_groups"]
                seen=set()
                for block_y in range(y):
                    for block_x in range(x):
                        idx=block_x+x*(block_y&3)
                        seen.add((idx//4,(block_y&~3)+(idx&3)))
                self.assertEqual(seen,{(i,j) for i in range(x) for j in range(32)})
                self.assertEqual(x*(64 if short else 32),15232)
                self.assertEqual(g["cpu_panels"]*32,2176)
                self.assertEqual(g["code_offset"]*8,g["coeff_offset"]*64)
                # Check both sides of the final partial row and every column.
                for r in (0,g["rows"]-1):
                    indices=[]
                    for c in range(17408):
                        low=c<15232
                        item=r*(15232 if low else 2176)+c-(0 if low else 15232)
                        self.assertGreaterEqual(item,0)
                        self.assertLess(item,g["rows"]*(15232 if low else 2176))
                        if not short and not low:
                            indices.append((item//2176)*17408+15232+item%2176)
                        else:
                            indices.append(r*17408+c)
                    self.assertEqual(indices,list(range(r*17408,(r+1)*17408)))
            self.assertRaises(ValueError,geo,n,chunks,0)
            self.assertRaises(ValueError,geo,n,0,39)
        self.assertRaises(ValueError,geo,32768,0,0)

    def test_dependencies(self):
        measured=dict(enter=0,x_ready=2,cpu_begin=3,cpu_done=9,gpu_begin=4,gpu_done=10,
                      join_begin=11,active_done=14,down_begin=14,down_done=17)
        self.assertEqual(S["boundaries"](measured),
                         dict(owner_overlap_ns=5,stage_ns=14,through_down_ns=17,outside_owners_ns=7))
        for k,v in (("cpu_begin",1),("gpu_begin",1),("cpu_done",15),("gpu_done",15),
                    ("down_begin",13),("join_begin",True)):
            self.assertRaises(ValueError,S["boundaries"],dict(measured,**{k:v}))

    def test_cost_and_source(self):
        raw=S["report"]()
        self.assertEqual(raw["cpu_sha256"],
                         "1e950d2f744ad564c8b7c69ec08bc7175bda898bec389a0754af84b7a1c842da")
        self.assertFalse(raw["dispatch"])
        self.assertRaises(ValueError,S["append_to_mlx"],{})
        self.assertRaises(ValueError,S["append_to_mlx"],{k:b"fake" for k in S["SWIFT"]})
        for m,record in raw["shapes"].items():
            self.assertEqual(record["workspace"],2048*5120*2+32*5120*4+2048*32*8)
            self.assertEqual(record["za_updates"],89128960)
            self.assertEqual(record["cpu"]["packed_weights_read"],2*2176*80*(32+4))
            self.assertEqual(record["metal"]["full_active_write"],2*m*17408)
        self.assertEqual([r["required_tops"] for r in raw["estimates"].values()],
                         [4.249685,4.294661])
        rate=S["minimum_rate"]
        self.assertEqual(rate(5,8,10,F(1,2)),1.25)  # H <= G
        self.assertEqual(rate(5,8,14,F(1,2)),.5)    # H >= G
        self.assertIsNone(rate(5,8,7))
        self.assertIsNone(rate(5,8,8,F(0)))

    def test_parity_is_a_veto(self):
        p=S["predecessor"]
        self.assertEqual(p(None),"blocked_missing_parity")
        self.assertEqual(p(dict(disposition="arithmetic_mismatch")),"retire_this_arithmetic")
        self.assertEqual(p(dict(disposition="interrupted")),"blocked_incomplete_parity")
        jobs = [("mapping",3),("layout",1),("carry",3),("cancel_a",2),("cancel_b",2),
                ("ties",3),("mixed_tail",3),("qk",8),("projection",320),("down",1088)]
        data = dict(disposition="identical_fixture_words",pending=[],failure=None,
                    checked=[dict(name=k,panels=n,exact_control=j<3,passed=True,
                                  failed_panels=0,first=None) for j,(k,n) in enumerate(jobs)],
                    words_per_arm=733696,compared=10,all_cases=True,model_loaded=False,
                    reader_eligible=False,timing_eligible=False,dispatch=False,release=False,
                    observed_on_ac=True)
        self.assertEqual(p(data),"packed_word_diagnostic_only")
        for diff in (dict(checked=data["checked"][:-1]),dict(observed_on_ac=1),dict(dispatch=True)):
            self.assertEqual(p(dict(data,**diff)),"blocked_incomplete_parity")


if __name__=="__main__":
    unittest.main()
