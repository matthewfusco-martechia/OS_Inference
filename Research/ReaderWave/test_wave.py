"""Public source checks and manufactured occurrence/cost counterexamples only."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

B = runpy.run_path(str(Path(__file__).with_name("budget.py")))
S = B["S"]
ROOT = B["ROOT"]


def samples(x,times):
    return [(l,p,c,tuple(times[a] for a in c)) for l,p,_,_ in B["outline"](x["n"])
            if l in B["LAYERS"] for c in B["ORDERS"]]


def projected_rows(m):
    # One fixed output tile in N. Output addressing is local to the input band.
    for y in range((m+63)//64):
        for simd in range(4):
            start = y*64 + simd*16
            rows = min(16,m-start)
            if rows>0:
                yield from range(start,start+rows)


class Wave(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.costs = list(B["inputs"](ROOT))
        cls.graphs = {n:{k:v.decode() for k,v in S["render"](ROOT,n).items()} for n in S["STAGES"]}

    def test_handoff(self):
        for n,files in self.graphs.items():
            p = files["ReaderWave.swift"]
            self.assertTrue(all(f.startswith("#if OSC_READER_WAVE_DRAFT\n") for f in files.values()))
            self.assertEqual(p.count("try append()"),1)
            self.assertLess(p.index("try append()"),p.index("for b in 0..<4"))
            for mark in ("arm == .mixed && b < 3","pending = (b+1,outputs[0])","pending = nil",
                         "context = ahead.1","let down = project(3,active)",
                         "guard pending == nil, parts.count == 4","return concatenated(parts,axis:1)",
                         "tap && (inspect == nil || !WaveHeader.ready)","let grid = tap ? traced : plain"):
                self.assertEqual(p.count(mark),1)
            self.assertNotIn("asData(",p)
            self.assertNotIn("eval(",p)
            self.assertIn("[1,end,8,128]" if n==32704 else "[1,8,end,128]",p)
            self.assertIn("LongCapture.run(post,g,u)" if n==32704 else "compiledSiluProduct(pair[0],pair[1])",p)
            self.assertEqual(p.count('i == 0 ? "nax64"'),int(n==32704))
            self.assertIn("raw = [o[1],pair[",p)
            self.assertIn("down[1]]",p)
            self.assertIn("let post = norm(residual)",p)

    def test_exact_helpers(self):
        for n,files in self.graphs.items():
            code = files["WaveText.swift"]
            seed,plain,tap = (S["literal"](code,k) for k in ("solo","plain","tap"))
            self.assertIn("baseTile + bandLocal",seed)
            for body in (plain,tap):
                self.assertEqual(body.count(f"osc_grid_owner({n}u"),1)
                self.assertIn("uint3(job.tileX, job.tileY, 0u)",body)
                self.assertEqual(body.count("threadgroup_position_in_grid"),1)
                self.assertNotIn("threadgroup_barrier(",body)
                self.assertIn("keyDense_shape[1]" if n==32704 else "keyDense_shape[2]",body)
            self.assertNotIn("gateCheck",plain)
            if n==32704:
                self.assertEqual(tap.replace("gateCheck, upCheck, ",""),plain)
            else:
                self.assertEqual(tap.replace("osc_wave_tap","qmm_t_nax_staged_impl")
                    .replace("second ? upCheck : gateCheck, ",""),plain)
            h = files["WaveHeader.swift"]
            self.assertIn("livePlane + (y_row + sm) * N + y_col",h)
            self.assertIn("Dtile.store_safe(fp, N, short2(BN, rows))",h)
            self.assertIn('outputDTypes: [.bfloat16,.float32]',files["WaveProjection.swift"])
            self.assertIn("osc_wave_tap<bfloat16_t, 64, 4, bfloat16_t,",files["WaveProjection.swift"])

    def test_template_inverse_and_rejections(self):
        dummy = ("template <class T>\n"+S["FN"]+"\n    device U* y,\n...){\n"
                 "threadgroup_barrier(...); BaseNAXFrag::mma(...); threadgroup_barrier(...);\n"
                 "if (rows <= 0) return;\n"+S["STORE"]+"\n}")
        tap = S["verify_helper"](dummy)
        self.assertLess(tap.index("return;"),tap.index("device float* fp"))
        self.assertLess(tap.index("Dtile.store(fp,"),tap.index("Dtile.store(y,"))
        for bad in (dummy.replace("<= 0","< 0"),dummy.replace("device U*","device T*"),
                    dummy+S["STORE"],dummy.replace("store_safe","store")):
            self.assertRaises(ValueError,S["verify_helper"],bad)
        with patch.object(Path,"read_bytes",return_value=b"unknown"):
            self.assertRaises(ValueError,S["render"],ROOT,8192)

    def test_held_token_and_ragged_rows(self):
        for n in S["STAGES"]:
            jobs = list(B["outline"](n))
            self.assertEqual(len(jobs),117 if n==8192 else 585)
            self.assertEqual(jobs[-1][1]+jobs[-1][2],n-1)
            self.assertTrue(all(l<39 and p>0 for l,p,_,_ in jobs))
            self.assertEqual(jobs[-1][-1][-1],511 if n==8192 else 507)
            self.assertEqual(jobs[0][-1][-1],512 if n==8192 else 508)
            for l,p,m,bands in jobs:
                if l!=0:
                    continue
                original = list(projected_rows(m))
                joined = [i*512+r for i,b in enumerate(bands) for r in projected_rows(b)]
                self.assertEqual(original,list(range(m)))
                self.assertEqual(joined,original)
                self.assertEqual(p+1536+bands[3]-1,p+m-1)
                self.assertNotEqual((p+m-512),p+512)
        self.assertRaises(ValueError,list,B["outline"](2048))

    def test_no_widened_credit(self):
        # Distinct FP32 values produce identical BF16. Checking a separate
        # widened plane cannot tell that this live product was wrong.
        a,b = 0x3f800001,0x3f800002
        self.assertNotEqual(a,b)
        self.assertEqual((a+0x7fff)>>16,(b+0x7fff)>>16)
        self.assertNotEqual(a,(a>>16)<<16)

    def test_cost_and_pricing(self):
        for x,grids,required in zip(self.costs,(1053,5265),(4.396816,3.517914)):
            v = B["estimate"](x)
            self.assertEqual(v["delta_grids"],grids)
            self.assertEqual(v["required_cut_u_pct"],required)
            self.assertFalse(v["dispatch"] or v["measured_candidate"])
            self.assertGreater(v["gap_for_sixty_after_free_overlap_ms"],0)
            self.assertGreater(B["estimate"](x,100000000)["required_cut_u_pct"],required)
        self.assertLess(B["estimate"](self.costs[0])["after_three_pct_split_whole_pct"],3)
        self.assertRaises(ValueError,B["estimate"],self.costs[0],-1)

    def test_order_completeness_and_negative_controls(self):
        run = B["screen"]
        for x in self.costs:
            good = samples(x,dict(U=100,S=103,M=95))
            self.assertTrue(run(x,good,0)["clears_cost_only"])
            self.assertFalse(run(x,good,0)["authorized"])
            self.assertFalse(run(x,good,10**9)["clears_cost_only"])
            self.assertFalse(run(x,samples(x,dict(U=100,S=110,M=104)),0)["clears_cost_only"])
            self.assertFalse(run(x,samples(x,dict(U=100,S=91,M=92)),0)["clears_cost_only"])
            biased = [(l,p,c,tuple(100 if a=="M" and c.index("M")<c.index("U") else t
                      for a,t in zip(c,ts))) for l,p,c,ts in good]
            self.assertFalse(run(x,biased,0)["clears_cost_only"])
            for bad in (good[:-1],good[1:]+good[:1],good[:1]+good):
                self.assertRaises(ValueError,run,x,bad,0)
            self.assertRaises(ValueError,run,x,samples(x,dict(U=True,S=103,M=95)),0)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--repo",type=Path,default=ROOT)
    args,rest = p.parse_known_args()
    ROOT = args.repo.resolve(strict=True)
    unittest.main(argv=["test_wave.py",*rest])
