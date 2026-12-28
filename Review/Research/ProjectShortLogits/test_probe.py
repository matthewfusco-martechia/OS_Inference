"""CPU-only tests. --native checks source, executable identity and JIT composition in memory."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

S=runpy.run_path(str(Path(__file__).with_name("screen.py")))
G=S["G"]
H,E=S["digest"],S["encode"]


def synthetic():
    def row(q,k,pitch):
        hashes=[H(bytes([q,i])) for i in range(4)]
        return dict(q=q,k=k,pitch=pitch,groups=(q+15)//16,blocks=(k+31)//32,
            compared_bf16=19*40*40*128*q,known=S["oracle"](q,k),oracle=hashes[3],input=hashes[:3],
            samples=[[arm,(50-arm*5)*10**6,51_000_000] for arm in S["ORDER"]])
    return dict(schema=1,device="Apple M5 Pro",gen=17,source=G["SHADER"],batch=40,
                rows=[row(*c) for c in S["CASES"]])


class Tests(unittest.TestCase):
    def test_routes(self):
        info=G["archive"]()
        self.assertEqual(info["fallback"]["16384"],[2048]*7+[2047,1])
        self.assertEqual(info["fallback"]["32768"],[2048]*15+[2047,1])
        self.assertEqual(info["fallback"]["16414"],[1824]*8+[1821,1])
        for q,k,pitch in ((26,16413,17664),(26,16414,16414),(42,43,1536),(2048,2048,17664)):
            with self.assertRaises(ValueError):
                G["shape"](q,k,pitch)
        for case in info["cases"]:
            q,k=case["q"],case["k"]
            def active(groups):
                return [(h,h//5,r,k-q+r+1) for h in range(40) for g in range(groups)
                        for r in range(g*16,min(g*16+16,q))]
            self.assertEqual(active(4),active(case["groups"]))
            self.assertLess(len(active(case["groups"]-1)),40*q)
            self.assertEqual(case["valid_ops"],40*4*128*sum(col for *_,col in active(4)))
            self.assertEqual(case["slabs"],513 if q==26 else 2)
        self.assertEqual(info["cases"][0]["empty_ops"],430335590400)

    def test_gate_and_rejections(self):
        report=synthetic()
        def wins(r,key="26"):
            return S["analyze"](r)["shapes"][key]["advance_to_separate_trial"]
        self.assertTrue(wins(report))
        self.assertFalse(wins(report,"42"))
        for k,v in (("groups",4),("pitch",16414),("blocks",512),("known","f"*64),
                    ("compared_bf16",0),("input",["a"*64]*3)):
            bad=deepcopy(report)
            bad["rows"][0][k]=v
            with self.assertRaises(ValueError):
                wins(bad)
        report["rows"][0]["samples"][1][1]+=1_000_000
        report["rows"][0]["samples"][2][1]+=1_000_000
        for t in report["rows"][0]["samples"]:
            if t[0]==1:
                t[1]+=1
        self.assertFalse(wins(report))
        report["rows"][1]["samples"][0][0]=1
        with self.assertRaises(ValueError):
            wins(report)

    def test_replay(self):
        plan=S["plan"]("a"*64)
        data=E(synthetic())
        pin=H(plan)
        stamp=E(dict(elapsed_ns=2_000_000_000,wall_ns=2_000_000_000,
            power=["AC Power"]*2,swapouts=0,pin=pin,samples=H(data)))
        files={"plan.json":plan,"samples.json":data,"clock.json":stamp}
        engine=S["bind"](S["replay"],get=lambda p:files[p.name])
        box=Path("memory")
        with patch.object(Path,"iterdir",return_value=[box/k for k in files]):
            result=engine(box,pin)
            self.assertFalse(result["release_qualified"])
            with self.assertRaises(ValueError):
                engine(box,pin,"a"*64)
            files["samples.json"]+=b" "
            with self.assertRaises(ValueError):
                engine(box,pin)

    def test_sources(self):
        if not NATIVE:
            self.skipTest("--native checks Release inputs in memory only")
        files=G["staged"]()
        self.assertEqual(H(files["manifest.json"]),S["STAGE"])
        self.assertEqual(H(files["stock.metal"]),S["MSL"])
        self.assertEqual(files["attention.mm"].count(b"dispatchThreadgroups:"),1)
        self.assertIn(b"MTLSizeMake(32,arm?groups:4,1)",files["attention.mm"])
        self.assertNotIn(b"/Users/",files["manifest.json"])
        self.assertIn(b"MTLMathModeSafe",files["attention.mm"])


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--native",action="store_true")
    NATIVE=parser.parse_args().native
    unittest.main(argv=["test_probe.py","-v"])
