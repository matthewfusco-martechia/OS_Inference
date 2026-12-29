"""CPU only. --source permits in-memory reconstruction from the frozen wrappers."""
from argparse import ArgumentParser
from pathlib import Path
import json
import runpy
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
R=runpy.run_path(str(HERE/"run.py"))
S=R["stage"]
old,sha,enc=R["old"],R["digest"],R["encode"]
source=None


def events(rect=31,point=35):
    lines=[["point-v1",R["MSL"]]]
    for s,f,m in R["sequence"]():
        hashes=[old["dyadic"](64,s["k"]),"c"*64,old["ORACLE"][s["name"]]]
        gpu=round(s["useful_ops_per_dispatch"]/(1000*(point if m==1 else rect)))
        lines.append([s["k"],f,m,s["groups"]*4096,hashes[min(f,2)],gpu,gpu+8000])
    return lines


def bundle(lines,code=0,**patch):
    raw=b"".join((json.dumps(x,separators=(",",":"))+"\n").encode() for x in lines)
    clock=dict(start_unix=100,end_unix=103,start_uptime_s=5,end_uptime_s=8,
               start_power="AC Power",end_power="AC Power",trials_sha256=sha(raw),exit=code,swapouts=0)
    return raw,dict(clock,**patch)


def check(lines,code=0,**patch):
    return R["analyze"](*bundle(lines,code,**patch))


class Probe(unittest.TestCase):
    def test_tensor_indices(self):
        # Every lane-load iteration has exactly one owner for each address.
        a,b=[None]*2048,[None]*2048
        for lane in range(128):
            for i in range(lane,2048,128):
                s,r,k=i//1024,i//16%64,i%16
                a[i]=r*32+s*16+k
                j=s*1024+k*64+r
                self.assertIsNone(b[j])
                b[j]=a[i]
        self.assertEqual(sorted(b),list(range(2048)))
        for row in range(64):
            for col in range(64):
                for s in (0,1):
                    j=s*1024
                    self.assertEqual(a[j+16*row:j+16*row+16], list(range(32*row+16*s,32*row+16*s+16)))
                    self.assertEqual(b[j+col:j+1024:64], list(range(32*col+16*s,32*col+16*s+16)))
        self.assertEqual(sum(2*s["groups"]*4096*s["k"] for s in R["shapes"]),
                         85899345920+73014444032)
        self.assertEqual(sum(R["COLUMNS"]),2*5120+2*1024+3*17408)
        self.assertEqual(2*39*5120*sum(R["COLUMNS"])*8192,211054692925440)

    def test_static(self):
        code=(HERE/"point.metal").read_text()
        self.assertIn("s * 1024u + k * 64u + r",code)
        self.assertIn("execution_simdgroups<4>",code)
        self.assertEqual(code.count("op.run("),2)
        self.assertLess(code.index("op.run(x0"),code.index("op.run(x1"))
        self.assertIn("16,64,1,1",code)
        self.assertIn("64,16,1,1",code)
        self.assertIn("multiply_accumulate",code)
        self.assertIn("carry.store(output)",code)
        host=S["host"]()
        self.assertLess(host.index(b"std::memcmp("),host.index(b"phase = 25;"))
        self.assertIn(b"phase = 21;",host)
        self.assertIn(b"execute(2,false,fixture!=0)",host)
        self.assertEqual(host.count(b"cmd waitUntilCompleted"),1)
        self.assertEqual(host.count(b"8*64*32"),3)
        self.assertEqual(len(list(R["sequence"]())),50)

    def test_complete(self):
        data=check(events())
        self.assertTrue(data["complete"] and data["consider_real_packed_screen"])
        self.assertFalse(data["eligible_for_release"] or data["eligible_for_dispatch"])
        self.assertEqual(data["checked_words"],262144000)
        for split,metrics in data["orders"].items():
            self.assertAlmostEqual(metrics["weighted_tops"][1],35,places=4)
            self.assertAlmostEqual(metrics["weighted_gpu_cut_pct"],100*4/35,places=4)
            for case in metrics["shapes"].values():
                self.assertEqual(case["wins"],8 if split=="pooled" else 4)

    def test_negative(self):
        for rows in (events(30,32.7),events(34,35),events(35,30)):
            self.assertFalse(check(rows)["consider_real_packed_screen"])
        rows=events(31,38)
        # Faster in aggregate, slower when point comes first.
        for i in range(10,26,2):
            if rows[i][2]==1:
                rows[i][5:]=[2800000,2850000]
        self.assertFalse(check(rows)["consider_real_packed_screen"])
        rows=events(31,40)
        # Three losses on the second shape, retained despite high throughput.
        for i in (36,37,39):
            self.assertEqual(rows[i][2],1)
            rows[i][5:]=[2550000,2600000]
        self.assertFalse(check(rows)["consider_real_packed_screen"])

    def test_terminals(self):
        for limit,status,kind in [(0,20,"host_setup"),(1,21,"metal_library_refused"),
                                   (1,22,"pipeline_refused"),(26,22,"pipeline_refused"),
                                   (2,23,"dispatch_or_clock"),(6,24,"output_mismatch_or_nonfinite"),
                                   (49,124,"timeout")]:
            data=check(events()[:limit],status)
            self.assertEqual(data["terminal"],kind)
            self.assertFalse(data["complete"] or data["consider_real_packed_screen"])
            self.assertNotIn("orders",data)
        for rows,status in ((events()[1:],0),(events()[:1],0),(events()[:2],21),
                             (events()[:3],22),(events(),24),(events()+events(),0)):
            with self.assertRaises(ValueError):
                check(rows,status)

    def test_reject_mutations(self):
        for i,j in ((0,1),(2,0),(3,1),(4,2),(5,3),(6,4),(8,4),(16,5),(22,6),(50,4)):
            data=events()
            data[i][j]="f"*64 if j==4 else False
            with self.assertRaises(ValueError):
                check(data)
        for kw in [dict(end_power="Battery Power"),dict(end_unix=105),dict(swapouts=1),
                   dict(swapouts=False),dict(exit=False),dict(trials_sha256="4"*64)]:
            with self.assertRaises(ValueError):
                check(events(),**kw)

    def test_replay(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            d=Path(tmp)
            plan=enc(R["layout"]("a"*64))
            (d/"plan.json").write_bytes(plan)
            raw,clock=bundle(events()[:1],21)
            (d/"trials.jsonl").write_bytes(raw)
            (d/"clock.json").write_bytes(enc(clock))
            pin=sha(plan)
            report=R["replay"](d,pin)
            self.assertEqual(report,R["replay"](d,pin,report["evidence_sha256"]))
            with self.assertRaises(ValueError):
                R["replay"](d,pin,"0"*64)
            with self.assertRaises(ValueError):
                R["replay"](d,"0"*64)
            (d/"trials.jsonl").write_bytes(raw+b"\n")
            with self.assertRaises(ValueError):
                R["replay"](d,pin)

    def test_sources(self):
        if source is None:
            self.skipTest("optional --source")
        files,manifest=S["dry"](source)
        self.assertEqual(sha(manifest),R["MANIFEST"])
        self.assertEqual(sha(files["hot.metal"]),R["MSL"])
        self.assertIn(S["base"]["kernel"]("rect").encode(),files["hot.metal"])
        self.assertIn(b'"rect","point","helper"',files["cases.h"])


if __name__=="__main__":
    p=ArgumentParser(add_help=False)
    p.add_argument("--source",type=Path)
    a,left=p.parse_known_args()
    source=a.source
    unittest.main(argv=["test_probe",*left])
