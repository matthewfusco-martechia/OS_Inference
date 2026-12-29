"""CPU-only layout, transcript and arithmetic checks. No engine, compiler or Metal calls."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
S=runpy.run_path(str(HERE/"screen.py"))
G=S["G"]
digest,encode=S["digest"],S["encode"]
NATIVE=None


def stamp(key):
    return digest(str(key).encode())


def fake(delta=600000):
    g=h=0
    rows=[]
    for n in range(63):
        times=[]
        for i,arm in enumerate(S["PHASES"]):
            elapsed=12000000-arm*delta if i>=3 else 7000000
            times.append([arm,g,g+elapsed,h,h+elapsed+500])
            g+=elapsed+600
            h+=elapsed+800
        rows.append(dict(n=16385+n,times=times,anchors=G["WITNESSES"][n].copy(),
                         all=[stamp(50000+n*4+j) for j in range(4)]))
    return dict(S["META"],rows=rows,cache=[stamp(0),stamp(1)],failure=None,
                section_ns=h+1,calls=[25200,22680,47880])


def changed():
    data=fake()
    row=data["rows"][0]
    row["times"]=row["times"][:3]
    planes=[]
    for i,control in enumerate(row["all"]):
        pos=31 if i==3 else 127 if i!=0 else 127*128
        masks=[0]*8
        masks[0 if i==3 else 3]=1 if i==3 else (1<<31)
        planes.append(dict(control=control,actual=stamp(i+8),guard_bytes=0,
                           bad=[[39,39,1,pos,21,22,*masks]]))
    data.update(rows=[row],calls=[80,40,120],failure=dict(n=16385,phase=2,arm=1,planes=planes))
    return data


class Test(unittest.TestCase):
    def test_mapping_all_positions(self):
        for n in range(16385,16448):
            covered=[]
            tails=0
            for block in range(256):
                stock=list(range(block,n,256))
                grouped=[]
                i=block
                while i+3*256<n:
                    grouped.extend(i+t*256 for t in range(4))
                    i+=1024
                tail=list(range(i,n,256))
                self.assertEqual(len(grouped),64)
                self.assertIn(len(tail),(0,1))
                self.assertEqual(grouped+tail,stock)
                covered.extend(stock)
                tails+=len(tail)
            self.assertEqual(sorted(covered),list(range(n)))
            self.assertEqual(tails,n-16384)
            self.assertEqual(G["logical"](n),(40*40*512*n,40*8*512*(n+4*tails)))
        self.assertEqual([5*h+g for h in range(8) for g in range(5)],list(range(40)))
        self.assertEqual(40*(2*8*17664*128*2+40*128*2+
                         2*sum(40*k*w+512 for k,w in zip(S["PER_HEAD"],S["WIDTH"])))+256,
                         S["ALLOCATED"])

    def test_controls_and_gap(self):
        result=G["budget"]()
        self.assertAlmostEqual(result["needed_us_if_mlx_fixed"],75.53988708886)
        self.assertEqual(result["saved_source_references_bytes_per_40"],10<<30)
        self.assertFalse(result["changes_prompt_processing"])
        self.assertFalse(result["physical_bytes_known"])
        self.assertEqual(len({x for r in G["WITNESSES"] for x in r}),252)
        for n in (16384,16448):
            with self.assertRaises(ValueError):
                G["logical"](n)

    def test_timing_gate_and_effective_section(self):
        base=fake()
        r=S["analyze"](base,0)
        self.assertEqual((r["saved_pct"],r["saved_us"],r["wins"]),(5,600,504))
        self.assertTrue(r["allow_engine_study"])
        self.assertFalse(r["release"])
        self.assertEqual(r["exact_bf16"],59686502400)
        self.assertEqual(r["exact_fp32"],928972800)
        self.assertEqual(r["gpu_commands_ns"],63*(3*7000000+8*(12000000+11400000)))
        self.assertEqual(r["host_commands_ns"],r["gpu_commands_ns"]+63*19*500)
        self.assertGreater(r["host_section_ns"],r["host_commands_ns"])
        self.assertFalse(S["analyze"](fake(599999),0)["allow_engine_study"])
        o=[[100]*252,[100]*252]
        low=S["gate"]([13000000]*63,[12400000]*63,o,504)
        self.assertFalse(low["allow_engine_study"])  # exactly 600 us, below 5%
        self.assertFalse(S["gate"]([12000000]*63,[11000000]*63,o,377)["allow_engine_study"])
        self.assertTrue(S["gate"]([12000000]*63,[11000000]*63,o,378)["allow_engine_study"])
        self.assertFalse(S["gate"]([12000000]*63,[11000000]*63,[o[0],[0]*252],504)["allow_engine_study"])
        self.assertFalse(S["gate"]([100000000]+[10000000]*62,[10000000]*63,o,504)["allow_engine_study"])

    def test_clock_order_dispatch_and_shape(self):
        for mutate in (lambda p:p["rows"][1]["times"][3].__setitem__(0,1),
                       lambda p:p["rows"][2]["times"][1].__setitem__(1,0),
                       lambda p:p["rows"][4]["times"][2].__setitem__(3,0),
                       lambda p:p["rows"][4]["times"][2].__setitem__(2,10**15),
                       lambda p:p["rows"][8]["times"].pop(),
                       lambda p:p["rows"][9]["anchors"].__setitem__(2,stamp(-1)),
                       lambda p:p["rows"][7]["all"].__setitem__(0,p["rows"][0]["all"][0]),
                       lambda p:p["geometry"][2].__setitem__(1,5),
                       lambda p:p["calls"].__setitem__(0,25201),
                       lambda p:p.update(section_ns=100),
                       lambda p:p.update(allocated=True)):
            data=deepcopy(fake())
            mutate(data)
            with self.assertRaises(ValueError):
                S["analyze"](data,0)

    def test_keep_every_failed_plane(self):
        report=changed()
        result=S["analyze"](report,3)
        self.assertFalse(result["allow_engine_study"])
        self.assertEqual(result["dispatches"],[80,40,120])
        for row in result["failed"]["planes"].values():
            self.assertEqual(row,dict(heads=1,groups=1,words=1,guard_bytes=0))
        self.assertEqual(result["exact_fp32"],40*40*256*2)
        for mutate in (lambda f:f.update(arm=0),lambda f:f.update(phase=1),
                       lambda f:f["planes"][1]["bad"][0].__setitem__(9,0),
                       lambda f:f["planes"][2]["bad"][0].__setitem__(0,40),
                       lambda f:f["planes"][0]["bad"][0].__setitem__(2,130),
                       lambda f:f["planes"][3]["bad"][0].__setitem__(3,128),
                       lambda f:f["planes"][0].update(control=stamp(-4))):
            data=deepcopy(report)
            mutate(data["failure"])
            with self.assertRaises(ValueError):
                S["analyze"](data,3)
        with self.assertRaises(ValueError):
            S["analyze"](report,0)

    def test_offline_replay_failure_and_custody(self):
        for payload,code,safe in ((fake(),0,True),(changed(),3,True),(None,124,True),(fake(),0,False)):
            with tempfile.TemporaryDirectory(dir=HERE) as folder:
                root=Path(folder)
                box=root/"records"
                box.mkdir()
                raw=S["plan"](stamp(783))
                p=digest(raw)
                b=encode(payload) if payload else b""
                t=payload["section_ns"]+1 if payload else 241*10**9
                (box/"plan.json").write_bytes(raw)
                (box/"samples.json").write_bytes(b)
                c=dict(status=code,pin=p,samples=digest(b),guarded=safe,elapsed_ns=t,wall_ns=t)
                (box/"clock.json").write_bytes(encode(c))
                r=S["replay"](root,p)
                self.assertEqual(r["allow_engine_study"],safe and code==0)
                self.assertEqual(S["replay"](root,p,r["evidence"]),r)
                with self.assertRaises(ValueError):
                    S["replay"](root,p,"e"*64)
                (box/"clock.json").write_bytes(encode(dict(c,elapsed_ns=100,wall_ns=100)))
                if payload:
                    with self.assertRaises(ValueError):
                        S["replay"](root,p)

    def test_frozen_source_in_memory(self):
        if not NATIVE:
            self.skipTest("pass --engine for pinned native sources")
        files=G["files"](NATIVE)
        self.assertEqual(digest(G["manifest"](files)),S["STAGE"])
        old,new=files["stock.metal"],files["g5.metal"]
        self.assertTrue(new.startswith(old))
        diff=new[len(old):]
        self.assertIn(b"sdpa_rows_two_pass_1<bfloat16_t, 128, 5, 1>",diff)
        self.assertNotIn(b"{",diff)
        self.assertEqual(diff.count(b"host_name"),1)
        patch=files["opt-in.diff"]
        for k in (b"OS_CRITICAL_PASS1",b"p->capacity==17664",b"!packedCache",b"p->count==16385+step",
                  b"PARAM(zero),PARAM(one)",b"osc_rows_d128_bf16_g5_mt1"):
            self.assertIn(k,patch)
        self.assertEqual(files["probe.mm"].count(b"sdpa_two_pass_2_d128_bf16"),1)


if __name__=="__main__":
    p=ArgumentParser(add_help=False)
    p.add_argument("--engine",type=Path)
    args,rest=p.parse_known_args()
    NATIVE=args.engine
    unittest.main(argv=[sys.argv[0],*rest])
