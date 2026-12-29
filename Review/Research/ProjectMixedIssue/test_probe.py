"""Model-free tests. No shell, SDK or accelerator is used in the default suite."""
import argparse
import itertools
from pathlib import Path
import runpy
import struct
from tempfile import TemporaryDirectory
import unittest

HERE=Path(__file__).resolve().parent
P=runpy.run_path(str(HERE/"probe.py"))
S=P["S"]
sha,enc,analyze=[P[k] for k in ("sha","enc","analyze")]
STAGE="d15e2e1689695d6fda198f74fd373c6645813b0c2e9fb190ae2f0d952e6d017f"


def fake():
    result=[dict(device=P["DEVICE"],ram=48<<30,shader=P["SHADER"])]
    for i,(k,n) in enumerate(P["SHAPES"]):
        for kind in range(3):
            key=bytes((i,kind))
            result+=[dict(audit=i,fixture=kind),dict(words=8192*k//16,input=P["inputs"](kind),
                     fp32=[sha(key+b"f")]*2,bf16=[sha(key+b"b")]*2,
                     reference_tail=P["PRIOR"][i][kind-1] if kind else sha(key),
                     bad32=0,bad16=0,first_step=0,nonfinite=0)]
    result.append(dict(arithmetic_exact=True))
    for i,(k,n) in enumerate(P["SHAPES"]):
        result.append(dict(timing=i,input=P["inputs"](2),tiles=[2*n*11//16,2*n*5//16]))
        for t,arm in enumerate(P["ORDER"]):
            duration=[12,8,20][arm]*1_000_000
            result.append(dict(trial=t,arm=arm,words=2048*n,gpu_ns=duration,host_ns=duration+5000))
    return result+[dict(complete=True)]


def fp(x):
    return struct.unpack("<f",struct.pack("<f",x))[0]


def row(raw,r):
    return [struct.unpack("<f",b"\0\0"+raw[i:i+2])[0] for i in range(64*r,64*(r+1),2)]


class Tests(unittest.TestCase):
    def test_inputs(self):
        x,w=[S["fixture"](1,l) for l in (True,False)]
        a=[row(x,r) for r in range(128)]
        b=[row(w,r) for r in range(512)]
        dots=[sum(u*v for u,v in zip(a[r],b[64*(r//16)+c])) for r in range(128) for c in range(64)]
        for i,(k,n) in enumerate(P["SHAPES"]):
            self.assertEqual(sha(struct.pack("<8192f",*(v*(k//32) for v in dots))),P["PRIOR"][i][0])
        z=row(S["fixture"](0,True),0)
        self.assertEqual([j for j,x in enumerate(z) if x],[0,7,8])
        self.assertEqual(fp(fp(z[0]+z[7])+z[8]),0)
        self.assertNotEqual(fp(fp(z[0]+z[8])+z[7]),0)
        self.assertEqual(P["inputs"](2)[0],"ad473cb65b7bbbd0adb260cc5d62c4fc70bc952c20f5089bddf3276a6edb44ad")

    def test_coverage(self):
        # Trace storage is [step, eight 16x64 outputs]. Check every lane exactly once.
        addr=[]
        for lane in range(32):
            r=((lane>>2)&4)|((lane>>1)&3)
            c=(((lane>>2)&2)|(lane&1))*4
            addr.extend((r+(t//4)*8)*64+c+t%4+16*p for t in range(8) for p in range(4))
        self.assertEqual(sorted(addr),list(range(1024)))
        legacy=[(i*8+r)*64+j*8+c for i in range(2) for j in range(8)
                for r in range(8) for c in range(8)]
        self.assertEqual(sorted(legacy),sorted(addr))
        for k,n in P["SHAPES"]:
            parts=[2*n*f//16 for f in (11,5)]
            self.assertEqual(sum(parts)*1024,2048*n)
            self.assertTrue(all(t%8==0 for t in parts))
            self.assertEqual((k//32*2-1)*8192+7*1024+1023,k//16*8192-1)
        self.assertEqual(sorted(map(tuple,S["ROUNDS"])),list(itertools.permutations(range(3))))
        self.assertEqual(sha(S["manifest"](P["SHADER"])),STAGE)

    def test_preflight_rejection(self):
        rows=fake()[:3]
        rows[2]["fp32"][1]=sha(b"changed")
        rows[2].update(bad32=1,first_step=1)
        out=analyze(rows,0)
        self.assertFalse(out["arithmetic_exact"])
        self.assertEqual(out["checks"][0]["first_bad_k"],16)
        self.assertEqual(out["timing_commands_including_warmups"],0)
        self.assertFalse(out["sensitivity"])
        with self.assertRaises(ValueError):
            analyze(rows+fake()[3:],0)
        rows[2].update(bad32=0)
        with self.assertRaises(ValueError):
            analyze(rows,0)
        with self.assertRaises(ValueError):
            analyze(fake()[:4],0)

    def test_balanced(self):
        result=analyze(fake(),0)
        self.assertTrue(result["arithmetic_exact"] and result["complete"])
        self.assertFalse(result["promotion"] or result["eligible_for_release"])
        for n,d in result["sensitivity"].items():
            self.assertTrue(d["proxy_signal"] and not d["promotion"])
            expected=2*2048*5120*17408/8e9
            self.assertAlmostEqual(d["estimated_useful_tops"]["nax_classic"],
                                   expected*(int(n)-1)/(8192 if n=="8192" else 32768))
        slow=fake()
        for r in slow:
            if r.get("arm")==1:
                r.update(gpu_ns=16_000_000,host_ns=16_100_000)
        self.assertFalse(analyze(slow,0)["sensitivity"]["8192"]["proxy_signal"])
        for cut in (0,1,2,5,13,14,15,24,33):
            stop=analyze(fake()[:cut],"interrupted")
            self.assertFalse(stop["timing_results"] or stop["sensitivity"])
        self.assertFalse(analyze(fake(),0,False)["complete"])

    def test_tamper(self):
        for idx,key,value in [(0,"shader",sha(b"other")),(1,"fixture",True),(2,"words",1),
                              (2,"input",P["inputs"](1)),(4,"reference_tail",sha(b"forged")),
                              (6,"bad16",True),(8,"first_step",2),(13,"arithmetic_exact",1),
                              (14,"tiles",[32,64]),(15,"trial",1),(16,"gpu_ns",-3),
                              (17,"host_ns",1),(20,"arm",False),(-1,"complete",False)]:
            data=fake()
            data[idx][key]=value
            with self.assertRaises(ValueError,msg=str((idx,key))):
                analyze(data,0)
        with self.assertRaises(ValueError):
            P["parse"](b'{"x":1,"x":2}')

    def test_partial_and_replay(self):
        with TemporaryDirectory(dir=HERE) as directory:
            out=Path(directory)
            records=out/"records"
            records.mkdir()
            reg=P["plan"](sha(b"dummy"))
            pin=sha(reg)
            (records/"plan.json").write_bytes(reg)
            partial=b"".join(enc(e) for e in fake()[:14])+b'{"tim'
            (records/"events.jsonl").write_bytes(partial)
            with self.assertRaises(ValueError):
                P["replay"](out,pin)
            obj=P["replay"](out,pin,partial=True)
            self.assertEqual(obj["incomplete_event_bytes"],5)
            self.assertTrue(obj["clock_missing"])
            self.assertFalse(obj["sensitivity"] or obj["promotion"])
            full=b"".join(enc(e) for e in fake())
            (records/"events.jsonl").write_bytes(full)
            clock=dict(pin=pin,events=sha(full),elapsed_ns=1_000_000_000,wall_ns=1_000_000_000,
                       power=["AC Power"]*2,swapouts=0,exit=0)
            (records/"clock.json").write_bytes(enc(clock))
            out1=P["replay"](out,pin)
            self.assertTrue(out1["complete"])
            (records/"clock.json").write_bytes(enc(dict(clock,swapouts=1)))
            self.assertFalse(P["replay"](out,pin)["complete"])
            with self.assertRaises(ValueError):
                P["replay"](out,pin,out1["evidence_sha256"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path)
    args=parser.parse_args()
    if args.source:
        S["sdk"]()
        S["prior"]()
        raw=S["shader"](args.source)
        if sha(raw)!=P["SHADER"]:
            raise ValueError("shader mismatch")
        print("private shader",sha(raw))
    print("stage",sha(S["manifest"](P["SHADER"])))
    unittest.main(argv=[__file__])
