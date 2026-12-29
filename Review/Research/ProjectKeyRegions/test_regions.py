"""Only synthetic CPU receipts and the sealed A/B controls. No checkpoint or device."""
from argparse import ArgumentParser, Namespace
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE=Path(__file__).resolve().parent
m=runpy.run_path(str(HERE/"study.py"))
q=m["Q"]
s=m["tool"](HERE/"stage.py",m["GENERATOR"])
D,E=m["digest"],m["encode"]
STOCK=None
N,CUT=m["N"],m["CUT"]
A,B=m["NAMES"]
BINARY="a"*64


class Digits:
    """No tokenizer files. Known digit, space and stop alphabet through the test stop."""
    def decode(self,ids,skip_special_tokens=False):
        return "".join(str(k-15) if 15<=k<=24 else " " if k==220 else
                       "" if skip_special_tokens and k in (151643,151645) else "!" for k in ids)


def mock_row(p,pin,i):
    # Use only old public timer/sample shapes. All region receipts below are invented.
    _,load,_=q["public_plan"]("sharedk32-32704-01",m["SHARED"])
    obj=load(f"{i%2:02}.json")
    mode=m["MODES"][i//2]
    case=m["NAMES"][i%2]
    command=p["commands"][i]
    obj.update(index=i,pin=pin)
    offset=(i+1)*200_000_000_000-obj["started_ns"]
    for k in ("started_ns","ended_ns"):obj[k]+=offset
    obj["trace"].update(command=command,binary_sha256=BINARY)
    obj["trace"]["samples"][0]["seconds"]+=i*1e-5
    e,=obj["events"]
    # Synthetic KG recovers A, synthetic GK reverts to the original G64 response.
    ref=p["anchors"][mode[0]*2][case]
    e.update(run=command[1],ids=list(ref["ids"]))
    def snapshot(n,kind):
        tag=f"public{mode[0]}" if kind=="public" else f"{i}-{kind}"
        raw=D(tag.encode())
        logical=ref[kind] if mode in ("GG","KK") and kind in ("stop","full") else D((tag+"c").encode())
        if mode=="KK" or (kind=="public" and mode[0]=="K"):
            if kind in ("stop","full"):raw=logical
            else:logical=raw
        split=[CUT,min(N,n)-CUT,max(0,n-N)]
        keys=mode+mode[1]
        live={"live_private_v":D((case+mode[0]).encode())} if n>=N else {}
        return dict(rows=n,physical=raw,canonical=logical,physical_bytes=n*48640,**live,
            canonical_bytes=sum(r*(46080 if k=="G" else 48640) for r,k in zip(split,keys)),
            unequal_pairs=[r if k=="K" else 0 for r,k in zip(split,keys)])
    proof=dict(mode=mode,public=snapshot(CUT,"public"),prompt=snapshot(N,"prompt"),
               full=snapshot(N+63,"full"),stop=snapshot(N+e["ids"].index(151645),"stop"))
    proof["prompt_after"]=dict(proof["prompt"])
    e["regions"]=proof
    e["cache_sha256"]=e["final"][str(i%2)]["cache_sha256"]=proof["full"]["physical"]
    return obj


class Geometry(unittest.TestCase):
    def test_affine_expansion(self):
        # 16 bins per channel, no re-quantization. Check every lane against a
        # G64 oracle for each head, including the last active and first pad.
        for h in range(8):
            for row in (0,2043,2044,30659,30660,32702,32703,32704,32766,32767):
                index=h*32768+row
                for g in range(2):
                    dest=((2*h+g)//2*32768+row)*2+g
                    self.assertEqual(dest,index*2+g)
                    for lane in range(32):
                        self.assertEqual(dest*32+lane,index*64+g*32+lane)
                for ch in range(128):
                    a=index*2+ch//64
                    b=index*4+(ch//4)//8
                    self.assertEqual(a,b//2)
                    for code in (0,1,7,15):
                        self.assertEqual(code*(a%5)+a%7,code*((b//2)%5)+(b//2)%7)
        self.assertEqual(m["extent"]("GG",N+63)[2],32767*46080)
        self.assertEqual(m["extent"]("KK",N+63)[2],32767*48640)
        self.assertEqual(m["extent"]("KG",N+63)[2],CUT*48640+(32767-CUT)*46080)
        self.assertEqual(m["extent"]("GK",N+63)[2],CUT*46080+(32767-CUT)*48640)

    def test_schedule(self):
        commands=s["commands"]()
        self.assertEqual(commands,m["COMMANDS"])
        self.assertEqual([cmd[1][-2:] for cmd in commands],["GG","GG","KK","KK","KG","KG","GK","GK"])
        self.assertEqual([cmd[6] for cmd in commands],[A,B]*4)
        self.assertTrue(all(cmd[2:6]==["forced","0","0","alone"] for cmd in commands))
        self.assertEqual(len(set(c[1] for c in commands)),8)

    def test_source(self):
        if STOCK is None:self.skipTest("provide --combined for source-only dry check")
        files,p=s["compose"](STOCK)
        self.assertEqual(D(E(p)),m["STAGE"])
        before,parent=s["K"]["compose"](STOCK)
        self.assertEqual(D(E(parent)),p["parent_stage"])
        g,metal=s["G"],s["M"]
        self.assertEqual({k for k,v in files.items() if v!=before[k]},
            {g["ENTRY"],g["CONTRACT"],g["READER"],g["HOST"]+"/StopContract.swift",
             metal["KERNEL"],metal["BACKEND"],"build.sh"})
        r=files[g["READER"]].decode()
        self.assertIn("var stopped: Error?",r)
        self.assertNotIn("let stopped = try stop.map",r)
        self.assertEqual(r.count("regionAtStop"),2)
        self.assertIn('"stop": regionAtStop as Any',r)
        self.assertIn("write(values, 3, 64)",r)
        self.assertIn("write(keys, 0, wide ? 64 : 32)",r)
        self.assertIn("buffers[i].data == UnsafeMutableRawPointer",r)
        self.assertIn("guard same else",r)
        t=files[metal["KERNEL"]].decode()
        self.assertEqual(t[t.index("inline float4 osc_unpack4"):],
                         "inline float4 osc_unpack4"+before[metal["KERNEL"]].decode().split("inline float4 osc_unpack4",1)[1])
        mm=files[metal["BACKEND"]].decode()
        self.assertEqual(mm.count('@"OSC_REGION_PRIVATE_G64": regionPrivate64()'),2)
        self.assertIn("#error Missing key region width",t)
        self.assertIn("group.y == 1u && OSC_REGION_PRIVATE_G64",t)
        self.assertIn("ks[2*dest + 1] = bfloat(delta)",t)
        for mode in m["COMMANDS"]:
            self.assertIn(s["json"].dumps(mode),files[g["CONTRACT"]].decode())
        with self.assertRaises(ValueError):s["reader"](r)
        with self.assertRaises(ValueError):s["kernel"](t)


class Replays(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reg=runpy.run_path(str(m["ROOT"]/"scripts/project/registration.py"))
        cls.ctx=(reg,Digits())
        cls.p=m["plan"](cls.ctx,BINARY)
        cls.pin=D(E(cls.p))
        cls.records=[mock_row(cls.p,cls.pin,i) for i in range(8)]

    def setUp(self):
        tmp=TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)/"receipts"
        self.folder.mkdir()
        (self.folder/"plan.json").write_bytes(E(self.p))

    def write(self,rows):
        prev=self.pin
        for i,row in enumerate(rows):
            link=q["marker"](self.p,self.pin,i,prev)
            (self.folder/f"{i:02}.started").write_bytes(E(link))
            (self.folder/f"{i:02}.json").write_bytes(E(row))
            prev=D(E(row))
        return prev

    def report(self):
        return m["collect"](self.folder,self.pin,self.ctx)[-1]

    def analyze(self,rows):
        return m["analyze"](self.ctx,self.p,self.pin,rows)

    def test_join_and_lost_positions(self):
        self.write(self.records)
        result=self.report()
        self.assertTrue(result["complete"] and result["controls_verified"])
        self.assertFalse(result["timing_eligible"] or result["release_qualified"])
        self.assertEqual(result["runs"][0]["quality"]["counts"],dict(correct=0,shifted=2,missing=2))
        self.assertEqual(result["runs"][0]["quality"]["stop_index"],20)
        self.assertEqual(result["runs"][2]["quality"]["stop_index"],27)
        self.assertEqual(result["runs"][2]["versus"]["GG"]["first_id"],4)
        self.assertEqual(result["runs"][3]["versus"]["GG"]["first_id"],31)
        self.assertIsNone(result["runs"][3]["versus"]["GG"]["first_through_stop"])
        self.assertEqual(result["totals"]["GG"],dict(requests=2,fields=8,correct=4,shifted=2,
                                                   missing=2,stopped=2,stopped_exact=1))
        self.assertTrue(result["mixed"]["KG"]["recovered_without_loss"])
        self.assertFalse(result["mixed"]["GK"]["recovered_without_loss"])
        self.assertEqual(result["mixed"]["GK"]["losses"]["KK"],[A])
        out=self.folder.parent/"export"
        self.assertEqual(m["seal"](self.ctx,self.folder,self.pin,out),result)
        replay=q["bind"](m["replay"],context=lambda _:self.ctx)
        self.assertEqual(replay(out,self.pin,result["stamp"],None),result)
        with self.assertRaises(ValueError):replay(out,self.pin,"c"*64,None)

    def test_stop_commitment_cannot_move_across_requests_or_extents(self):
        for src,key,a,b in ((4,"stop","physical","physical"),(4,"stop","canonical","canonical"),
                            (5,"prompt","physical","canonical"),(2,"full","canonical","physical"),
                            (7,"public","physical","physical")):
            with self.subTest(source=src,key=key,a=a,b=b):
                rows=deepcopy(self.records)
                dst=5 if src!=7 else 7
                rows[dst]["events"][0]["regions"]["stop"][b]=rows[src]["events"][0]["regions"][key][a]
                with self.assertRaisesRegex(ValueError,"alias"):
                    self.analyze(rows)

    def test_anchor_holds_and_cannot_continue(self):
        for key in ("stop","full"):
            rows=deepcopy(self.records[:4])
            rows[0]["events"][0]["regions"][key]["canonical"]="c"*64
            self.assertIn(key+" canonical anchor",self.analyze(rows[:1])[0]["failures"])
            with self.assertRaises(ValueError):self.analyze(rows)
        rows=deepcopy(self.records)
        rows[3]["events"][0]["ids"][62]=17
        self.assertIn("forced ID anchor",self.analyze(rows[:4])[3]["failures"])
        self.write(rows[:4])
        report=self.report()
        self.assertFalse(report["controls_verified"])
        self.assertEqual(report["pending"],[4,5,6,7])
        with self.assertRaises(ValueError):m["step"](self.ctx,Namespace(root=self.folder,index=4,pin=self.pin))

    def test_fresh_witness_or_safety_corruption(self):
        edits=[
            lambda r:r["events"][0]["regions"].update(mode="GG"),
            lambda r:r["events"][0]["regions"]["public"].update(physical="7"*64,canonical="7"*64),
            lambda r:r["events"][0]["regions"]["prompt_after"].update(physical="7"*64),
            lambda r:r["events"][0]["regions"]["full"].update(canonical_bytes=32767*46080),
            lambda r:r["events"][0]["regions"]["full"]["unequal_pairs"].__setitem__(2,1),
            lambda r:r["events"][0].update(reused=CUT),
            lambda r:r["events"][0].update(allocated_bytes=32768*46080),
            lambda r:r["events"][0].update(owner_denied=False),
            lambda r:r["events"][0]["ids"].__setitem__(slice(35,41),[17,22,20,24,19,18]),
            lambda r:r["trace"].update(power_end="Battery Power"),
            lambda r:r.update(swap_after=r["swap_before"]+1),
            lambda r:r.update(index=3),
        ]
        for edit in edits:
            rows=deepcopy(self.records[:5])
            edit(rows[-1])
            with self.assertRaises(ValueError):self.analyze(rows)

    def test_private_live_values(self):
        rows=deepcopy(self.records[:5])
        w=rows[-1]["events"][0]["regions"]
        for k in ("prompt","prompt_after","stop","full"):
            w[k]["live_private_v"]="7"*64
        with self.assertRaisesRegex(ValueError,"before seam"):self.analyze(rows)

    def test_terminal_loss(self):
        rows=deepcopy(self.records)
        rows[5]["events"][0]["ids"][1]=21
        self.assertIn("new loss vs G64",self.analyze(rows[:6])[-1]["failures"])
        with self.assertRaises(ValueError):self.analyze(rows)
        self.write(rows[:6])
        self.assertFalse(self.report()["complete"])
        self.assertIsNone(self.report()["mixed"]["KG"]["recovered_without_loss"])
        self.assertEqual(m["seal"](self.ctx,self.folder,self.pin,self.folder.parent/"failed"),self.report())

    def test_unstopped_and_malformed(self):
        rows=deepcopy(self.records[:5])
        e=rows[-1]["events"][0]
        e["ids"]=[220 if x in (151645,151643) else x for x in e["ids"]]
        e["regions"]["stop"]=None
        run=self.analyze(rows)[-1]
        self.assertFalse(run["quality"]["exact_and_stopped"])
        self.assertIsNone(run["quality"]["stop_index"])
        self.assertIn("stop",run["versus"]["KK"]["losses"])
        self.assertIn("no visible stopped answer",run["failures"])
        ids=list(self.p["anchors"]["KK"][A]["ids"])
        ids[6]=18
        score=m["quality"](self.ctx,m["cases"]()[A],ids)
        self.assertFalse(score["exact"])
        self.assertGreater(score["malformed_runs"],0)

    def test_single_use_and_private_failure(self):
        def capture(ctx,args,p):
            if args.index==1:
                (args.root/"01.stderr").write_text("private diagnostic")
                raise ValueError("do not expose child diagnostics")
            return self.records[args.index]
        run=q["bind"](m["step"],attest=lambda *_:BINARY,Q=dict(q,capture=capture),
                      TemporaryDirectory=lambda **kw:TemporaryDirectory(dir=HERE,**kw))
        args=Namespace(root=self.folder,pin=self.pin,index=0)
        self.assertEqual(run(self.ctx,args)["verified"],1)
        with self.assertRaises(ValueError):run(self.ctx,args)
        args.index=1
        self.assertEqual(run(self.ctx,args)["failures"],[dict(index=1,reason="capture failed")])
        self.assertNotIn("diagnostic",(self.folder/"01.failure.json").read_text())
        for args.index in (1,2,4):
            with self.assertRaises(ValueError):run(self.ctx,args)

    def test_unknown_wire_or_witness(self):
        rows=deepcopy(self.records[:1])
        e=rows[0]["events"][0]
        e["regions"]["public"]["raw"]="unexpected"
        with self.assertRaises(ValueError):self.analyze(rows)
        del e["regions"]["public"]["raw"]
        e["regions"]["full"]["canonical_bytes"]=32767*48640
        with self.assertRaises(ValueError):self.analyze(rows)

    def test_mlx_limit_and_missing_receipts(self):
        rows=deepcopy(self.records[:4])
        rows[-1]["events"][0]["peak_mlx_bytes"]=12<<30
        self.assertIn("memory ceiling",self.analyze(rows)[-1]["failures"])
        prev=self.write(self.records[:2])
        self.assertFalse(self.report()["controls_verified"])
        with self.assertRaises(ValueError):m["seal"](self.ctx,self.folder,self.pin,self.folder.parent/"pending")
        marker=self.folder/"02.started"
        marker.write_bytes(E(q["marker"](self.p,self.pin,2,prev)))
        self.assertEqual(self.report()["failures"],[dict(index=2,reason="interrupted")])
        marker.write_bytes(E(q["marker"](self.p,self.pin,2,self.pin)))
        with self.assertRaises(ValueError):self.report()


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--combined",type=Path)
    args,rest=ap.parse_known_args()
    STOCK=args.combined
    unittest.main(argv=[__file__,*rest])
