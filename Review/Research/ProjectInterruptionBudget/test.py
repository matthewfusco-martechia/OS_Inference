"""Portable synthetic sender + optional C++ mock exercising staged production gates."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import os
import runpy
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
S=runpy.run_path(str(HERE/"study.py"))
G=S["helper"](HERE/"stage.py",S["GENERATOR"])
D=S["D"]
Budget=S["Budget"]
SPLIT=HERE.parent/"ProjectDecodeYield"
BASE_SAMPLE=S["helper"](SPLIT/"test_study.py",
    "82fddbf2f7b78edb3a7b72bfda42393911e591d3c85abfef8aa7048a8749b3af")["sample"]


def sample(arm="postnorm",k=16,hit=None):
    if hit is None:
        hit=1 if k==8 else 2
    ctx,plan,event,m,cmd,_,ack=BASE_SAMPLE(8192,"full" if arm=="full" else "quarters",k,hit)
    m["arm"]=arm
    for d in m["decoders"]:
        for q in d["veto"]["steps"]:
            parts=q["completed_blocks"]
            if len(parts)==3:
                parts.pop()
            for j,block in enumerate(parts):
                block["through_layer"]=20*(j+1)
    return ctx,plan,event,m,cmd,arm,ack


def panel():
    rows=[]
    for cmd,arm in zip(*Budget.schedule(8192,"screen"),strict=True):
        v=Budget.verify(*sample(arm,int(cmd[3])))
        rows.append(dict(v,command=cmd,arm=arm,missed_polls=0,swapouts=0,
                         sampled_peak_bytes=10<<30,sampled_below_12_gib=True))
    return rows,dict(n=8192,profile="screen")


def native_mock():
    # Keep the same audited fake device, change only the boundaries,
    # expectations, and adversarial scenarios. No access to actual Metal.
    code=S["read"](SPLIT,"YieldTests.cpp",
        "c10ff68e55873c101eb074aa9de4071a71bdaee00dba2b60435dba5dc951c09a").decode()
    def replace(a,b):
        nonlocal code
        if code.count(a)!=1:
            raise ValueError("stale mock")
        code=code.replace(a,b)
    replace("end = 10; end <= 30; end += 10","end = 20; end <= 40; end += 20")
    replace("write(pos,end-10,end);","write(pos,end-20,end);")
    replace("fault = false;","fault = false, finalFault = false;")
    replace("fault && k == trigger && end == 20","k == trigger && ((fault && end == 20) || (finalFault && end == 40))")
    replace("g->split ? 30 : 0","g->split ? 40 : 0")
    replace("prefix*10","prefix*20")
    replace("hint<=8;","hint<=6;")
    replace("assert(s.blocks == 3);","""assert(s.blocks == 2);
                    assert(s.blocks <= 2);
                    for (unsigned b=0;b<s.blocks;b++) {
                        assert(s.trace[b].through_layer == (b+1)*20);
                        assert(s.trace[b].commit_ns < s.trace[b].completed_ns);
                    }""")
    replace("error.audit();","""error.audit();
            Device fault(n,trigger,0,true);
            fault.finalFault=true;
            fail([&]{fault.run();});
            assert(!fault.busy && !fault.submitting && !fault.attached && fault.ids.size()==trigger);
            fault.audit();
            Device afterHead(n,trigger,6,true);
            afterHead.abort=true;
            assert(!afterHead.run() && afterHead.ids.size()==trigger && !afterHead.trace.resumed.submitted);
            afterHead.audit();""")
    replace("g.boundary(true,true,20,noop)","g.boundary(true,true,40,noop)")
    replace("g.boundary(true,true,10,noop);});\n    fail([&]{g.discard",
            "g.boundary(true,true,20,noop);});\n    fail([&]{g.discard")
    replace("false,true,10,noop","false,true,20,noop")
    replace("true,false,10,noop","true,false,20,noop")
    replace("54 split schedules, 6 aborts, 6 device failures and 6 invalid boundaries verified",
            "42 schedules, 12 aborts, 12 device failures and 6 invalid boundaries verified")
    return code


BASE=None
NATIVE=False


class Tests(unittest.TestCase):
    def test_sealed_clocks(self):
        r=D["report"]()
        self.assertEqual(r["winning_ordinals"],[8,8])
        self.assertFalse(r["advance"] or r["measured_layer40"])
        self.assertEqual(r["work"]["quarters"],dict(prediction_commits=220,
                         partial_commands_A_B=[142,324],commands=686,replayed_layers=40,layer_evaluations=8840))
        self.assertEqual(r["pairs"][1]["saved"]["due_to_visible_ns"],-106251)
        self.assertEqual(r["pairs"][2]["saved"],dict(due_to_submit_ns=-5004000,submit_to_claim_ns=14295459,
                  claim_to_visible_ns=44141917,due_to_visible_ns=53433376))
        for pair in r["pairs"][1:3]:
            self.assertEqual([pair[k]["observed_ordinal"] for k in ("full","quarters")],[17,17])
            self.assertGreater(pair["quarters"]["clocks"]["receipt_after_final_check_ns"],6000000)
        with patch.dict(D["PINS"],{"y-screen-8192-01":"0"*64}):
            self.assertRaises(ValueError,D["published"],"y-screen-8192-01")

    def test_boundary_logic(self):
        for k in (8,16):
            for hit in (0,1,2):
                v=Budget.verify(*sample("postnorm",k,hit))
                self.assertEqual(v["covered_layer"],20*hit)
                self.assertEqual(v["partial_commands_A_B"],[2*(k-1)+hit,54])
                self.assertEqual(v["recomputed_layers"],20*hit)
                self.assertEqual(v["agent_commands"],v["committed"]+v["completed_blocks"])
                self.assertEqual(v["arrival_ns"],v["late_ns"]+v["submit_ns"])
                self.assertEqual(v["clocks"]["due_to_drain_ns"]+v["drain_to_claim_ns"],
                                 v["late_ns"]+v["queue_ns"])
            self.assertTrue(Budget.verify(*sample("full",k))["received_during_whole_step"])
            missed=Budget.verify(*sample("postnorm",k,-1))
            self.assertEqual((missed["detected_ordinal"],missed["covered_layer"]),(k+1,0))

    def test_reject_inconsistent_checkpoint_and_missed_boundary(self):
        for bad in ("missing","extra","layer","post","marker","counter","ready","missed","past",
                    "policy","ids","ownership","cache","clocks","depth"):
            with self.subTest(bad=bad),self.assertRaises((TypeError,ValueError,AssertionError,KeyError)):
                args=sample()
                e,m=args[2:4]
                d=m["decoders"][0]
                q=d["veto"]["steps"][15]
                blocks=q["completed_blocks"]
                if bad=="missing": d["veto"]["steps"][0]["completed_blocks"].pop()
                if bad=="extra": blocks.append(dict(blocks[-1]))
                if bad=="layer": blocks[1]["through_layer"]=39
                if bad=="post": blocks[1]["completed_ns"]+=1
                if bad=="marker": m["arm"]="full"
                if bad=="counter": d["veto"]["committed"]+=1
                if bad=="ready": blocks[0]["ready_ns"]=blocks[0]["commit_ns"]+1
                if bad=="missed": blocks[0]["completed_ns"]=e["received_ns"]+1
                if bad=="past": blocks[1]["ready_ns"]=e["received_ns"]+1
                if bad=="policy": q["rechecked"]=False
                if bad=="ids": e["agent_a"]["ids"][-1]-=1
                if bad=="ownership": e["owner_denied"]=False
                if bad=="cache": e["chat"]["cache_sha256"]="f"*64
                if bad=="clocks": e["submit_ns"]=e["signal_ns"]+1
                if bad=="depth": d["depth"]=2
                Budget.verify(*args)

    def test_receipt_earlier_than_commit_cannot_win(self):
        args=sample()
        e,m=args[2:4]
        block=m["decoders"][0]["veto"]["steps"][15]["completed_blocks"][-1]
        block["commit_ns"]=e["received_ns"]+1
        self.assertFalse(Budget.verify(*args)["covered_layer"])

    def test_no_lateness_or_service_credit(self):
        a=Budget.verify(*sample("full"))
        b=Budget.verify(*sample())
        self.assertTrue(S["wins"](a,b))
        for key in ("submit_to_drain_ns","due_to_drain_ns","due_to_claim_ns"):
            before=deepcopy(b)
            before["clocks"][key]=a["clocks"][key]
            self.assertFalse(S["wins"](a,before))
        for key in ("queue_ns","arrival_ns","submit_ns"):
            self.assertFalse(S["wins"](a,dict(b,**{key:a[key]})))
        self.assertFalse(S["wins"](a,dict(b,covered_layer=20)))
        self.assertFalse(S["wins"](a,dict(b,detected_ordinal=17)))

    def test_decision(self):
        base,p=panel()
        r=Budget.outcome(base,p)
        self.assertTrue(r["complete"] and r["advance"])
        self.assertFalse(r["paired_p95_established"] or r["release_qualified"])
        self.assertEqual(r["winning_ordinals"],[8,16,16,8])
        self.assertEqual(r["layer40_inflight"],2)
        self.assertEqual(r["by_arm"]["postnorm"]["decode"]["completed_blocks"],310)
        self.assertEqual(r["by_arm"]["postnorm"]["decode"]["recomputed_layers"],120)
        view=runpy.run_path(str(HERE.parent/"ProjectOutcomes/report.py"))["interruption_windows"]
        raw={"runs":base}
        rendered=view("example",r,raw)
        for part in ("4 of four","2 of two","120 layers","Due to drain","Submit to drain"):
            self.assertIn(part,rendered)
        for mask in (dict(release_qualified=True),dict(layer40_inflight=1),dict(n=32704)):
            self.assertRaises(ValueError,view,"example",dict(r,**mask),raw)
        self.assertFalse(Budget.outcome(base[:-1],p)["advance"])
        self.assertRaises(ValueError,Budget.outcome,base[1:],p)
        for key,value in (("covered_layer",20),("on_time_service",False),("ticket_correct",False),
                   ("finish_ns",10**16),("sampled_peak_bytes",11<<30),("swapouts",1),("missed_polls",1),
                   ("exact",1),("arrival_ns",10**16),("sampled_below_12_gib",False)):
            with self.subTest(key=key):
                mutated=deepcopy(base)
                for row in mutated:
                    if row["value"]==16 and row["arm"]=="postnorm":
                        row[key]=value
                self.assertFalse(Budget.outcome(mutated,p)["advance"])

    def test_schedule(self):
        jobs,arms=Budget.schedule(8192,"screen")
        self.assertEqual([int(j[3]) for j,a in zip(jobs,arms) if j[2]=="decode" and a=="full"],[8,16,16,8])
        self.assertEqual(Budget.files()["prior"]["delay_ns"],{"8":8000000,"16":22000000})
        self.assertEqual(Budget.options("full")["OS_PROJECT_INTERRUPTION_BUDGET"],"1")
        self.assertEqual(Budget.options("postnorm")["OS_PROJECT_WARM_RING"],"one")
        self.assertRaises(ValueError,Budget.schedule,32704,"screen")
        self.assertRaises(ValueError,Budget.options,"quarters")

    def test_mock_source(self):
        self.assertIn("through_layer",native_mock())

    def test_stage(self):
        if BASE is None:
            self.skipTest("supply --base for pinned source inspection")
        files=G["generate"](BASE)
        old=G["Y"]["generate"](BASE)
        self.assertEqual(G["digest"](files),Budget.source)
        self.assertEqual(sorted(Path(k).name for k in files if files[k]!=old[k]),
            ["BeforeCommit.hpp","InteractiveProducer.swift","MetalBackend.mm","VetoControl.swift",
             "WarmControl.swift","WarmRing.h"])
        name=G["S"]+"InteractiveProducer.swift"
        left,step=files[name].split(b"#if OS_PROJECT_VETO\n")
        added,right=step.split(b"#endif\n",1)
        self.assertIn(b'if trigger == "token"',added)
        self.assertEqual(left+right,(BASE/name).read_bytes())
        mm=files[G["METAL"]].decode()
        # No new math, unchanged final recheck, no token feedback in partial buffers.
        self.assertEqual(mm.replace("&& (i+1 == 20 || i+1 == 40)","&& !last && (i+1)%10 == 0"),
                         old[G["METAL"]].decode())
        anchors=["residual(h,r2,last ? finalNorm", "check->boundary(", "proj(output,xf,logits",
                 "dispatch(argmax,", "check->discard(", "commands[s] = cb;"]
        positions=[mm.index(v) for v in anchors]
        self.assertEqual(sorted(positions),positions)
        self.assertIn("check && check->split",mm)
        self.assertIn("gate.split = recheck && trace.split;",files[G["GATE"]].decode())
        with TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)/"empty"
            self.assertEqual(G["stage"](BASE,root),Budget.source)
            self.assertEqual(G["stage"](BASE,root,True),Budget.source)
            self.assertRaises(FileExistsError,G["stage"],BASE,root)
            (root/G["METAL"]).write_text("changed")
            self.assertRaises(ValueError,G["stage"],BASE,root,True)

    def test_cpp(self):
        if BASE is None or not NATIVE:
            self.skipTest("supply --base and --native for the fake device")
        with TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)
            files=G["generate"](BASE)
            for name in (G["GATE"],G["S"]+"WarmRing.h",G["C"]+"DynamicDecode.hpp"):
                (root/Path(name).name).write_bytes(files[name])
            (root/"test.cpp").write_text(native_mock())
            env=dict(os.environ,TMPDIR=tmp,CLANG_MODULE_CACHE_PATH=tmp+"/cache")
            subprocess.run(["c++","-std=c++17","-Wall","-Wextra","-Werror","-DOS_PROJECT_DYNAMIC",
                            "-DOS_PROJECT_WARM","-DOS_PROJECT_VETO","test.cpp","-o","exercise"],
                           cwd=root,env=env,check=True)
            subprocess.run([root/"exercise"],cwd=root,env=env,check=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--base",type=Path)
    parser.add_argument("--native",action="store_true")
    args=parser.parse_args()
    BASE,NATIVE=args.base,args.native
    unittest.main(argv=[__file__])
