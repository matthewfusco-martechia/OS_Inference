"""Source, sealed parent and fabricated clock tests. No device required."""
from copy import deepcopy
from pathlib import Path
import runpy
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
M=runpy.run_path(str(HERE/"study.py"))
B,S,V=M["Bindings"],M["S"],M["V"]
T=runpy.run_path(str(HERE.parent/"ProjectPathCheck/test_veto.py"))
R=runpy.run_path(str(HERE/"baseline.py"))


def synthetic(event,marker,arm):
    marker["arm"]=arm
    for decoder in marker["decoders"]:
        log=decoder["veto"]
        log["binding"]={}
        agent=event[("agent_a","agent_b")[decoder["slot"]]]
        if agent["native_resume_ns"] is None:
            continue
        planes=240 if arm=="park" else 0
        log["binding"]=dict(saved_planes=planes,restored_planes=planes,
            release_start_ns=agent["drained_ns"]-30,release_end_ns=agent["drained_ns"]-10,
            rebind_start_ns=agent["native_resume_ns"]+1,rebind_end_ns=agent["native_resume_ns"]+5)


def example(n=8192,arm="park",trigger=8,timing="encoding"):
    args=list(T["example"](n,"recheck",trigger,timing))
    args[5]=arm
    synthetic(args[2],args[3],arm)
    return args


def panel(n=8192,gain=None):
    if gain is None:
        gain=M["FLOOR"][n]
    rows=[]
    for cmd,arm in zip(*B.schedule(n,"screen"),strict=True):
        signal=int(cmd[3])
        row=B.verify(*example(n,arm,signal))
        row.update(command=cmd,arm=arm,missed_polls=0,swapouts=0,
                   sampled_peak_bytes=10000,sampled_below_12_gib=True)
        # Fabricate differences only for the policy aggregation test.
        if signal and arm=="rebuild":
            for key in ("intended","submit","first_delivery","first_callback","queue",
                        "detection_to_drain","release_cost"):
                row[key+"_ns"]+=gain
        rows.append(row)
    return rows,dict(n=n,profile="screen")


class Checks(unittest.TestCase):
    def test_staging(self):
        parent=HERE.parents[2]/"project-sender-fault"
        if not parent.exists():
            self.skipTest("private parent absent")
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            slot=Path(tmp)/"stage"
            self.assertEqual(S["stage"](parent,slot),B.source)
            self.assertEqual(M["L"]["C"]["native"](slot),B.source)
            self.assertEqual(S["stage"](parent,slot,True),B.source)
            original=S["inventory"](parent)
            new=S["inventory"](slot)
            self.assertEqual({k for k in new if new[k]!=original.get(k)},
                {S["BUILD"],*(S["CORE"]+s for s in ("Backend.hpp","DynamicDecode.hpp","Engine.cpp",
                 "Metal/MetalBackend.mm","ProjectPrefix.cpp","PublicBindings.hpp")),
                 *(S["HOST"]+s for s in ("WarmRing.h","WarmControl.swift","VetoControl.swift"))})
            backend=new[S["CORE"]+"Metal/MetalBackend.mm"]
            self.assertIn(b"return restore ? projectCache.size() : 0;",backend)
            self.assertIn(b"cache.clear();\n        projectCache.clear();",backend)
            self.assertIn(b"if (!restore) for",backend)
            self.assertIn(b"ringIdle(),backing",backend)
            with self.assertRaises(FileExistsError):
                S["stage"](parent,slot)
            (slot/S["CORE"]/"PublicBindings.hpp").write_text("corrupt")
            with self.assertRaises(ValueError):
                S["stage"](parent,slot,True)
            with self.assertRaises(ValueError):
                S["render"](slot)

    def test_original_windows(self):
        for n in (8192,32704):
            for event,marker,r,refs in R["rows"](n):
                if r["arm"]!="recheck":
                    continue
                expected=(6144 if n==8192 else 30720)*46080
                for arm in M["ARMS"]:
                    data=deepcopy(marker)
                    synthetic(event,data,arm)
                    stat=M["window"](event,data,arm)
                    self.assertEqual(stat["wrapped_span_bytes"],
                                     expected if arm=="park" and r["mode"]=="decode" else 0)
                    self.assertEqual(data,marker)
                    data.pop("arm")
                    for decoder in data["decoders"]:
                        decoder.pop("veto")
                    V["W"]["checker"]()(event,refs,event["run"],data,"one")
            profile=R["profile"](n)["recheck_decode"]
            self.assertAlmostEqual(profile["after_discard_to_drain"],1.68212 if n==8192 else 4.06443)

    def test_screen(self):
        for n in (8192,32704):
            for arm in M["ARMS"]:
                self.assertEqual(B.options(arm),dict(OS_PROJECT_WARM="1",OS_PROJECT_WARM_RING="one",
                                                     OS_PROJECT_BINDINGS=arm))
                self.assertEqual(B.verify(*example(n,arm,0))["suspended_planes"],0)
                for k in (8,16):
                    for timing in ("early","encoding","late"):
                        r=B.verify(*example(n,arm,k,timing))
                        self.assertEqual(r["arrival_in_encoding"],timing=="encoding")
                        self.assertEqual(r["release_cost_ns"],20)
                        self.assertEqual(r["task_exact"]["agent_a"],n==8192)
            rows,p=panel(n)
            result=B.outcome(rows,p)
            self.assertTrue(result["advance"])
            self.assertFalse(result["paired_p95_established"] or result["release_qualified"])
            self.assertFalse(B.outcome(rows[:-1],p)["advance"])
            self.assertFalse(B.outcome(*panel(n,M["FLOOR"][n]-1))["advance"])
            for key in (*V["PEAKS"],"missed_polls","swapouts","finish_ns","rebind_cost_ns"):
                changed=deepcopy(rows)
                changed[3][key]=10**17
                self.assertFalse(B.outcome(changed,p)["advance"])
            rows[3]["arrival_in_encoding"]=False
            self.assertFalse(B.outcome(rows,p)["advance"])
            with self.assertRaises(ValueError):
                B.outcome(rows[::-1],p)
        with self.assertRaises(ValueError):
            B.options("one")

    def test_tampering(self):
        for key,value in (("saved_planes",0),("restored_planes",True),("release_start_ns",0),
                          ("release_end_ns",10**15),("rebind_start_ns",3),("rebind_end_ns",10**15),
                          ("unregistered",1)):
            args=example()
            args[3]["decoders"][0]["veto"]["binding"][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                B.verify(*args)
        for case in ("owner","overlap","receipt","drop","reuse","private","stale"):
            args=example()
            e,m=args[2:4]
            a,b=[d["veto"] for d in m["decoders"]]
            if case=="owner": e["owner_denied"]=False
            if case=="overlap": a["binding"]["release_start_ns"]=a["steps"][7]["discarded_ns"]-1
            if case=="receipt": b["binding"]=deepcopy(a["binding"])
            if case=="drop": a["steps"][7]["ordinal"]=7
            if case=="reuse": e["chat"]["reused"]=6144
            if case=="private": e["agent_a"]["cache_sha256"]="f"*64
            if case=="stale": e["chat"]["admission"]["paused"]=0
            with self.subTest(case=case),self.assertRaises(ValueError):
                B.verify(*args)


if __name__=="__main__":
    unittest.main()
