"""Synthetic events and approvals. Never compile, run a child or touch a model."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
P=runpy.run_path(str(HERE/"pilot.py"))
A,B,V,Q=(P[k] for k in ("A","B","V","Q"))
U=HERE.parent/"ProjectFirstTurnReady/test_ready.py"
A["read"](U,"72be953f16d210b6f96221a59e4546cc3f95a2e1fda43ae3cb6b38cdd0321647")
Y=runpy.run_path(str(U))
F=Y["F"]
sha,enc,put=A["sha"],A["enc"],A["put"]
SOURCE=False
BUILD=dict(stage=B["STAGE"],inputs=B["S"]["INPUTS_PIN"],binary="e"*64,count=195,
           native=F["BUILD"]["objects"],cmlx="a"*64,listing="b"*64,
           units={"device":"c"*64,"quantized":"d"*64})


def boundary(s):
    row=F["boundary"](s)
    row["unix_ns"]+=1000*10**9
    return row


def rows(doc,job,previous):
    r=Y["event"](job,previous)
    for k in ("start","end"):
        r[k]["unix_ns"]+=1000*10**9
    r["binary"]=r["trace"]["binary_sha256"]=doc["build"]["binary"]
    return r


def hashes(root):
    return sha(enc({p.name:sha(p.read_bytes()) for p in root.iterdir()}))


class Pilot(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temp.cleanup)
        self.path=Path(temp.name)
        old=self.path/"parent"
        old.mkdir()
        F["record"](old)
        self.turn=(old,F["PIN"],hashes(old))
        self.prior=V["parent"](*self.turn)
        self.doc=V["plan"](BUILD,self.prior)
        self.pin=sha(enc(self.doc))
        self.slot=self.path/"fresh"
        (self.slot/"reader").mkdir(parents=True)
        self.root=self.slot/"trial"
        self.root.mkdir()
        put(self.root/"plan.json",self.doc)

    def fill(self,mutate=lambda row:None,n=6):
        b=boundary(0)
        put(self.root/"started.json",b)
        previous=sha(enc(b))
        for job in Q["JOBS"][:n]:
            r=rows(self.doc,job,previous)
            mutate(r)
            put(self.root/("%02d.json"%job["index"]),r)
            previous=sha(enc(r))
        if n==6:
            put(self.root/"closed.json",dict(pin=self.pin,previous=previous,end=boundary(250)))
        return previous

    def replay(self,partial=False):
        return V["replay"](self.root,self.pin,hashes(self.root),*self.turn,partial=partial)

    def test_full_and_pins(self):
        self.fill()
        report=self.replay()
        self.assertEqual((report["verified"],report["exact_ids"],report["correct_stops"]),(6,30,12))
        self.assertTrue(report["covered_signal"])
        self.assertFalse(report["release"] or report["fresh_credit"] or report["dispatch"])
        self.assertEqual(report["timed_visible_misses"],[2,0])
        self.assertEqual(report["prerequisite"]["control_roots"],F["ROOTS"])
        self.assertEqual([x["audit"] for x in report["attempts"]],[False]*4+[True]*2)
        self.assertEqual([x["ready"] for x in report["attempts"]],[False,True,True,False,False,True])
        self.assertRaises(ValueError,V["replay"],self.root,self.pin,"3"*64,*self.turn)
        self.assertRaises(ValueError,V["replay"],self.root,"2"*64,hashes(self.root),*self.turn)
        self.assertRaises(ValueError,V["replay"],self.root,self.pin,None,*self.turn)
        put(self.root/"unbound.json",{})
        self.assertRaises(ValueError,self.replay)

    def test_stopped_and_unsealed(self):
        prev=self.fill(n=2)
        self.assertRaises(ValueError,self.replay)
        self.assertEqual(self.replay(True)["failure"]["phase"],"unsealed interruption")
        state=dict(P["reset"]("worker"),exit=78,launched=True,elapsed_ns=20*10**9)
        put(self.root/"failure.json",dict(pin=self.pin,previous=prev,index=2,**state))
        fail=self.replay(True)
        self.assertEqual((fail["verified"],fail["failure"]["exit"]),(2,78))
        self.assertFalse(fail["complete"])
        self.assertNotIn("covered_signal",fail)
        self.assertRaises(ValueError,self.replay)
        put(self.root/"closed.json",dict(pin=self.pin,previous=prev,end=boundary(251)))
        self.assertRaises(ValueError,self.replay,True)

    def test_prerequisite(self):
        old,pin,h=self.turn
        for p,e in ((pin,V["FAILED"]),(None,h),(pin,None),("0"*64,h),(pin,"a"*64)):
            self.assertRaises(ValueError,V["parent"],old,p,e)
        s=self.path/"failed"
        s.mkdir()
        F["record"](s,count=12)
        self.assertRaises(ValueError,V["parent"],s,pin,hashes(s))
        t=self.path/"safety"
        t.mkdir()
        def corrupt(r):
            if r["job"]["index"]==13:
                r["result"]["warm"]["window"]["post_roots"][0]="8"*64
        F["record"](t,change=corrupt)
        self.assertRaises(ValueError,V["parent"],t,pin,hashes(t))
        self.assertRaises(ValueError,P["after"],F["boundary"](0),self.prior)
        self.assertRaises(ValueError,P["location"],"turn-window-02")

    def test_first_answer_bound_to_parent(self):
        def change(r):
            w=r["result"]["warm"]["window"]
            w["post_roots"][0]="6"*64
            if r["job"]["audit"]:
                r["result"]["window"]["active_sha256"]="6"*64
        self.fill(change)
        self.assertRaises(ValueError,self.replay)

    def test_identity_and_flags(self):
        self.assertRaises(ValueError,V["plan"],dict(BUILD,binary=self.prior["binary"]),self.prior)
        for delta in (dict(stage="a"*64),dict(count=194),dict(units={"device":"a"*64}),
                      dict(native={}),dict(binary=B["S"]["STOCK_PIN"])):
            self.assertRaises(ValueError,B["validate"],dict(BUILD,**delta))
        with patch.dict("os.environ",{"OS_FOLLOW_PRIME":"1","OS_TURN_WINDOW":"1"}):
            for job in Q["JOBS"]:
                env=P["environment"](self.doc,job,Path("synthetic"))
                self.assertNotIn("OS_FOLLOW_PRIME",env)
                self.assertEqual(env["OS_TURN_WINDOW"],"0")
                self.assertEqual(env["OS_FIRST_READY"],str(int(job["ready"])))
        bad=deepcopy(self.doc)
        bad["proposal"]["flags"][1]["OS_FIRST_READY"]="0"
        self.assertRaises(ValueError,P["environment"],bad,Q["JOBS"][1],Path("dummy"))

    def test_metal_attribution(self):
        root=self.path/"two words"
        out=root/"build"/B["T"].SWIFTBUILD
        out.mkdir(parents=True)
        obj=[]
        for key,name in B["EDITED"].items():
            p=out/(key+"-"+"2"*32+".o")
            p.write_bytes(key.encode())
            p.with_suffix(".d").write_text("    "+str(root/"package"/name).replace(" ","\\ ")+" \\\n")
            obj.append(p)
        self.assertEqual(set(B["unit_objects"](root,obj)),{"quantized","device"})
        self.assertRaises(ValueError,B["unit_objects"],root,obj*2)
        obj[1].with_suffix(".d").write_text("    cpu/quantized.cpp\n")
        self.assertRaises(ValueError,B["unit_objects"],root,obj)

    def synthetic_collect(self,abort=None):
        calls=[]
        def event(slot,doc,job,model,origin,previous,state):
            calls.append(job["index"])
            state.update(launched=True,elapsed_ns=23*10**9,phase="sampling")
            if job["index"]==abort:
                raise InterruptedError()
            r=rows(doc,job,previous)
            if abort=="state" and not job["index"]:
                r["result"]["warm"]["window"]["post_roots"][0]="a"*64
            if abort=="pressure" and not job["index"]:
                r["peak_rss"]=12<<30
            state["exit"]=0
            return r
        L=dict(P["L"],guard=lambda start=None:boundary(0 if not start else 250),identities=lambda m:())
        old=P["collect"].__globals__
        with patch.dict(old,{"event":event,"L":L,"stable":lambda *a:None}),\
                patch("signal.signal"),patch("signal.setitimer"),patch("signal.pthread_sigmask"),\
                redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
            def run():
                return P["collect"](self.slot,self.pin,self.path,self.turn)
            if abort is not None:
                self.assertRaises((ValueError,InterruptedError),run)
                out=self.replay(True)
            else:
                out=run()
                self.assertEqual(out,self.replay())
            self.assertRaises(ValueError,run)
        self.assertEqual(len(calls),6 if abort is None else (abort if isinstance(abort,int) else 0)+1)
        return out

    def test_collect(self):
        self.assertEqual(self.synthetic_collect()["verified"],6)

    def test_stop_and_retain(self):
        result=self.synthetic_collect(2)
        self.assertEqual(result["failure"]["index"],2)
        self.assertEqual(result["failure"]["phase"],"interrupted")
        self.assertEqual(result["verified"],2)

    def test_parity_failure(self):
        self.assertEqual(self.synthetic_collect("state")["failure"]["index"],0)

    def test_pressure_failure(self):
        self.assertEqual(self.synthetic_collect("pressure")["failure"]["index"],0)

    def test_dry(self):
        if not SOURCE:
            self.skipTest("requires pinned public source checkout")
        trial=B["dry"]()
        self.assertEqual(trial["original_objects"],20)
        self.assertEqual(trial["source"],D_STAGE)
        self.assertFalse(trial["launch"])


D_STAGE="2a0d0c8de3933e4b10935cc4d5363859e5ded5efb55fc68a985f03a7794d8542"
if __name__=="__main__":
    if "--source" in sys.argv:
        SOURCE=True
        sys.argv.remove("--source")
    unittest.main()
