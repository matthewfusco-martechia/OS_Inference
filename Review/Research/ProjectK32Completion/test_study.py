"""Synthetic telemetry with the four published token prefixes. No device calls."""
import argparse
from contextlib import redirect_stdout
import copy
import io
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
K=runpy.run_path(str(HERE/"study.py"))
S,C,F,W,enc,digest,put,review,outer,marker,route,registration=(K[k] for k in
    ("S","C","F","W","enc","digest","put","review","outer","marker","route","registration"))
SOURCE=None
NS=10**9
GIB=1<<30


class Numeric:
    def decode(self,ids,skip_special_tokens=True):
        return "".join(str(i-15) if 15<=i<=24 else " " if i==220 else "" if i in
                       W["STOPS"] and skip_special_tokens else "?" for i in ids)


def frame(j,r):
    lines=[f'R {j["arm"]} natural 32704 {j["prompt"]}\n']
    lines.extend(f"I {i} {v[0]} {v[1]}\n" for i,v in enumerate(r["events"]))
    lines.append(f'D {len(r["events"])} {r["engine_drain_ns"]} {r["cache_rows"]}\n')
    return "".join(lines).encode()


def restamp(e,j):
    r=e["clock"]
    e["wire_sha256"]=digest(frame(j,r))
    e["side_order"]=sorted(e["state"])
    e["stderr_sha256"]=digest(S["PROBE"]+enc(e["state"]))


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=cls.parent=K["published"](K["BANK"])
        p.tok=Numeric()
        p.cases={k:K["lib"]["cases"]()[k] for k in K["CASES"]}
        cls.build=dict(stage=K["STAGE"],binary="c"*64,build_inputs=digest(enc(
            dict(stage=K["STAGE"],objects=p.plan["objects"]))))
        cls.prefix={name:K["parse"](K["bounded"](p.folder/f"{2*i:02}.trace.json"))
                    ["route"]["active_kv"]["prefill"]["planes"] for i,name in enumerate(K["CASES"])}
        cls.plan=registration(cls.build,p)
        cls.pin=digest(enc(cls.plan))

    def setUp(self):
        temp=TemporaryDirectory(dir=HERE)
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)/"data"
        self.root.mkdir(mode=0o700)
        put(self.root/"plan.json",self.plan)

    def event(self,j,m,change=None):
        name=j["document"]
        ids=self.parent.anchors[name]["ids"].copy()
        if change=="digit":
            ids[-2]=15 if ids[-2]!=15 else 16
        if change=="cap":
            ids=ids[:-1]+[220]*(65-len(ids))
        count=len(ids)
        events=[[v,1000+i,NS+100*i,None if v in W["STOPS"] else NS+100*i+1]
                for i,v in enumerate(ids)]
        r=dict(K["contract"](j,"natural"),status="ok",elapsed_ns=2*NS,returncode=0,ready_ns=2000,
            go_ns=3000,events=events,visible_ns=events[0][3],engine_drain_ns=2000,
            host_drain_ns=NS+9000,cache_rows=32704+count-1,
            tokens_sha256=K["c"]["stamp"](ids),answer_sha256=W["seal_text"](self.parent.tok.decode(ids)))
        cols=[100,4,2,2,90,20,2,1,1,31]
        monitor=dict(idle=[70,70,0],starts=[750_000_000,1_505_000_000],
                     samples=[[t,*cols] for t in (755_000_000,1_510_000_000)],miss=None,
                     fault=None,post="ok",wall_ns=2*NS,reaped=True,exit_seen_ns=2*NS)
        prefix=self.prefix[name].copy()
        final=[digest(enc([name,i])) for i in range(240)]
        if change=="prompt":
            prefix[170]="a"*64
        if change=="state":
            final[239]="b"*64
        a=dict(schema=1,proof=route(j,count,prefix,final),count=count,
               tokens_sha256=r["tokens_sha256"],allocated_bytes=33792*48640,
               first_ns=events[0][1],last_ns=events[-1][1],
               setup_ns=500,ready_ns=1500,turn_ns=2900,drained_ns=1800,
               returned_ns=2000,audit_start_ns=2100,audit_end_ns=NS+50)
        memory=dict(footprint=3*GIB,resident=2*GIB)
        e=dict(ticket=m,clock=r,monitor=monitor,state=a,memory=memory,stdout_sha256=digest(enc(memory)),
               peak_rss=3*GIB,before_ns=50,collect_ns=2*NS+100,after_ns=70,failure=None)
        if change=="swap":
            monitor["post"]="swap"
        if change=="over":
            e["peak_rss"]=12*GIB
        restamp(e,j)
        return e

    def write(self,n,change=None,rc=0):
        prior=self.pin
        for i,j in enumerate(self.plan["jobs"][:n]):
            m=marker(self.pin,prior,i)
            e=self.event(j,m,change if i==n-1 else None)
            put(self.root/f"{i:02}.started",m)
            put(self.root/f"{i:02}.json",dict(marker=m,event=e))
            if i==n-1 and rc is None:
                break
            outer(self.root,self.pin,i,rc if i==n-1 else 0)
            prior=digest((self.root/f"{i:02}.outer").read_bytes())
        return review(self.root,self.pin,self.parent)[2]

    def test_all_orders_and_honest_costs(self):
        r=self.write(16)
        self.assertTrue(r["complete"])
        self.assertEqual((r["correct_stops"],r["matched_ids"],r["matched_state_pairs"]),(12,644,8))
        self.assertEqual((r["strict_unique"],r["covered_questions"]),(3,4))
        self.assertEqual([p["first"] for p in r["pairs"][:4]],
                         list(reversed([p["first"] for p in r["pairs"][4:]])))
        self.assertEqual(len({x["active_sha256"] for x in r["rows"]}),4)
        for row in r["rows"]:
            self.assertEqual(row["active_rows"],32703+K["COUNTS"][row["document"]])
            self.assertEqual(row["launch_to_stop_ns"]-row["prepared_to_stop_ns"],3000)
            self.assertEqual(row["prepared_to_exit_seen_ns"],2*NS-3000)
            self.assertGreater(row["answer_to_wire_drain_ns"],0)
            self.assertLess(row["engine_stop_ns"],row["engine_drained_ns"])
            self.assertLess(row["engine_drained_ns"],row["engine_return_ns"])
            if row["document"]=="archive_logbook":
                self.assertEqual(row["correct_positions"],7)
                self.assertFalse(row["fields"]["Elm"])
                self.assertIsNone(row["prepared_to_credited_stop_ns"])
        for g in r["groups"].values():
            self.assertEqual((g["correct_stops"],g["observed"]["wrong_stop"]),(6,2))
            self.assertEqual(g["observed_process_ns"],16*NS)
        out=self.root.parent/"sealed"
        self.assertEqual(K["seal"](self.root,self.pin,self.parent,out),r)
        with patch.dict(K["replay"].__globals__,history=lambda *_:self.parent):
            self.assertEqual(K["replay"](out,self.pin,r["evidence"],None),r)
            with self.assertRaises(ValueError):
                K["replay"](out,self.pin,"b"*64,None)

    def test_source_and_pins(self):
        self.assertEqual(digest(S["MAIN"].read_bytes()),K["TEMPLATE"])
        self.assertEqual(digest((HERE/"stage.py").read_bytes()),K["STAGER"])
        if SOURCE:
            files,stage=S["generate"](SOURCE)
            self.assertEqual(digest(stage),K["STAGE"])
            base=K["parse"]((SOURCE/"stage.json").read_bytes())
            self.assertEqual({k for k,b in files.items() if digest(b)!=base["output"][k]},set(S["PATCHES"]))
            self.assertFalse(any(k.startswith("Sources/") for k in S["PATCHES"]))
            source=files[S["CMD"]]
            self.assertIn(b"fixed: false",source)
            self.assertLess(source.index(b"wire.close()"),source.index(b"fastK32.receipt"))
            swift=files[S["KIT"]+"Oscilla.swift"]
            self.assertLess(swift.index(b"clock?(token)"),swift.index(b"token == 151645"))
            self.assertEqual(K["parse"](stage)["model"],self.parent.plan["inputs"])
        for key in ("stage","build_inputs","binary"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                v=self.parent.plan[key] if key!="stage" else S["BASE"]
                registration(dict(self.build,**{key:v}),self.parent)

    def test_wire_and_receipt_rejections(self):
        j=self.plan["jobs"][1]
        m=marker(self.pin,"a"*64,1)
        check=K["validate"]
        reader=K["Renderer"](self.parent)
        template=self.event(j,m)
        for mutation in ("visible","callback","replay","poststop","cursor","prefix","wrong_route",
                         "arm","bytes","hash","planes","native","audit","monitor","extra"):
            e=copy.deepcopy(template)
            a=e["state"]
            r=e["clock"]
            p=a["proof"]
            if mutation=="visible": r["visible_ns"]+=1
            if mutation=="callback": r["events"][1][1]=500
            if mutation=="replay": r["archive"]="9"*64
            if mutation=="poststop": r["events"].append([20,1099,NS+8000,NS+8001])
            if mutation=="cursor": r["cache_rows"]+=1
            if mutation=="prefix": p["prompt_sha256"]="b"*64
            if mutation=="wrong_route": p["fused"]-=1
            if mutation=="arm": p["arm"]="reference"
            if mutation=="bytes": p["active_kv"]["final"]["active_bytes"]+=1
            if mutation=="hash": p["active_kv"]["prompt_after"]["sha256"]="c"*64
            if mutation=="planes": p["active_kv"]["final"]["planes"].reverse()
            if mutation=="native": a["drained_ns"]=a["last_ns"]-1
            if mutation=="audit": a["audit_start_ns"]-=200
            if mutation=="monitor": e["monitor"]["samples"][1][0]=1
            if mutation=="extra": p["text"]="unregistered field"
            restamp(e,j)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                check(e,j,m,reader)

    def test_no_credit_after_failure(self):
        for n,why,issue in [(1,"digit","different_predictions"),(1,"cap","stop_drift"),
                            (1,"swap","guard_swap"),(1,"over","peak_rss"),(1,"prompt","timed_prompt_state"),
                            (2,"state","paired_active_state"),(9,"state","paired_active_state")]:
            with self.subTest(why=why):
                self.root=self.root.parent/f"{n}-{why}"
                self.root.mkdir()
                put(self.root/"plan.json",self.plan)
                doc=self.write(n,why)
                self.assertIn(issue,doc["failure"]["issues"])
                self.assertFalse(doc["rows"][n-1]["credited"])
                self.assertFalse(doc["complete"])
                self.assertEqual(sum(g["deferred"] for g in doc["groups"].values()),16-n)
                self.assertTrue(all(g["complete_totals_ns"]["elapsed_ns"] is None
                                    for g in doc["groups"].values()))
                put(self.root/f"{n:02}.started",{})
                with self.assertRaises(ValueError):
                    review(self.root,self.pin,self.parent)

    def test_incomplete_or_unconfirmed(self):
        self.write(1)
        with self.assertRaises(ValueError):
            K["seal"](self.root,self.pin,self.parent,self.root.parent/"bad")
        prior=digest((self.root/"00.outer").read_bytes())
        put(self.root/"01.started",marker(self.pin,prior,1))
        doc=review(self.root,self.pin,self.parent)[2]
        self.assertIn("missing_receipt",doc["failure"]["issues"])
        self.assertEqual(doc,K["seal"](self.root,self.pin,self.parent,self.root.parent/"partial"))
        with self.assertRaises(ValueError):
            review(self.root,"4"*64,self.parent)

    def test_wrapper_failure(self):
        r=self.write(2,rc=2)
        self.assertIn("outer_failed",r["failure"]["issues"])
        self.assertFalse(r["pairs"][0]["verified"])
        self.assertIsNone(r["pairs"][0]["native_minus_reference_ns"]["launch_to_credited_stop_ns"])

    def test_in_memory_wire_and_frame_digest(self):
        j=self.plan["jobs"][0]
        m=marker(self.pin,self.pin,0)
        e=self.event(j,m)
        r=e["clock"]
        raw=frame(j,r)
        a,b=raw.split(b"\n",1)
        fragments=iter([a+b"\n",b,b""])
        wire=type("Wire",(),dict(settimeout=lambda *_:None,close=lambda *_:None,sendall=lambda *_:None,
                                   recv=lambda *_:next(fragments)))()
        proc=type("Done",(),dict(returncode=0,poll=lambda _:0,wait=lambda _:0))()
        fake=type("Time",(),dict(monotonic_ns=staticmethod(iter(range(100000,2000000,10000)).__next__)))
        observer=K["bind"](K["observe"],time=fake)
        decoder=K["Renderer"](self.parent)
        report=observer(proc,wire,0,j,"natural",decoder)
        self.assertEqual(report["status"],"ok")
        self.assertEqual(K["clock"](report,j,decoder,digest(raw))["outcome"],"correct_stop")
        with self.assertRaises(ValueError):
            K["clock"](report,j,decoder,"4"*64)

    def test_receiver_without_process_or_socket(self):
        j=self.plan["jobs"][1]
        e=self.event(j,{})
        wire=frame(j,e["clock"])
        hello,rest=wire.split(b"\n",1)
        class Channel:
            done=False
            parts=iter((hello+b"\n",rest[:77],rest[77:],b""))
            def recv(self,_):
                b=next(self.parts)
                if not b:
                    self.done=True
                return b
            def settimeout(self,_): pass
            def sendall(self,v): self.sent=v
            def close(self): pass
            def fileno(self): return 7
        socket=Channel()
        def spawn(cmd,**kw):
            self.assertEqual(kw["pass_fds"],(7,))
            self.assertEqual(kw["env"]["OS_BACKEND_CLOCKS"],"natural")
            kw["stdout"].write(enc(e["memory"]))
            kw["stderr"].write(S["PROBE"]+enc(e["state"]))
            return SimpleNamespace(returncode=None,pid=123)
        def reap(pid,_):
            return (pid,0,SimpleNamespace(ru_maxrss=GIB)) if socket.done else (0,0,None)
        obs=C["O"]["collect"]
        fake=K["bind"](obs,socket=SimpleNamespace(socketpair=lambda *_:(socket,socket),AF_UNIX=0,SOCK_STREAM=0))
        fake.__kwdefaults__=dict(obs.__kwdefaults__,sampler=lambda *_:None)
        with patch.dict(C["O"],collect=fake),patch.object(C["subprocess"],"Popen",spawn), \
             patch.object(C["os"],"wait4",reap),patch.object(C["os"],"killpg",side_effect=AssertionError):
            result,rss=K["capture"]([],{},j,{},K["Renderer"](self.parent),0,[],threading.Event(),self.root)
        self.assertEqual((result["clock"]["status"],socket.sent,rss),("ok",b"G",GIB))
        self.assertEqual(result["wire_sha256"],digest(wire))
        K["attach"](self.root,result,j)
        self.assertEqual(result["state"],e["state"])

    def test_guarded_launcher_and_spent_slot_simulation(self):
        # Everything that normally opens a model or an OS resource is replaced
        # by a local test double, including the parent inventory and clocks.
        folder=self.root/".build"/"scratch"
        folder.mkdir(mode=0o700,parents=True)
        put(folder/"plan.json",self.plan)
        args=SimpleNamespace(folder=folder,pin=self.pin,index=0,slot=self.root)
        p=copy.copy(self.parent)
        p.inputs={"agent_a":b"[]\n"}
        called=[]
        def capture(cmd,env,j,m,decoder,base,idle,cancel,tmp):
            called.append("mock")
            self.assertEqual(env["OS_FAST_K32"],"reference")
            self.assertEqual(env["OS_K32_COMPLETION"],"1")
            self.assertEqual(cmd[2].read_bytes(),b"[]\n")
            self.assertEqual(cmd[-1],"--stop-at-eos")
            e=self.event(j,m)
            (tmp/"stderr").write_bytes(S["PROBE"]+enc(e["state"]))
            (tmp/"stdout").write_bytes(enc(e["memory"]))
            return {k:e[k] for k in ("ticket","wire_sha256","clock","monitor")},2*GIB
        natural=K["N"]["launch"]
        times=iter([5,10,2*NS+100,2*NS+120])
        n=K["bind"](natural,monotonic_ns=lambda:next(times),signal=SimpleNamespace(
            signal=lambda *_:None,SIGINT=0,SIGTERM=1,SIGHUP=2),O=dict(K["N"]["O"],health=lambda _:"ok"),
            A=dict(K["A"],guard=lambda *_:None,before_launch=lambda *_:dict(cpu_idle_pct=[80,90],gpu_busy_pct=0)))
        env=dict(OS_CORE_QUEUE="1",OS_LOCAL_M5_QUEUE="1",OS_REQUIRE_POWER="1",OSCILLA_MODEL_DIR=str(self.root))
        original=digest
        def mocked_hash(data):
            return self.plan["jobs"][0]["prompt"] if data==b"[]\n" else original(data)
        with patch.dict(os.environ,env),patch.dict(K["launch"].__globals__,
            inventory=lambda *_:self.build,capture=capture,digest=mocked_hash,
            verify_host=lambda *_:self.root/"mock",N=dict(K["N"],launch=n),
            lib=dict(K["lib"],valid_ids=lambda *_:True),
            T=dict(K["T"],guarded=lambda *_:0)),redirect_stdout(io.StringIO()):
            self.assertEqual(K["launch"](args,p),0)
            outer(folder,self.pin,0,0)
            self.assertEqual(review(folder,self.pin,p)[2]["verified"],1)
            with self.assertRaises(ValueError):
                K["launch"](args,p)
        self.assertEqual(called,["mock"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path)
    args=p.parse_args()
    SOURCE=args.source
    unittest.main(argv=["test_study"])
