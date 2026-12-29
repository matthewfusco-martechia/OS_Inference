"""Portable physical-free fixtures. Even the frame observer uses a fake child and socket."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import runpy
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
N=runpy.run_path(str(HERE/"study.py"))
T,C,S=N["T"],N["C"],N["S"]
F=T["load"](HERE.parent/"ProjectTimedState/test_state.py","f7c07452fafc1d138ecd32107bc61da5b70a9ed6f462f5bc12ad7dda91c51aba")
enc,digest,put,review,validate,outer,marker=(N[k] for k in ("enc","digest","put","review","validate","outer","marker"))
BUILD=dict(schema=1,stage=S["STAGE_PIN"],sources=S["SOURCE_PIN"],inputs=S["A"]["INPUTS"],
           binaries={"ref":"d"*64,"m5extended":"e"*64,"m5attnl":"f"*64})
ROOT=None
G=1<<30
NS=10**9


def decode(ids):
    return S["T"]["L"]["numeric_text"](ids,True)


def frame(j,r):
    wire=f'R {j["arm"]} natural {j["n"]} {j["prompt"]}\n'
    for i,(token,t,_,_) in enumerate(r["events"]):
        wire+=f'I {i} {token} {t}\n'
    return (wire+f'D {len(r["events"])} {r["engine_drain_ns"]} {r["cache_rows"]}\n').encode()


def stamp(e,j):
    a=e["state"]
    tag=(" ".join(j["marker"])+"\n").encode() if j["marker"] else b""
    raw=tag+N["SIG"]+enc(a)
    e.update(side_order=sorted(a),stderr_sha256=digest(raw))
    return raw


def event(j,mark):
    ids=C["natural"](T["ENTRIES"][j["archive"]]["row"]["token_ids"])
    n,count=j["n"],len(ids)
    rows=[[t,100+i,NS+20*i,NS+20*i+1 if t not in C["STOPS"] else None] for i,t in enumerate(ids)]
    prefix=ids[:-1] if ids[-1] in C["STOPS"] else ids
    visible=next(r[3] for i,r in enumerate(rows) if decode(ids[:i+1]).strip())
    # Synthetic timeline. Timestamps have no relation to actual model speed.
    r=dict(C["contract"](j,"natural"),status="ok",elapsed_ns=2*NS,returncode=0,ready_ns=1000,go_ns=2000,
           events=rows,visible_ns=visible,engine_drain_ns=500,host_drain_ns=NS+9000,cache_rows=n+count-1,
           answer_sha256=C["W"]["seal_text"](decode(prefix)),tokens_sha256=T["long"]["compare"]["fingerprint"](ids))
    cols=[100,4,2,2,90,20,2,1,1,31]
    m=dict(idle=[65,66,14],starts=[750_000_000,1_505_000_000],
           samples=[[t,*cols] for t in (755_000_000,1_510_000_000)],miss=None,
           fault=None,post="ok",wall_ns=2*NS,reaped=True,exit_seen_ns=2*NS)
    active=j["active_anchor"] or digest(enc([j["prompt"],n+count-1]))
    state=dict(schema=1,n=n,route=j["route"],count=count,prompt_sha256=j["prompt"],
               tokens_sha256=r["tokens_sha256"],reused=0,key_group=64,value_group=64,pitch=j["pitch"],
               allocated_bytes=j["allocated"],prompt_bytes=n*46080,active_rows=n+count-1,
               active_bytes=(n+count-1)*46080,prompt_after_sha256=j["prefix_anchor"],active_sha256=active,
               setup_ns=10,ready_ns=20,turn_ns=2100,first_ns=100,last_ns=rows[-1][1],drained_ns=400,
               returned_ns=500,audit_start_ns=600,audit_end_ns=800)
    memory=dict(resident=G,footprint=2*G)
    e=dict(ticket=mark,monitor=m,clock=r,wire_sha256=digest(frame(j,r)),state=state,peak_rss=2*G,
           memory=memory,stdout_sha256=digest(enc(memory)),before_ns=50,collect_ns=2*NS+100,
           after_ns=60,failure=None)
    stamp(e,j)
    return e


class Cases(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temp.cleanup)
        self.base=Path(temp.name)
        self.parent=self.base/"parent"
        F["records"](self.parent)
        old=F["review"](self.parent,F["PIN"])[2]
        self.p=N["timed"](self.parent,F["PIN"],old["evidence"])
        self.plan=N["registration"](BUILD,self.p)
        self.pin=digest(enc(self.plan))
        self.jobs=self.plan["jobs"]
        self.root=self.base/"active"
        self.root.mkdir()
        put(self.root/"plan.json",self.plan)

    def doc(self):
        return review(self.root,self.pin,self.p,decode)[2]

    def write(self,count,*,change=None,last_code=0):
        prev=self.pin
        for i,j in enumerate(self.jobs[:count]):
            m=marker(self.pin,prev,i)
            e=event(j,m)
            if change and i==count-1:
                change(e)
                stamp(e,j)
            put(self.root/f"{i:02}.started",m)
            put(self.root/f"{i:02}.json",dict(marker=m,event=e))
            if last_code is not None or i!=count-1:
                outer(self.root,self.pin,i,last_code if i==count-1 else 0)
                prev=digest(enc(N["parse"]((self.root/f"{i:02}.outer").read_bytes())))
        return prev

    def test_parent_identity_or_partial(self):
        with self.assertRaises(ValueError):
            N["timed"](self.parent,F["PIN"],"1"*64)
        old=self.base/"partial"
        F["records"](old,7)
        with self.assertRaises(ValueError):
            N["timed"](old,F["PIN"],F["review"](old,F["PIN"],True)[2]["evidence"])
        b=deepcopy(BUILD)
        b["binaries"]["ref"]=self.p["build"]["binaries"]["ref"]
        with self.assertRaisesRegex(ValueError,"binary reuse"):
            N["registration"](b,self.p)

    def test_complete_order_and_all_answers(self):
        self.write(16)
        doc=N["seal"](self.root,self.pin,self.p,decode,self.base/"sealed")
        self.assertEqual(self.doc(),doc)
        self.assertTrue(doc["complete"])
        self.assertFalse(doc["ranking_eligible"] or doc["timing_eligible"])
        for b in (0,8):
            self.assertEqual([r["arm"] for r in doc["rows"][b:b+8]],
                             ["original","current","current","original","current","original","original","current"])
        for arm in ("original","current"):
            short=doc["groups"]["8192/"+arm]
            long=doc["groups"]["32704/"+arm]
            self.assertEqual((short["correct_stopped"],short["outcomes"]["wrong_stop"]),(2,2))
            self.assertEqual((long["correct_stopped"],long["outcomes"]["wrong_stop"],long["outcomes"]["capped_wrong"]),(0,2,2))
            self.assertEqual(long["correct_launch_ns"],[])
            self.assertEqual(long["all_four_process_ns"],8*NS)
        self.assertEqual(sum(r["received"] for r in doc["rows"]),4*(56+56+57+64))
        for r in doc["rows"]:
            self.assertEqual(r["active_rows"],r["n"]+r["received"]-1)
            self.assertEqual(r["audit_ns"],200)
            self.assertEqual(r["supervision_ns"],2*NS+210)
            self.assertEqual(r["prepared_to_id_ns"],r["launch_to_id_ns"]-2000)
            if r["document"]=="logbook" and r["n"]==32704:
                self.assertIsNone(r["engine_stop_ns"])
                self.assertIsNone(r["launch_to_correct_ns"])
                self.assertEqual(r["launch_to_answer_ns"],NS+20*63+1)
        with self.assertRaises((OSError,ValueError)):
            outer(self.root,self.pin,0,0)

    def test_outer_failure_stays_charged(self):
        self.write(2,last_code=4)
        doc=self.doc()
        self.assertFalse(doc["complete"])
        self.assertEqual(doc["verified"],1)
        self.assertEqual(doc["failure"]["issues"],["outer_failed"])
        self.assertEqual(doc["rows"][1]["outcome"],"correct_stop")
        self.assertEqual(doc["groups"]["8192/current"]["observed_process_ns"],2*NS)
        self.assertEqual(doc["groups"]["8192/current"]["correct_stopped"],0)
        self.assertEqual(sum(r["status"]=="deferred" for r in doc["rows"]),14)
        put(self.root/"02.started",{})
        with self.assertRaises(ValueError):
            self.doc()

    def test_missing_exit_and_interruption(self):
        self.write(1,last_code=None)
        self.assertEqual(self.doc()["failure"]["issues"],["missing_outer"])
        outer(self.root,self.pin,0,0)
        prev=digest((self.root/"00.outer").read_bytes())
        put(self.root/"01.started",marker(self.pin,prev,1))
        outer(self.root,self.pin,1,130)
        row=self.doc()["rows"][1]
        self.assertEqual((row["status"],row["outer_returncode"]),("interrupted",130))
        self.assertNotIn("elapsed_ns",row)

    def test_before_start_failure_and_burn(self):
        with self.assertRaises(ValueError):
            outer(self.root,self.pin,0,0)
        outer(self.root,self.pin,0,17)
        self.assertEqual(self.doc()["rows"][0]["status"],"outer_before_start")
        self.assertEqual(self.doc()["verified"],0)

    def test_active_suffix_across_orders(self):
        self.write(5,change=lambda e:e["state"].update(active_sha256="1"*64))
        self.assertIn("paired_active_state",self.doc()["failure"]["issues"])

    def test_state_and_process_guards(self):
        j=next(j for j in self.jobs if j["active_anchor"])
        raw=event(j,{})
        for field in ("prompt_after_sha256","active_sha256"):
            e=deepcopy(raw)
            e["state"][field]="1"*64
            stamp(e,j)
            self.assertTrue(validate(e,j,{},decode)["issues"])
        for change in (lambda e:e["monitor"].update(post="power"),
                       lambda e:e.update(peak_rss=12<<30),
                       lambda e:e["monitor"].update(fault="swap"),
                       lambda e:e["monitor"].update(wall_ns=9*NS)):
            e=deepcopy(raw)
            change(e)
            self.assertTrue(validate(e,j,{},decode)["issues"])
        for k,v in (("active_rows",32704+64),("active_bytes",1),("allocated_bytes",0),("first_ns",101),
                    ("key_group",32),("reused",True),("route","ref" if j["route"]!="ref" else "m5attnl"),
                    ("pitch",32768),("audit_end_ns",2*NS)):
            e=deepcopy(raw)
            e["state"][k]=v
            stamp(e,j)
            with self.assertRaises(ValueError,msg=k):
                validate(e,j,{},decode)
        with self.assertRaises(ValueError):
            N["side"](b"extra\n"+stamp(raw,j),j)

    def test_timeout_and_failed_audit_costs(self):
        j=self.jobs[1]
        e=event(j,{})
        e={k:v for k,v in e.items() if k not in ("memory","stdout_sha256","state","stderr_sha256","side_order")}
        with self.assertRaisesRegex(ValueError,"missing active audit"):
            validate(e,j,{},decode)
        e["failure"]="report"
        row=validate(e,j,{},decode)
        self.assertEqual((row["issues"],row["elapsed_ns"]),(["report"],2*NS))
        e.update(failure=None,collect_ns=C["TTL"]+30,clock=C["failed"](j,"natural","timeout",C["TTL"],-9,19))
        e["monitor"].update(wall_ns=C["TTL"],exit_seen_ns=C["TTL"])
        row=validate(e,j,{},decode)
        self.assertEqual((row["issues"],row["elapsed_ns"],row["received"]),(["timeout"],360*NS,19))
        self.assertEqual(row["outcome"],"unknown")
        e["collect_ns"]=2*NS
        with self.assertRaises(ValueError):
            validate(e,j,{},decode)

    def test_bad_frames_and_rebound_input(self):
        j=self.jobs[0]
        for change in (lambda r:r.update(go_ns=NS),
                       lambda r:r.update(engine_drain_ns=1),
                       lambda r:r.update(cache_rows=j["n"]+63),
                       lambda r:r.update(visible_ns=NS+7),
                       lambda r:r["events"].append([1,1,1,None]),
                       lambda r:r["events"][1].__setitem__(0,24),
                       lambda r:r["events"][0].__setitem__(2,1)):
            e=event(j,{})
            change(e["clock"])
            with self.assertRaises(ValueError):
                validate(e,j,{},decode)
        b=deepcopy(j)
        b["prompt_sha256"]="a"*64
        with self.assertRaises(ValueError):
            C["contract"](b,"natural")
        with self.assertRaises(ValueError):
            C["contract"](j,"forced")

    def test_prediction_drift_is_adverse_even_with_updated_hash(self):
        j=self.jobs[0]
        e=event(j,{})
        r=e["clock"]
        r["events"][0][0]=15+(r["events"][0][0]-14)%10
        ids=[x[0] for x in r["events"]]
        r["answer_sha256"]=C["W"]["seal_text"](decode(ids[:-1]))
        r["tokens_sha256"]=e["state"]["tokens_sha256"]=T["long"]["compare"]["fingerprint"](ids)
        e["wire_sha256"]=digest(frame(j,r))
        stamp(e,j)
        self.assertIn("different_predictions",validate(e,j,{},decode)["issues"])

    def test_in_memory_observer_and_stop(self):
        j=self.jobs[0]
        expected=event(j,{})["clock"]
        raw=frame(j,expected)
        hello,body=raw.split(b"\n",1)
        class Fake:
            returncode=None
            sent=None
            def __init__(self):
                self.pieces=iter((hello+b"\n",body[:137],body[137:],b""))
            def settimeout(self,t): pass
            def recv(self,n):
                x=next(self.pieces)
                if not x: self.returncode=0
                return x
            def sendall(self,v): self.sent=v
            def poll(self): return self.returncode
            def wait(self): return self.returncode
            def close(self): pass
            def kill(self): raise AssertionError()
        f=Fake()
        r=C["observe"](f,f,C["monotonic_ns"](),j,"natural",decode)
        self.assertEqual((f.sent,r["status"]),(b"G","ok"))
        self.assertEqual(C["replay"](r,j,decode,digest(raw))["outcome"],"correct_stop")

    def test_collector_routing_without_process_or_socket(self):
        j=self.jobs[1]
        e=event(j,{})
        raw=frame(j,e["clock"])
        hello,body=raw.split(b"\n",1)
        class Fake:
            exited=False
            pieces=iter((hello+b"\n",body[:80],body[80:],b""))
            def recv(self,n):
                b=next(self.pieces)
                if not b: self.exited=True
                return b
            def sendall(self,b): self.sent=b
            def settimeout(self,t): pass
            def fileno(self): return 7
            def close(self): pass
        f=Fake()
        def spawn(cmd,**args):
            self.assertEqual(args["pass_fds"],(7,))
            self.assertEqual(args["env"]["OS_BACKEND_CLOCKS"],"natural")
            args["stdout"].write(enc(e["memory"]))
            args["stderr"].write(stamp(e,j))
            return SimpleNamespace(pid=42,returncode=None)
        def wait4(pid,options):
            self.assertEqual(pid,42)
            return (pid,0,SimpleNamespace(ru_maxrss=2*G)) if f.exited else (0,0,None)
        def no_kill(*a): raise AssertionError("no signals")
        def no_sampler(*a): pass
        # Local function globals only. Disable sampler and replace spawn, signal, wait and socket.
        obs=C["O"]["collect"]
        fake=C["bind"](obs,socket=SimpleNamespace(socketpair=lambda *a:(f,f),AF_UNIX=0,SOCK_STREAM=0))
        fake.__kwdefaults__=dict(obs.__kwdefaults__,sampler=no_sampler)
        with patch.dict(C["O"],collect=fake),patch.object(C["subprocess"],"Popen",spawn), \
             patch.object(C["os"],"wait4",wait4),patch.object(C["os"],"killpg",no_kill):
            item,rss=C["collect"]([],{},j,{},decode,0,[],threading.Event(),self.base)
        self.assertEqual((item["clock"]["status"],rss),("ok",2*G))
        self.assertEqual(item["wire_sha256"],digest(raw))
        N["attach"](self.base,item,j)
        self.assertEqual(item["state"],e["state"])

    @unittest.skipUnless(False,"supply --sources for source-only staging")
    def test_sources(self):
        pass


def sources(self):
    old=S["T"]["sources"](ROOT)[0]
    new=S["generate"](old)
    self.assertEqual(digest(enc(S["hashes"](new))),S["SOURCE_PIN"])
    for route,key in S["NAMES"].items():
        prefix="source"+key+"/"
        first="source"+S["T"]["NAMES"][route]+"/"
        for path,raw in new.items():
            if path.startswith(prefix) and not path.endswith(("Oscilla.swift","PromptReader.swift","TimedState.swift")):
                self.assertEqual(raw,old[first+path[len(prefix):]])
        session=new[prefix+"Oscilla.swift"]
        self.assertLess(session.index(b"clock?(token)"),session.index(b"if !fixed"))
        self.assertIn(b"if clock != nil { return true }",session)
        reader=new[prefix+"PromptReader.swift"]
        self.assertIn(b"osc_reusable(handle.value, sequence, sequence.count) == sequence.count - 1",reader)
        observer=new[prefix+"TimedState.swift"]
        self.assertIn(b"fixed: false",observer)
        self.assertIn(b"activeRows * row",observer)
        self.assertNotIn(b"n + 63) * row",observer)


if __name__=="__main__":
    p=ArgumentParser(add_help=False)
    p.add_argument("--sources",type=Path)
    a,rest=p.parse_known_args()
    if a.sources:
        ROOT=a.sources.resolve(strict=True)
        Cases.test_sources=sources
    unittest.main(argv=["test_natural.py",*rest])
