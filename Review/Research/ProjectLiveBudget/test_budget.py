"""Model-free. Synthetic parents and clocks. Substitute children and OS probes in memory."""
from copy import deepcopy
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import os
from pathlib import Path
import runpy
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
L=runpy.run_path(str(HERE/"study.py"))
N,B,G,C,T,enc,digest,check,put=(L[k] for k in ("N","B","G","C","T","enc","digest","check","put"))
F=T["load"](HERE.parent/"ProjectLaunchFootprint/test_footprint.py",
            "340c52069fab2252ef5f5e080bfcc3203b9bfe9d932ea4b27a52f68d2454f216")
M=T["load"](HERE.parent/"ProjectNaturalState/test_natural.py",
            "3176599cbe831c54263f0c1a65b41551ff8789df0999134e819536d7d3613b41")
decode=M["decode"]
U=1<<30
BASE=25


def parents(tmp):
    p=M["Cases"]()
    p.base=tmp
    p.parent=tmp/"timed"
    F["fixture"]["records"](p.parent)
    fp=tmp/"footprint"
    fplan=F["F"]["registration"](dict(F["BUILD"],shard_bytes=G["SHARDS"]))
    fpin=digest(enc(fplan))
    # Use synthetic residency counters inside the actual observed geometry.
    def resize(i,e):
        for _,_,_,vals in e["memory"][-1]:
            if vals[12]>0:
                vals[12]=U
    changes=dict(PLAN=fplan,JOBS=fplan["jobs"],PIN=fpin)
    with patch.dict(F["records"].__globals__,changes):
        F["records"](fp,change=resize)
    prior=F["fixture"]["PIN"]
    prior_stamp=F["T"]["review"](p.parent,prior)[2]["evidence"]
    fp_stamp=F["F"]["review"](fp,fpin)[2]["evidence"]
    p.p=N["timed"](p.parent,prior,prior_stamp)
    p.plan=N["registration"](M["BUILD"],p.p)
    p.jobs=p.plan["jobs"]
    p.pin=digest(enc(p.plan))
    p.root=tmp/"natural"
    p.root.mkdir()
    put(p.root/"plan.json",p.plan)
    p.write(16)
    return ((p.parent,prior,prior_stamp),(fp,fpin,fp_stamp),(p.root,p.pin,p.doc()["evidence"]))


def sample(ready,process=8*U):
    return dict(pages_free=140000,pressure_pct=32,power_ac=True,swapouts=BASE,
                columns=[process,0,0,0,0]+[0]*5 if ready else None)


def proof(j,mark):
    p=G["Gate"](j,BASE,mark,None).proof
    for site,begin in (("pre",1),("ready",2010)):
        raw=sample(site=="ready")
        p[site]=dict(begin_ns=begin,end_ns=begin+50,raw=raw,live=True,
                     report=G["evaluate"](j,raw,BASE,50,site=="ready"))
    return dict(p,send_ns=2070,sent_ns=2080)


class Socket:
    """A synthetic socket and process, never a real child."""
    def __init__(self,j,uncertain=False):
        head,body=M["frame"](j,M["event"](j,{})["clock"]).split(b"\n",1)
        self.pieces=iter([head[:5],head[5:]+b"\n",body,b""])
        self.uncertain=uncertain
        self.writes=[]
        self.returncode=None
        self.pid=12
    def recv(self,n):
        value=next(self.pieces)
        if not value: self.returncode=0
        return value
    def sendall(self,v):
        self.writes.append(v)
        if self.uncertain: raise OSError("unknown send")
    def poll(self): return self.returncode
    def kill(self): self.returncode=-9
    def wait(self): return self.returncode
    def settimeout(self,t): pass
    def close(self): pass
    def fileno(self): return 7


class Cases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(dir=HERE)
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root=Path(cls.tmp.name)
        cls.panels=parents(cls.root)
        cls.p=L["linked"](*cls.panels,decode)
        cls.pin=digest(enc(cls.p))
        cls.j=cls.p["jobs"][0]

    def test_linked_geometry(self):
        self.assertEqual([j["index"] for j in self.p["jobs"]],[0,1,8,9])
        for i in range(3):
            for k in (1,2):
                pins=[list(x) for x in self.panels]
                pins[i][k]="a"*64
                with self.assertRaises(ValueError):
                    L["linked"](*pins,decode)
        wrong=deepcopy(self.p["build"])
        wrong["binaries"]["ref"]="2"*64
        with self.assertRaises(ValueError):
            L["registration"](wrong,self.p)

    def test_exact_limits(self):
        for j in self.p["jobs"]:
            n,kv=j["n"],j["allocated"]
            g=G["evaluate"]
            charge=G["LIMIT"]-G["CHAT"]-kv
            p=g(j,sample(True,charge),BASE,500000000,True)
            self.assertEqual(p["host_margin_bytes"],0)
            self.assertEqual(p["issues"],[])
            self.assertEqual(p["kv_with_chat_bytes"],566231040 if n==8192 else 1675100160)
            pages=(kv+G["CHAT"])//G["PAGE"]
            self.assertEqual(g(j,dict(sample(False),pages_free=pages),BASE,1,False)["issues"],[])
            self.assertEqual(g(j,dict(sample(True),pages_free=pages-1),BASE,1,True)["issues"],["free_kv"])
            self.assertFalse(p["dispatch_allowed"])
            self.assertIsNone(p["host_bound_bytes"])
            self.assertEqual(g(j,sample(True,charge+1),BASE,0,True)["issues"],["protected_host"])
            self.assertEqual(g(j,sample(True,charge+G["CHAT"]),BASE,0,True)["issues"],
                             ["process","protected_host"])
            self.assertEqual(g(dict(j,observed_veto=11*U),sample(False),BASE,0,False)["process_floor_bytes"],11*U)
            self.assertIn("stale",g(j,sample(True),BASE,500000001,True)["issues"])
            with self.assertRaises(ValueError):
                g(dict(j,allocated=kv-1024*46080),sample(True),BASE,0,True)
            with self.assertRaises(ValueError):
                g(dict(j,observed_veto=False),sample(True),BASE,0,True)
            with self.assertRaises(ValueError):
                g(j,sample(False),BASE,0,True)

    def test_host_parser(self):
        vm="Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 140000.\nSwapouts: 25.\n"
        pressure="System-wide memory free percentage: 32%\n"
        parse=G["parse_host"]
        self.assertEqual(parse(vm,pressure,"AC Power",None),sample(False))
        for a,b in ((vm*2,pressure),(vm,pressure*2),(vm,pressure[:-2]),(vm.replace("16384","4096"),pressure)):
            with self.assertRaises(ValueError): parse(a,b,"AC Power",None)
        for field,x in (("power_ac",1),("pressure_pct",True),("pressure_pct",101),("pages_free",2**64)):
            with self.assertRaises(ValueError):
                G["evaluate"](self.j,dict(sample(False),**{field:x}),BASE,10,False)

    def test_same_registration_and_launch_glue(self):
        # Exercise the real parent registration, durable marker, wrapped failure,
        # negative return, outer acknowledgement and burn without any OS probes.
        with tempfile.TemporaryDirectory(dir=self.root) as name,ExitStack() as life:
            stage=Path(name)/".build"
            stage.mkdir()
            folder=stage/"capture"
            args=SimpleNamespace(pbench=stage,slot=stage,folder=folder,index=0,pin=self.pin)
            env={k:"1" for k in T["GUARD"]}
            env["OSCILLA_MODEL_DIR"]=str(stage)
            life.enter_context(patch.dict(os.environ,env))
            life.enter_context(patch.dict(N["S"],inventory=lambda *a:self.p["build"]))
            original=N["verify_host"]
            checks=[]
            def fake_host(*a):
                checks.append(a[-1]["binary"])
                return stage/"fake"
            def stimulus(tok,j): return [j["index"]]
            life.enter_context(patch.dict(N,decoder=lambda p:(None,decode),verify_host=fake_host))
            life.enter_context(patch.dict(T,guarded=lambda p:BASE,stimulus=stimulus))
            life.enter_context(patch.dict(N["A"],guard=lambda *a:None,
                                          before_launch=lambda *a:dict(cpu_idle_pct=[70,72],gpu_busy_pct=5)))
            self.assertEqual(L["init"](args,self.p),self.pin)
            self.assertEqual(checks,[self.j["binary"]])
            # Use the unmodified host function with fake, pathless model objects.
            class Lease:
                def __init__(self,reg,expected,stack):
                    self.held={k:[None,None,[0,0,n]] for k,n in zip(B["SHARDS"],G["SHARDS"])}
                    self.expected=expected
                def inspect(self,model,cli):
                    self.held["probe"]=[cli]
                    return self.expected
                def recheck(self): checks.append("retained")
            life.enter_context(patch.dict(B,_Lease=Lease))
            life.enter_context(patch.dict(N,verify_host=original))
            life.enter_context(patch.dict(N["launch"].__globals__,decoder=lambda p:(None,decode)))
            life.enter_context(patch.dict(T["driver"],platform=lambda:T["classic"]["HOST"]))
            life.enter_context(patch.dict(G["Gate"].inspect.__globals__,
                                          measure=lambda pid:dict(sample(False),pressure_pct=31)))
            life.enter_context(patch.object(C["subprocess"],"Popen",side_effect=AssertionError("spawn")))
            # Redirect only the in-memory test ID file binding at the collection hook.
            real_digest=L["digest"]
            def fingerprint(raw):
                if raw==b"[0]": return self.j["prompt_sha256"]
                return real_digest(raw)
            life.enter_context(patch.dict(L["launch"].__globals__,digest=fingerprint))
            life.enter_context(patch.object(N["signal"],"signal",return_value=None))
            with redirect_stdout(StringIO()):
                self.assertEqual(L["launch"](args,self.p),1)
            self.assertIn("retained",checks)
            L["outer"](folder,self.pin,0,1)
            r=L["review"](folder,self.pin,self.p,decode)[2]
            self.assertEqual(r["rows"][0]["action"],"spawn_veto")
            with self.assertRaises(ValueError): L["launch"](args,self.p)

    def test_socket_one_use(self):
        for scenario in ("ok","pressure","change","cancel","unknown","withdrawn","swap"):
            s=Socket(self.j,scenario=="unknown")
            cancel=threading.Event()
            count=[]
            def lease():
                count.append(1)
                if len(count)>1:
                    if scenario=="change": raise ValueError("replaced")
                    if scenario=="cancel": cancel.set()
            def measure(pid):
                raw=sample(pid is not None)
                if pid is not None:
                    if scenario=="pressure": raw["pressure_pct"]=31
                    if scenario=="swap": raw["swapouts"]+=1
                return raw
            gate=G["Gate"](self.j,BASE,{},lease)
            now=C["monotonic_ns"]
            with patch.dict(gate.inspect.__globals__,measure=measure):
                gate.inspect(now(),None,lambda:True)
                r=gate.observe(s,s,now(),self.j,"natural",decode,cancelled=cancel.is_set,
                               safe=lambda:scenario!="withdrawn" or len(count)<2)
                self.assertEqual(s.writes,[b"G"] if scenario in ("ok","unknown") else [])
                self.assertEqual(r["status"]=="ok",scenario=="ok")
                if scenario!="ok": self.assertEqual(r["received"],0)
                self.assertEqual(gate.proof["sent_ns"] is not None,scenario=="ok")
                with self.assertRaises(ValueError): gate.inspect(now(),None,lambda:True)
                with self.assertRaises(ValueError):
                    gate.observe(s,s,now(),self.j,"natural",decode,cancelled=cancel.is_set,safe=lambda:True)

    def test_collector_interposition(self):
        """Bind exactly the production collect / observe / proxy path without OS actions."""
        j=self.j
        def no_sampler(*args): pass
        for refuse in ("pre","ready",None):
            fake=Socket(j)
            spawned=[]
            cancel=threading.Event()
            def spawn(cmd,**kw):
                spawned.append(True)
                self.assertEqual(kw["pass_fds"],(7,))
                return fake
            def wait(pid,options):
                return (pid,0,SimpleNamespace(ru_maxrss=U)) if fake.returncode is not None else (0,0,None)
            def kill(pid,sig): fake.kill()
            def measure(pid):
                return dict(sample(pid is not None),pressure_pct=31 if refuse==("pre" if pid is None else "ready") else 50)
            gate=G["Gate"](j,BASE,{},lambda:None)
            collect=L["bind"](C["O"]["collect"],socket=SimpleNamespace(socketpair=lambda *a:(fake,fake),
                                                                AF_UNIX=0,SOCK_STREAM=0))
            with tempfile.TemporaryDirectory(dir=self.root) as d, \
                    patch.dict(C["O"],watch=no_sampler,collect=collect), \
                    patch.dict(gate.inspect.__globals__,measure=measure), \
                    patch.object(C["subprocess"],"Popen",spawn),patch.object(C["os"],"wait4",wait), \
                    patch.object(C["os"],"killpg",kill):
                def attempt():
                    fn=L["arm_capture"](j,gate,lambda:None,cancel,C["monotonic_ns"]())
                    return fn([],{},j,{},decode,BASE,[80,81,5],cancel,Path(d))[0]
                if refuse=="pre":
                    with self.assertRaises(ValueError): attempt()
                    self.assertFalse(spawned)
                else:
                    observed=attempt()
                    self.assertEqual(len(spawned),1)
                    self.assertEqual(fake.writes,[] if refuse else [b"G"])
                    self.assertEqual(observed["clock"]["status"],"wire" if refuse else "ok")

    def panel(self,directory,change=None,end=4,rc=0):
        root=directory/"capture"
        root.mkdir()
        put(root/"plan.json",self.p)
        prev=self.pin
        for i,j in enumerate(self.p["jobs"][:end]):
            mark=L["marker"](self.pin,prev,i)
            event=M["event"](j,mark)
            item=dict(marker=mark,event=dict(proof=proof(j,mark),observation=dict(marker=mark,event=event)))
            if change and i==end-1: change(item["event"])
            put(root/f"{i:02}.started",mark)
            put(root/f"{i:02}.json",item)
            L["outer"](root,self.pin,i,rc if i==end-1 else 0)
            prev=digest((root/f"{i:02}.outer").read_bytes())
        return root

    def test_replay(self):
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            base=Path(tmp)
            root=self.panel(base)
            doc=L["review"](root,self.pin,self.p,decode)[2]
            self.assertTrue(doc["complete"])
            self.assertEqual(doc["verified"],4)
            self.assertEqual(doc["rows"][0]["added_go_wait_ns"],70)
            self.assertEqual(doc["rows"][0]["prepared_to_id_ns"],10**9-2000)
            self.assertEqual(doc["groups"][0]["reference"],"verified_correct")
            self.assertEqual(doc["groups"][1]["candidate"],"verified_wrong")
            self.assertFalse(doc["groups"][1]["reference_correct_and_verified"])
            self.assertFalse(doc["fallback_authorized"] or doc["adaptive_authority"])
            out=base/"sealed"
            self.assertEqual(doc,L["bind"](N["seal"],review=L["review"])(root,self.pin,self.p,decode,out))
            args=[out,self.pin,doc["evidence"],*self.panels,None]
            with patch.dict(N,decoder=lambda _: (None,decode)):
                self.assertEqual(doc,L["replay"](*args))
                with self.assertRaises(ValueError): L["replay"](*args[:2],"9"*64,*args[3:])

    def test_rejection_and_no_retry(self):
        def refusal(wrapper):
            p,observation=wrapper["proof"],wrapper["observation"]
            p.update(ready=None,send_ns=None,sent_ns=None)
            pre=p["pre"]
            pre["raw"]["pressure_pct"]=0
            pre["report"]=G["evaluate"](self.p["jobs"][1],pre["raw"],BASE,50,False)
            observation.pop("event")
            observation.update(failure="observer",spent_ns=100)
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            root=self.panel(Path(tmp),refusal,end=2,rc=1)
            result=L["review"](root,self.pin,self.p,decode)[2]
            self.assertEqual(result["verified"],1)
            self.assertEqual(result["rows"][1]["action"],"spawn_veto")
            self.assertEqual(result["rows"][1]["budget_issues"],["pressure"])
            self.assertEqual(result["groups"][0]["reference"],"verified_correct")
            self.assertEqual(result["groups"][0]["candidate"],"rejected")
            self.assertEqual(result["rows"][2]["status"],"deferred")
            with self.assertRaises((ValueError,FileExistsError)): L["outer"](root,self.pin,1,0)
            put(root/"02.started",{})
            with self.assertRaises(ValueError): L["review"](root,self.pin,self.p,decode)

    def test_forged_proof(self):
        mark=L["marker"](self.pin,self.pin,0)
        e=M["event"](self.j,mark)
        w=dict(proof=proof(self.j,mark),observation=dict(marker=mark,event=e))
        for path,val in ((("binding",),"0"*64),(("ready","begin_ns"),1),
                         (("ready","raw","pressure_pct"),0),(("pre","report","dispatch_allowed"),True),
                         (("send_ns",),None),(("sent_ns",),10**9+1),(("ready","live"),False)):
            bad=deepcopy(w)
            obj=bad["proof"]
            for k in path[:-1]: obj=obj[k]
            obj[path[-1]]=val
            with self.assertRaises(ValueError,msg=str(path)):
                L["validate"](bad,self.j,mark,decode)
        old=e["state"]["active_sha256"]
        e["state"]["active_sha256"]="4"*64
        M["stamp"](e,self.j)
        self.assertIn("natural_drift",L["validate"](w,self.j,mark,decode)["issues"])
        e["state"]["active_sha256"]=old
        M["stamp"](e,self.j)
        e["peak_rss"]=G["LIMIT"]-1
        self.assertIn("host_after",L["validate"](w,self.j,mark,decode)["issues"])

    def test_withheld_go_has_no_delivery(self):
        mark=L["marker"](self.pin,self.pin,0)
        p=proof(self.j,mark)
        r=p["ready"]
        r["raw"]["columns"]=sample(True,12*U)["columns"]
        r["report"]=G["evaluate"](self.j,r["raw"],BASE,50,True)
        p.update(send_ns=None,sent_ns=None)
        e=M["event"](self.j,mark)
        hello=M["frame"](self.j,e["clock"]).split(b"\n",1)[0]+b"\n"
        e.update(wire_sha256=digest(hello),clock=C["failed"](self.j,"natural","wire",2*10**9,-9,0))
        for key in ("state","memory","stderr_sha256","stdout_sha256","side_order"): del e[key]
        w=dict(proof=p,observation=dict(marker=mark,event=e))
        row=L["validate"](w,self.j,mark,decode)
        self.assertEqual(row["action"],"go_withheld")
        self.assertIn("protected_host",row["budget_issues"])
        self.assertTrue(row["issues"])
        e["clock"]["received"]=1
        with self.assertRaises(ValueError): L["validate"](w,self.j,mark,decode)
        e["clock"]["received"]=0
        e["wire_sha256"]=digest(hello+b"I 0 42 103\n")
        with self.assertRaises(ValueError): L["validate"](w,self.j,mark,decode)


if __name__=="__main__":
    unittest.main()
