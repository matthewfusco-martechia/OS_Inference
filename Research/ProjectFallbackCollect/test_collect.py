"""Fake processes, clocks, measurements and registrations only. Never run a binary."""
from contextlib import ExitStack
from copy import deepcopy
import os
from pathlib import Path
import runpy
from subprocess import TimeoutExpired, SubprocessError
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


HERE=Path(__file__).resolve().parent
F=runpy.run_path(str(HERE/"collect.py"))
G=F["collect"].__globals__
C=F["C"]
fixture=runpy.run_path(str(HERE.parent/"ProjectFallbackAudit/test_check.py"))["fixture"]
encode,digest=F["encode"],F["digest"]


def stats(size):
    def counters(n):
        return dict(dirty_bytes=n,swapped_or_compressed_bytes=0,clean_bytes=0,
                    reclaimable_bytes=0,resident_bytes=n,wired_bytes=0)
    return {"TOTAL":counters(size),"mapped file":counters(1)}


class Pipe:
    def __init__(self,child,payload):
        self.child=child
        self.payload=payload
        self.closed=False
        self.count=0

    def write(self,raw):
        assert raw==b"Q"*32 and not self.closed
        self.count+=len(raw)
        return len(raw)

    def close(self):
        self.closed=True

    def read(self,n):
        if self.child.returncode is None:
            return None
        data,self.payload=self.payload[:n],self.payload[n:]
        return data

    def fileno(self):
        return 999999  # os.set_blocking is patched out


class Child:
    def __init__(self,host,cmd,index,env):
        self.host=host
        self.args=cmd
        self.pid=0
        self.env=env
        self.start=host.now
        self.returncode=None
        self.stdin=Pipe(self,b"")
        item=host.events[index]
        self.stdout=Pipe(self,host.raw if host.raw is not None else encode(item))
        self.stderr=Pipe(self,host.err)
        if index:
            host.scratch=Path(env["OS_RESEARCH_ARCHIVE"])
            host.assertEqual(os.listdir(host.scratch),[])
            host.assertEqual(host.scratch.stat().st_mode&0o777,0o700)
            if host.interfere:
                (host.scratch/"material").write_bytes(b"unexpected")

    def wait(self,timeout=None):
        if self.returncode is not None:
            return self.returncode
        assert self.stdin.closed and timeout==.75
        if self.host.fault=="interrupt":
            raise KeyboardInterrupt
        tick=self.host.now+750_000_000
        duration=15.1 if self.host.fault=="exit_poll" else 14.8
        if tick<self.start+round(duration*10**9):
            self.host.now=tick
            raise TimeoutExpired("simulated",timeout)
        self.host.now=self.start+round(duration*10**9)
        self.returncode=self.host.exit
        return self.returncode

    def poll(self):
        return self.returncode

    def kill(self):
        self.returncode=-9

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        assert self.returncode is not None


class Tests(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        self.tmp=Path(self.stack.enter_context(TemporaryDirectory(dir=HERE)))
        self.folder=self.tmp/"evidence"
        self.folder.mkdir(mode=0o700)
        self.probe=self.tmp/"project-probe"
        self.probe.write_bytes(b"inert placeholder")
        self.registration=C["R"]["registration"](digest(self.probe.read_bytes()))
        self.plan=C["plan"](self.registration,"d"*64,F["CODE"])
        self.pin=digest(encode(self.plan))
        F["put"](self.folder,"plan.json",self.plan)
        self.events=[x["event"] for x in fixture()[1]]
        self.children=[]
        self.now=10**9
        self.power="AC Power"
        self.free=14<<30
        self.swaps=[2,8]
        self.held=True
        self.load=1
        self.exit=0
        self.peak=F["LIMIT"]-1
        self.err=b""
        self.raw=None
        self.fault=""
        self.interfere=False
        self.checks=0
        # Fail closed if a path were ever to reach a real subprocess helper.
        self.stack.enter_context(patch("subprocess.Popen",side_effect=AssertionError("real subprocess")))
        self.stack.enter_context(patch("os.set_blocking"))
        self.stack.enter_context(patch.dict(os.environ,{k:"1" for k in F["FLAGS"]}|
                    dict(OS_PROBE_TIMING_ONLY="1",OS_RESEARCH_ARCHIVE="inherited",
                         OS_PROJECT_RESTORE_FIT="1",UNRELATED="secret"),clear=True))
        d=dict(F["D"],power=lambda:self.power,observe=self.observe,
               capacity={"sample":lambda *_:dict(swapouts_pages=self.swaps[0],swapins_pages=self.swaps[1]),
                         "compare":{"pre_run_load":lambda:dict(cpu_idle_pct=[91,92],gpu_busy_pct=self.load)}})
        self.stack.enter_context(patch.dict(G,D=d,stamp=self.stamp,
                 subprocess=SimpleNamespace(Popen=self.popen,PIPE=-1,
                              TimeoutExpired=TimeoutExpired,SubprocessError=SubprocessError),
                 time=SimpleNamespace(monotonic=lambda:self.now/10**9,monotonic_ns=lambda:self.now,
                                      time_ns=lambda:self.now+10**15),
                 secrets=SimpleNamespace(token_bytes=lambda n:b"Q"*n),
                 shutil=SimpleNamespace(disk_usage=lambda _:SimpleNamespace(free=self.free))))

    def stamp(self,*args):
        self.checks+=1
        if self.fault=="post" and self.checks>1:
            return "d"*64
        return digest(encode(self.registration))

    def popen(self,cmd,**kwargs):
        if self.fault=="launch":
            raise OSError("private exception")
        index=int(cmd[3]=="restored")
        self.assertEqual(cmd,[str(self.probe),str(self.tmp),*self.plan["commands"][index]])
        self.assertEqual(kwargs["stdin"],-1)
        self.assertEqual(kwargs["stdout"],-1)
        self.assertEqual(kwargs["stderr"],-1)
        child=Child(self,cmd,index,kwargs["env"])
        self.children.append(child)
        return child

    def observe(self,pid,origin):
        seconds=round(self.now/10**9-origin,6)
        if self.fault=="gap" and seconds==3:
            self.now+=850_000_000
            seconds+=.85
        if self.fault=="swap" and seconds==3:
            self.swaps[1]+=1
        if self.fault=="drop" and seconds==3:
            raise ValueError("in-progress observation failure")
        if self.fault=="exit_poll" and seconds==15:
            self.children[-1].returncode=0
            raise OSError("already exited")
        return dict(seconds=seconds,rows=stats(self.peak))

    def call(self,i=0,**kw):
        self.now=(1+30*i)*10**9
        args=dict(folder=self.folder,index=i,plan=self.plan,pin=self.pin,registration=self.registration,
                  probe=self.probe,fixtures=self.tmp,model=self.tmp,held=lambda:self.held,approved=True)
        return F["collect"](**dict(args,**kw))

    def test_success_and_isolation(self):
        first=self.call()
        self.assertEqual(first["next_index"],1)
        out=self.call(1)
        self.assertTrue(out["passed"])
        self.assertEqual(self.checks,4)
        self.assertEqual(out,F["replay"](self.folder,self.pin))
        self.assertEqual(len(out["resources"]),2)
        self.assertEqual(out["resources"][1]["samples"],19)
        self.assertEqual(out["resources"][1]["sampled_peak_bytes"],self.peak)
        self.assertEqual([c.stdin.count for c in self.children],[0,32])
        self.assertFalse(self.scratch.exists())
        self.assertNotIn("OS_RESEARCH_ARCHIVE",self.children[0].env)
        for c in self.children:
            self.assertEqual(c.env["HF_HUB_OFFLINE"],"1")
            self.assertEqual(c.env["TOKENIZERS_PARALLELISM"],"false")
            self.assertEqual(c.env["OSCILLA_MODEL_DIR"],str(self.tmp))
            self.assertTrue({"OS_PROBE_TIMING_ONLY","UNRELATED","OS_PROJECT_RESTORE_FIT"}.isdisjoint(c.env))
        for file in self.folder.iterdir():
            self.assertEqual(file.stat().st_mode&0o777,0o600)
            for needle in (str(self.tmp).encode(),b"Q"*32,b"secret"):
                self.assertNotIn(needle,file.read_bytes())
        rows=F["rows"](self.folder,self.pin)
        self.assertEqual(C["review"](self.plan,rows,self.pin)["status"],"verified")
        for i in (0,1):
            with self.assertRaises(ValueError):
                self.call(i)
        self.assertEqual(len(self.children),2)

    def test_disabled_and_rejected_context(self):
        for kw in (dict(approved=False),dict(held=lambda:1),dict(held=lambda:False),
                   dict(pin="0"*64),dict(registration={}),dict(index=1),dict(index=False)):
            with self.assertRaises(ValueError):
                self.call(**kw)
        with patch.dict(os.environ,{"OS_REQUIRE_POWER":"0"}):
            with self.assertRaises(ValueError):
                self.call()
        self.assertEqual(os.listdir(self.folder),["plan.json"])
        self.assertEqual(self.children,[])

    def test_unsafe_folder_and_prior_marker(self):
        self.folder.chmod(0o755)
        with self.assertRaises(ValueError):
            self.call()
        self.folder.chmod(0o700)
        alias=self.tmp/"alias"
        alias.symlink_to(self.folder)
        with self.assertRaises(ValueError):
            self.call(folder=alias)
        F["put"](self.folder,"00.started",dict(pin=self.pin,index=0,previous=None))
        with self.assertRaisesRegex(ValueError,"orphan_start"):
            self.call()
        self.assertEqual(self.children,[])

    def test_exit_and_interior_miss(self):
        self.fault="exit_poll"
        self.assertEqual(self.call()["resources"][0]["exit_misses"],1)
        self.fault="drop"
        r=self.call(1)
        self.assertFalse(r["passed"])
        self.assertIsNone(r["next_index"])
        self.assertEqual(self.children[1].returncode,-9)
        record=F["read_record"](self.folder,"01.json")
        self.assertEqual(record["guard"]["missed"],[3.0])
        self.assertEqual(record["guard"]["reason"],"sampling")
        self.assertEqual(self.checks,4)

    def test_terminal_attempts(self):
        variants=(("fault","post"),("fault","interrupt"),("fault","gap"),("fault","swap"),
                  ("fault","launch"),("load",16),("load",None),("power","Battery Power"),
                  ("peak",F["LIMIT"]),("free",F["FREE"]),("exit",1),("err",b"secret"),
                  ("raw",b'{}\n{}\n'),("raw",b'{"a":1,"a":1}\n'),("raw",b"x"*20000))
        for i,(key,value) in enumerate(variants):
            with self.subTest(k=key,i=i):
                old=getattr(self,key)
                self.folder=self.tmp/str(i)
                self.folder.mkdir(mode=0o700)
                F["put"](self.folder,"plan.json",self.plan)
                setattr(self,key,value)
                r=self.call()
                self.assertEqual(r["status"],"failed")
                self.assertIsNone(r["next_index"])
                item=(self.folder/"00.json").read_bytes()
                self.assertNotIn(b"secret",item)
                self.assertNotIn(b"private exception",item)
                self.assertNotIn(str(self.tmp).encode(),item)
                setattr(self,key,old)
                for j in (0,1):
                    with self.assertRaises(ValueError):
                        self.call(j)

    def test_changed_executable_after_preflight(self):
        self.probe.write_bytes(b"changed")
        self.assertEqual(self.call()["status"],"failed")
        self.assertEqual(self.children,[])

    def test_between_attempt_swap_and_mlx_peak(self):
        self.call()
        self.swaps[0]+=1
        self.assertEqual(self.call(1)["guard_reason"],"swap")
        self.assertEqual(len(self.children),1)

    def test_mlx_limit(self):
        self.events[0]["peak_mlx_bytes"]=F["LIMIT"]
        r=self.call()
        self.assertEqual(r["guard_reason"],"peak")
        self.assertEqual(r["status"],"failed")

    def test_stamp_paths_and_real_registration_interface(self):
        # The approved directory is physical. Only the existing registration
        # helper is allowed to follow known checkpoint-file aliases.
        fixtures=self.tmp/"fixtures"
        (fixtures/"8192").mkdir(parents=True)
        (fixtures/"manifest.json").write_bytes(b"metadata")
        f=fixtures/"8192/baseline.json"
        f.write_bytes(b"case")
        model=self.tmp/"model"
        model.mkdir()
        (model/"config.json").symlink_to(f)
        plan=dict(manifest_sha256=digest(b"metadata"),prompt_sha256=digest(b"case"))
        with patch.dict(F["R"],inspect=lambda m,p:self.registration),patch("os.access",return_value=True):
            def verify():
                return F["stamp"](self.probe,fixtures,model,plan)
            self.assertEqual(verify(),self.plan["registration_sha256"])
            f.rename(fixtures/"original")
            f.symlink_to(fixtures/"original")
            with self.assertRaises(ValueError):
                verify()

    def test_unknown_archive_entry_is_never_deleted(self):
        self.call()
        self.interfere=True
        with self.assertRaises(ValueError):
            self.call(1)
        self.assertEqual((self.scratch/"material").read_bytes(),b"unexpected")
        self.assertEqual(F["read_record"](self.folder,"01.json")["guard"]["reason"],"archive")

    def test_wrong_answer_and_refusal(self):
        self.events[0]["ids"][-1]+=1
        r=self.call()
        self.assertEqual(r["first_failure"]["reason"],"forced_suffix")
        with self.assertRaises(ValueError):
            self.call(1)
        self.assertEqual(len(self.children),1)

    def test_health_tampering(self):
        self.call()
        self.call(1)
        file=self.folder/"01.json"
        good=F["read_record"](self.folder,"01.json")
        for damaged in (dict(peak=3),dict(swap_end=[1,7]),dict(loads=[]),dict(ac=1),
                        dict(free=F["FREE"]),dict(wall_ns=9000),dict(missed=[5]),dict(samples=[])):
            rec=deepcopy(good)
            rec["guard"].update(damaged)
            file.write_bytes(encode(rec))
            with self.assertRaises(ValueError):
                F["replay"](self.folder,self.pin)
        file.write_bytes(encode(good))
        first=self.folder/"00.json"
        changed=F["read_record"](self.folder,"00.json")
        changed["guard"]["free"]+=1
        first.write_bytes(encode(changed))
        with self.assertRaisesRegex(ValueError,"marker"):
            F["replay"](self.folder,self.pin)


if __name__=="__main__":
    unittest.main()
