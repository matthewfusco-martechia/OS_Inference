"""Small, disposable receipts. No subprocess, compiler, SDK, hardware, lock or real captures."""
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
D=SimpleNamespace(**runpy.run_path(str(HERE/"probe.py")))
P,J,W=D.P,D.J,D.W
dump,sha=D.dump,D.sha
HOST=dict(cpu="Apple M5 Pro",ram_bytes=48<<30,macos="synthetic")
MEMORY=dict(zip(W.MEMORY,(1760<<20,1680<<20,1545<<20,1770<<20),strict=True))


def clock(i):
    return dict(unix_ns=2_000_000_000_000+i*1_000_000_000,monotonic_ns=i*1_000_000_000,
                swapouts_pages=19,power="AC Power")


def pair(sources,chars):
    return {k:dict(source=sources[k],exe=c*64) for k,c in zip(("g64","k32"),chars,strict=True)}


def pack(path,frozen,entries):
    path.mkdir(mode=0o700)
    pin=sha(dump(frozen))
    seal=sha(dump(entries))
    D.F.exclusive(path/"plan.json",dump(frozen))
    D.F.exclusive(path/"steps.json",dump(entries))
    D.F.exclusive(path/"seal.sha256",(seal+"\n").encode())
    return path,pin,seal


def parents(root):
    device=P.plan(HOST,pair(P.INPUTS,"ab"))
    base=pack(root/"device",device,[
        dict(layout=k,pin=sha(dump(device)),binary=device["built"][k]["exe"],
             lines=P.expected(k),start=clock(i*2+1),end=clock(i*2+2),power_checks=2)
        for i,k in enumerate(P.LAYOUTS)])
    joint=J.plan(J.prerequisite(*base),pair(J.S.SOURCES,"cd"))
    full=pack(root/"joint",joint,[
        dict(layout=k,order=o,pin=sha(dump(joint)),binary=joint["built"][k]["exe"],
             lines=J.expected(k,o),memory=MEMORY.copy(),power_checks=2,start=clock(i*2+5),end=clock(i*2+6))
        for i,(k,o) in enumerate(J.CASES)])
    return (*base,*full)


def records(frozen):
    out=[]
    for i,(k,order,mode) in enumerate(D.CASES):
        row=dict(layout=k,order=order,mode=mode,index=i,binary=frozen["built"][k]["exe"],
                 lines=W.expected(k,order,mode),memory=MEMORY.copy(),start=clock(i*2+13),end=clock(i*2+14),
                 power_checks=2,pin=sha(dump(frozen)))
        out.append(dict(row,stdout_sha256=sha(D.wire(row))))
    return out


class FakeStage:
    def __init__(self,root):
        self.S=SimpleNamespace(LIB=root/"lib",BUNDLES=["synthetic.bundle"])
        self.S.HEADERS={"_NumericsShims":"fixture.h"}
        self.S.LIB.mkdir()
        (self.S.LIB/self.S.BUNDLES[0]).mkdir()
        self.D=SimpleNamespace(inputs=lambda files:D.INVENTORY[files["unit"].decode()])
        self.checks=0
        self.compiled=[]

    def products(self):
        self.checks+=1

    def render(self,unused,key):
        return {"unit":key.encode()}

    def compile_one(self,d,key,*,typecheck):
        if typecheck:
            raise AssertionError
        self.compiled.append(key)
        (d/"unit").write_bytes(key.encode())
        (d/"module.modulemap").write_bytes(b'module Witness { header "Harness.h" export * }\n'
                                           b'module _NumericsShims { header "fixture.h" export * }\n')
        (d/"private-witness").write_bytes(b"not a program "+key.encode())
        (d/self.S.BUNDLES[0]).symlink_to(self.S.LIB/self.S.BUNDLES[0])
        return dict(source=D.INVENTORY[key],exe=sha((d/"private-witness").read_bytes()))


class Probe(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        self.root=Path(self.stack.enter_context(TemporaryDirectory(prefix=".cpu-",dir=HERE)))
        self.mock(D.F,"archives",return_value=(None,None,HOST))
        self.mock(D.F.C,"command",side_effect=AssertionError("no host queries"))
        self.mock(D.F,"locked",side_effect=AssertionError("no locks"))
        self.mock(D.subprocess,"Popen",side_effect=AssertionError("no launch"))
        self.mock(D.F.P,"powered",side_effect=AssertionError("no power reads"))
        self.mock(D.J.S,"products",side_effect=AssertionError("no product reads"))
        self.mock(D.J.S,"render",side_effect=AssertionError("no native render"))
        self.deps=parents(self.root)
        self.prior=D.prerequisite(*self.deps)
        self.plan=D.plan(self.prior,pair(D.INVENTORY,"ef"))
        self.rows=records(self.plan)
        self.sample=pack(self.root/"child",self.plan,self.rows)

    def mock(self,obj,attribute,**kwargs):
        return self.stack.enter_context(patch.object(obj,attribute,**kwargs))

    def replay(self):
        return D.replay(*self.sample,*self.deps)

    def test_linked_payload(self):
        report=self.replay()
        self.assertTrue(report["verified"])
        self.assertEqual(report["joint_evidence"],self.deps[-1])
        self.assertEqual(report["device_pin"],self.deps[1])
        self.assertEqual((report["attempts"],report["mutation_vetoes"],report["retained_detaches"]),(6,2,4))
        self.assertEqual(report["grant_bytes"],0)
        self.assertFalse(report["allocator_release_proven"] or report["timing_eligible"] or
                         report["live_authority"] or report["model"] or report["release_qualified"])
        self.assertEqual(report["outstanding_rows"],dict(retain=512,mutate=33792))
        self.assertEqual(report["private_metal_callbacks"],1440)
        self.assertNotIn(str(self.root).encode(),dump(self.plan))
        self.assertLess(sum(p.stat().st_size for p in self.sample[0].iterdir()),65536)

    def test_missing_or_tampered_parent(self):
        for i in (0,3):
            parent=self.deps[i]
            for name in ("steps.json","plan.json","seal.sha256"):
                path=parent/name
                original=path.read_bytes()
                try:
                    path.unlink()
                    with self.assertRaises(ValueError):
                        self.replay()
                    path.write_bytes(original+b" ")
                    with self.assertRaises(ValueError):
                        self.replay()
                finally:
                    path.write_bytes(original)
            alias=self.root/("link"+str(i))
            alias.symlink_to(parent)
            args=list(self.deps)
            args[i]=alias
            with self.assertRaises(ValueError):
                D.replay(*self.sample,*args)

    def test_resealed_wrong_prerequisite(self):
        for i in (0,3):
            parent=self.deps[i]
            shifted=json.loads((parent/"steps.json").read_bytes())
            shifted[0]["lines"][0]="not the expected witness"
            forged=pack(self.root/("forged"+str(i)),json.loads((parent/"plan.json").read_bytes()),shifted)
            deps=list(self.deps)
            deps[i:i+3]=forged
            with self.assertRaises(ValueError):
                D.prerequisite(*deps)
        # A valid but differently pinned Device parent must not satisfy Joint.
        dp=self.deps[0]
        moved=json.loads((dp/"steps.json").read_bytes())
        moved[-1]["power_checks"]+=1
        replacement=pack(self.root/"other",json.loads((dp/"plan.json").read_bytes()),moved)
        self.assertTrue(P.replay(*replacement)["verified"])
        with self.assertRaises(ValueError):
            D.prerequisite(*replacement,*self.deps[3:])

    def test_stage_guard_and_rescored_plan(self):
        for target in ("inventory","built","sources","host","cases","private","timeout_ns","grant_bytes"):
            candidate=deepcopy(self.plan)
            if target=="inventory":
                candidate[target]["g64"]="0"*64
            elif target=="built":
                candidate[target]["k32"]["source"]=candidate[target]["g64"]["source"]
            elif target=="sources":
                candidate[target].pop("ProjectPrivateWitness/stage.py")
            elif target=="host":
                candidate[target]["ram_bytes"]+=1
            elif target=="cases":
                candidate[target].reverse()
            elif target=="private":
                candidate[target]["pitch"]=166
            else:
                candidate[target]+=1
            with self.assertRaises(ValueError):
                D.verify(candidate,sha(dump(candidate)),self.prior,records(candidate))
        for chars in ("ff","fa","ec"):
            with self.assertRaises(ValueError):
                D.plan(self.prior,pair(D.INVENTORY,chars))

    def test_incomplete_attempts(self):
        for i in range(1,6):
            with self.assertRaises(ValueError):
                D.verify(self.plan,self.sample[1],self.prior,self.rows[:i])
            self.assertIsNone(D.verify(self.plan,self.sample[1],self.prior,self.rows[:i],complete=False))
        for rows in ([],self.rows*2,self.rows[::-1],self.rows[:4]+self.rows[:2]):
            with self.assertRaises(ValueError):
                D.verify(self.plan,self.sample[1],self.prior,rows)

    def test_child_external_digests(self):
        for index in (1,2):
            args=list(self.sample)
            args[index]="0"*64
            with self.assertRaises(ValueError):
                D.replay(*args,*self.deps)
        folder=self.sample[0]
        (folder/"extra").touch()
        with self.assertRaises(ValueError):
            self.replay()
        (folder/"extra").unlink()
        (folder/"seal.sha256").write_bytes(b"0"*64+b"\n")
        with self.assertRaises(ValueError):
            self.replay()

    def test_semantic_tamper_with_new_row_seal(self):
        for j,(index,path,bad) in enumerate([
                (1,("index",),True),(4,("mode",),"retain"),(5,("binary",),"e"*64),
                (5,("pin",),"a"*64),(3,("end","power"),"Battery Power"),(4,("start","swapouts_pages"),20),
                (5,("end","swapouts_pages"),False),(0,("start","unix_ns"),clock(12)["unix_ns"]),
                (3,("start","monotonic_ns"),clock(18)["monotonic_ns"]),(0,("power_checks",),True),
                (0,("power_checks",),1),(0,("end","unix_ns"),clock(14)["unix_ns"]+100_000_000),
                (1,("memory","task_resident_peak"),4<<30),(1,("memory","wait4_peak_rss"),0),
                (5,("lines",-2),"terminal 240 240 240 1 0 0"),(3,("stdout_sha256",),"a"*64),
                (4,("lines",18),self.rows[1]["lines"][18])]):
            rows=deepcopy(self.rows)
            dest=rows[index]
            if len(path)==2:
                dest=dest[path[0]]
            dest[path[-1]]=bad
            if path[0]=="lines":
                rows[index]["stdout_sha256"]=sha(D.wire(rows[index]))
            item=pack(self.root/f"change-{j}",self.plan,rows)
            with self.subTest(path=path), self.assertRaises(ValueError):
                D.replay(*item,*self.deps)

    def fake(self,fail=None):
        slot=self.root/"private-drain-01"
        fake=FakeStage(self.root)
        self.stack.enter_context(patch.dict(D.build.__globals__,{"stage":lambda:fake}))
        self.stack.enter_context(patch.dict(D.os.environ,{k:"1" for k in D.FLAGS}))
        self.mock(D.F,"locked",return_value=None)
        self.mock(D.F.P,"powered",return_value=True)
        self.mock(D.F.P,"finish",return_value=None)
        self.mock(D.J,"watch",return_value=(MEMORY["wait4_peak_rss"],2))
        self.mock(D.os,"access",return_value=True)
        self.mock(D.F.C,"boundary",side_effect=[clock(i+13) for i in range(12)])
        invocations=[]
        def fakechild(cmd,**kw):
            index=len(invocations)
            invocations.append(cmd)
            layout,order,mode=W.CASES[index]
            self.assertEqual(cmd,[slot/layout/"private-witness",order,mode])
            self.assertEqual({k:kw["env"][k] for k in (*D.FLAGS,"OS_PRIVATE_WITNESS")},
                             {k:"1" for k in (*D.FLAGS,"OS_PRIVATE_WITNESS")})
            self.assertNotIn("OSCILLA_MODEL_DIR",kw["env"])
            raw=D.wire(self.rows[index])
            if index==fail:
                raw=raw.replace(b"private 0 0",b"private 9 0")
            kw["stdout"].write(raw)
            return object()
        self.mock(D.subprocess,"Popen",side_effect=fakechild)
        return slot,fake,invocations

    def test_synthetic_supervision(self):
        slot,fake,calls=self.fake()
        with patch.dict(D.os.environ,{"OSCILLA_MODEL_DIR":"omit"}):
            registration=D.build(slot,self.deps)
            result=D.measure(slot,registration["pin"],self.deps)
        self.assertEqual(len(calls),6)
        self.assertEqual(fake.compiled,["g64","k32"])
        self.assertGreaterEqual(fake.checks,8)
        self.assertEqual(result,D.replay(slot/"data",registration["pin"],result["evidence_sha256"],*self.deps))
        with self.assertRaises(ValueError):
            D.measure(slot,registration["pin"],self.deps)
        self.assertEqual(len(calls),6)

    def test_missing_flag(self):
        slot,_,calls=self.fake()
        for key in D.FLAGS:
            with patch.dict(D.os.environ,{key:"0"}),self.assertRaises(ValueError):
                D.build(slot,self.deps)
        self.assertFalse(slot.exists() or calls)

    def test_no_build_for_bad_parent(self):
        slot,fake,calls=self.fake()
        (self.deps[3]/"seal.sha256").unlink()
        with self.assertRaises(ValueError):
            D.build(slot,self.deps)
        self.assertFalse(slot.exists() or calls or fake.compiled)

    def test_raw_attempt_preserved_and_never_retried(self):
        slot,_,calls=self.fake(fail=2)
        pin=D.build(slot,self.deps)["pin"]
        with self.assertRaises(ValueError):
            D.measure(slot,pin,self.deps)
        self.assertEqual(len(calls),3)
        stopped=json.loads((slot/"stopped.json").read_bytes())
        self.assertEqual((stopped["phase"],stopped["completed"],stopped["index"]),("child",2,2))
        self.assertFalse(stopped["resumable"] or stopped["verified"])
        self.assertTrue((slot/"private/02.stdout").is_file() and (slot/"private/02.attempt").is_file())
        self.assertFalse((slot/"private/03.attempt").exists() or (slot/"data/seal.sha256").exists())
        with self.assertRaises(ValueError):
            D.measure(slot,pin,self.deps)
        self.assertEqual(len(calls),3)

    def test_generated_source_drift(self):
        slot,_,calls=self.fake()
        pin=D.build(slot,self.deps)["pin"]
        (slot/"k32/unit").write_bytes(b"modified")
        with self.assertRaises(ValueError):
            D.measure(slot,pin,self.deps)
        self.assertFalse(calls)
        self.assertEqual(json.loads((slot/"stopped.json").read_bytes())["phase"],"inventory")

    def test_release_drift_between_children(self):
        slot,fake,calls=self.fake()
        pin=D.build(slot,self.deps)["pin"]
        self.mock(fake,"products",side_effect=[None,ValueError("release changed")])
        with self.assertRaises(ValueError):
            D.measure(slot,pin,self.deps)
        self.assertEqual(len(calls),1)
        self.assertEqual(json.loads((slot/"stopped.json").read_bytes())["completed"],1)
        self.assertFalse((slot/"data/seal.sha256").exists())

    def test_new_swap_prevents_next_child(self):
        slot,_,calls=self.fake()
        pin=D.build(slot,self.deps)["pin"]
        self.mock(D.F.C,"boundary",side_effect=[clock(13),clock(14),dict(clock(15),swapouts_pages=20)])
        with self.assertRaises(ValueError):
            D.measure(slot,pin,self.deps)
        self.assertEqual(len(calls),1)
        self.assertEqual(json.loads((slot/"stopped.json").read_bytes())["phase"],"preflight")
        self.assertFalse((slot/"private/01.attempt").exists())

    def test_last_attempt_cannot_rewrite_marker(self):
        slot,_,calls=self.fake()
        pin=D.build(slot,self.deps)["pin"]
        def clocks():
            for i in range(12):
                if i==11:
                    (slot/"private/00.attempt").write_bytes(b"changed")
                yield clock(i+13)
        self.mock(D.F.C,"boundary",side_effect=clocks())
        with self.assertRaises(ValueError):
            D.measure(slot,pin,self.deps)
        self.assertEqual(len(calls),6)
        self.assertEqual(json.loads((slot/"stopped.json").read_bytes())["phase"],"seal")
        self.assertFalse((slot/"data/seal.sha256").exists())

    def test_bad_registration_or_joint_record_blocks_measure(self):
        slot,_,calls=self.fake()
        pin=D.build(slot,self.deps)["pin"]
        with self.assertRaises(ValueError):
            D.measure(slot,"1"*64,self.deps)
        (self.deps[3]/"steps.json").write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            D.measure(slot,pin,self.deps)
        self.assertFalse(calls or (slot/"started").exists())


if __name__=="__main__":
    unittest.main()
