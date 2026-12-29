"""Synthetic processes, real replay code. No child process, device or tokenizer."""
from argparse import Namespace
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
M=runpy.run_path(str(HERE/"study.py"))
S=M["S"]
handoff=S["dependency"]("ProjectWriterHandoff/test_handoff.py",
    "c3a6924a859f822c2314ef823d85485a9ced877968a5df1e71104d194794c671")
prior=S["dependency"]("ProjectPairedPilot/test_study.py",
    "512824d9cc375f772c38608836ce7111c371573886b1632c858f8f63b0fc9c55")
digest,encode,Trial=M["digest"],M["encode"],M["Trial"]


def dummy(i,p,pin):
    doc=prior["dummy"](i,p,pin)
    doc["trace"]["command"]=M["CMD"][i]
    def ns(a,k=""):
        if isinstance(a,dict):
            return {n:ns(v,n) for n,v in a.items()}
        if isinstance(a,list):
            return [ns(v,k) for v in a]
        return a*5_000_000+1000*i if k.endswith("_ns") else a
    doc["events"]=[ns(handoff["mock"](i))]
    return doc


def synthetic_stage(proof):
    # A surrogate inventory, never valid against the source regenerating registration path.
    stage=M["reg"]["parse"]((HERE/"stage-dry.json").read_bytes())
    stage["sealed_parent"]=proof
    stage["files"][M["READER"]]=digest(b"synthetic reader")
    stage["generated"]=digest(b"".join((name+" "+stage["files"][name]+"\n").encode()
                             for name in sorted(stage["files"])))
    return digest(encode(stage))


def write_parent(folder,count=10):
    folder.mkdir()
    parent=prior["Synthetic"]()
    plan=parent.plan(prior["fake_build"]())
    plan_bytes=encode(plan)
    pin=last=digest(plan_bytes)
    (folder/"plan.json").write_bytes(plan_bytes)
    for i in range(min(count+1,10)):
        (folder/f"{i:02}.started").write_bytes(encode(dict(index=i,pin=pin,previous=last,
                                                         command=plan["commands"][i])))
        if i==count:
            break
        raw=encode(prior["dummy"](i,plan,pin))
        (folder/f"{i:02}.json").write_bytes(raw)
        last=digest(raw)
    return parent.inspect(folder,pin)[-1]


class Writer(unittest.TestCase):
    def setUp(self):
        block=patch("subprocess.Popen",side_effect=AssertionError("no native launch"))
        block.start()
        self.addCleanup(block.stop)
        tmp=TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.out=Path(tmp.name).resolve()
        self.parent=self.out/"parent"
        doc=write_parent(self.parent)
        self.proof=S["proof"](doc,doc["pin"],doc["stamp"])
        self.stage=synthetic_stage(self.proof)
        self.inputs=(self.parent,doc["pin"],doc["stamp"],self.stage)
        self.trial=M["portable"](*self.inputs)
        self.build=dict(schema=1,stage_sha256=self.stage,binary=digest(b"synthetic handoff"),
                        objects=prior["stub"](S["OBJECTS"]),release=S["release_reference"](),
                        release_rechecked=True)
        self.p=self.trial.plan(self.build,digest(b"synthetic reader"))
        self.pin=self.link=digest(encode(self.p))
        self.root=self.out/"root"
        self.root.mkdir()
        (self.root/"plan.json").write_bytes(encode(self.p))
        self.a=Namespace(root=self.root,index=0,pin=self.pin,out=self.out/"sealed",
                         fixtures=self.out/"fixtures",binary=self.out/"probe")

    def emit(self,i,mutate=None,marker_only=False):
        marker=dict(index=i,pin=self.pin,previous=self.link,command=M["CMD"][i])
        (self.root/f"{i:02}.started").write_bytes(encode(marker))
        if not marker_only:
            doc=dummy(i,self.p,self.pin)
            if mutate:
                mutate(doc)
            (self.root/f"{i:02}.json").write_bytes(encode(doc))
            self.link=digest(encode(doc))

    def inspect(self):
        return self.trial.inspect(self.root,self.pin)[-1]

    def export(self):
        return self.trial.seal(self.a)

    def test_complete_raw_closure(self):
        for i in range(6):
            self.emit(i)
        r=self.export()
        self.assertEqual([r[k] for k in ("verified","matched_control_ids","matched_replacement_ids",
                         "delivered_extensions","submitted","drained")],[6,264,280,16,11,11])
        self.assertEqual([v["a_delivered"] for v in r["runs"]],[[18,24]]*4+[[18],[18]])
        self.assertEqual([v["b_delivered"] for v in r["runs"]],[[22]]*6)
        self.assertEqual(r["pending_sampled_steps"],0)
        self.assertTrue(r["complete"])
        self.assertFalse(any(r[k] for k in M["FLAGS"]))
        check=lambda: M["close"](self.a.out,self.pin,r["stamp"],*self.inputs,False)
        self.assertEqual(r,check())
        with self.assertRaises(ValueError):
            M["close"](self.a.out,self.pin,r["stamp"],*self.inputs,True)
        with self.assertRaises(ValueError):
            M["close"](self.a.out,self.pin,"f"*64,*self.inputs,False)
        (self.parent/"07.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            check()

    def test_parent_full_and_stale(self):
        r=write_parent(self.out/"stopped",9)
        with self.assertRaises(ValueError):
            M["portable"](self.out/"stopped",r["pin"],r["stamp"],self.stage)
        with self.assertRaises(ValueError):
            M["portable"](self.parent,self.inputs[1],"c"*64,self.stage)
        with self.assertRaises(ValueError):
            Trial(self.proof,M["DRY"])
        dry=M["reg"]["parse"]((HERE/"stage-dry.json").read_bytes())
        for key in ("control","intermediate"):
            proof=deepcopy(self.proof)
            proof[key][0]="7"*64
            with self.assertRaises(ValueError):
                Trial(proof,self.stage).inspect(self.root,self.pin)
        with self.assertRaises(ValueError):
            self.trial.plan(self.build,dry["files"][M["READER"]])
        with self.assertRaises(ValueError):
            Trial(self.proof,"b"*64).inspect(self.root,self.pin)

    def test_supply_chain(self):
        self.assertEqual((len(self.build["release"]),len(self.build["objects"])),(20,7))
        for group in ("release","objects"):
            for name in self.build[group]:
                altered=deepcopy(self.build)
                altered[group][name]="e"*64
                with self.subTest(name=name),self.assertRaises(ValueError):
                    if group=="release":
                        self.trial.plan(altered,digest(b"synthetic reader"))
                    else:
                        inspect=M["bind"](M["checked"],attest=lambda a:(None,altered,self.p["stage"]))
                        inspect(self.a,self.p)
                altered[group].pop(name)
                with self.assertRaises(ValueError):
                    self.trial.plan(altered,digest(b"synthetic reader"))
        for attr,value in [("binary","0"*64),("stage_sha256",M["DRY"]),("release_rechecked",1)]:
            with self.assertRaises(ValueError):
                self.trial.plan(dict(self.build,**{attr:value}),digest(b"synthetic reader"))
        for change in (lambda p:p["stage"]["files"].update(extra="4"*64),
                       lambda p:p["lease"].update(binary_sha256="3"*64),
                       lambda p:p["commands"][0].__setitem__(2,"move"),
                       lambda p:p.update(dispatch=True),lambda p:p["budget"]["move"].update(credited_bytes=1)):
            altered=deepcopy(self.p)
            change(altered)
            raw=encode(altered)
            (self.root/"plan.json").write_bytes(raw)
            with self.assertRaises(ValueError):
                self.trial.inspect(self.root,digest(raw))

    def test_custody_and_clocks(self):
        for i in range(6):
            self.emit(i)
        self.inspect()
        def negative(i,change):
            name=self.root/f"{i:02}.json"
            raw=name.read_bytes()
            x=M["reg"]["parse"](raw)
            change(x["events"][0])
            # Re-evaluate the actual row, before any following chain link could fail.
            first=None if not i else self.inspect()["runs"][0]
            with self.assertRaises(ValueError):
                M["observation"](self.p,self.pin,i,x,first,0,set())
        for i,fn in ((0,lambda e:e["branches"][0].update(held_sha256="e"*64)),
                     (1,lambda e:e["branches"][0].update(active_sha256="8"*64)),
                     (2,lambda e:e["branches"][1].update(intermediate_sha256="f"*64)),
                     (2,lambda e:e["counts"].update(moved=239)),
                     (3,lambda e:e["branches"][1].update(preserved_sha256="f"*64)),
                     (3,lambda e:e["branches"][1]["callback_ns"].__setitem__(22,e["pending_ns"])),
                     (4,lambda e:e["counts"].update(submitted=2)),
                     (4,lambda e:e["counts"].update(returned=1199)),
                     (5,lambda e:e["branches"][0].update(active_sha256="e"*64)),
                     (5,lambda e:e["branches"][0]["ids"].append(24)),
                     (5,lambda e:e["counts"].update(published=1)),
                     (5,lambda e:e["counts"].update(retries=1)),
                     (5,lambda e:e["counts"].update(drained=1)),
                     (5,lambda e:e["memory"].update(reserve_bytes=0)),
                     (5,lambda e:e.update(audited_ns=e["drain_ns"][-1]))):
            negative(i,fn)

    def test_resource_and_receipt_refusals(self):
        def run(x,seen):
            return M["observation"](self.p,self.pin,0,x,None,0,seen)
        seen=set()
        x=dummy(0,self.p,self.pin)
        run(x,seen)
        with self.assertRaises(ValueError):
            run(x,seen)
        for fn in (lambda r:r.update(ack_ns=2_600_000_000),lambda r:r.update(swap_after=8),
                   lambda r:r.update(index=False),lambda r:r.update(extra=True),
                   lambda r:r["trace"].update(power_start="Battery Power"),
                   lambda r:r["trace"].update(binary_sha256="1"*64),
                   lambda r:r["trace"]["samples"][-1].update(seconds=2.4),
                   lambda r:r["events"][0].update(peak_footprint_bytes=12<<30),
                   lambda r:r["events"][0].update(peak_resident_bytes=12<<30),
                   lambda r:r["events"][0].update(peak_mlx_bytes=12<<30),
                   lambda r:r["events"].append({})):
            y=deepcopy(x)
            fn(y)
            with self.assertRaises(ValueError):
                run(y,set())

    def test_marker_and_export(self):
        self.emit(0)
        with self.assertRaises(ValueError):
            self.export()
        self.emit(1,marker_only=True)
        stop=self.export()
        self.assertFalse(stop["complete"])
        self.assertEqual(stop["failures"][0]["phase"],"unknown")
        self.assertEqual(stop,M["close"](self.a.out,self.pin,stop["stamp"],*self.inputs,True))
        self.emit(2)
        with self.assertRaises(ValueError):
            self.inspect()

    def test_preflight_has_no_retry_or_leaked_path(self):
        run=M["bind"](M["step"],checked=lambda *a: (_ for _ in ()).throw(OSError("/private/secret")))
        error=run(self.a,self.trial)
        self.assertEqual(error["failures"],[dict(index=0,reason="preflight",phase="preflight",child_exit=None)])
        self.assertNotIn(b"secret",(self.root/"00.failure.json").read_bytes())
        self.assertEqual(error,self.export())
        with self.assertRaises(ValueError):
            run(self.a,self.trial)
        with self.assertRaises(ValueError):
            run(Namespace(**dict(vars(self.a),index=1)),self.trial)
        (self.root/"00.stderr").write_bytes(b"")
        with self.assertRaises(ValueError):
            self.inspect()

    def fake_step(self,fault="none"):
        # Execute the actual supervisor's argv, env, temp files, normalizer and re-attestation.
        # Replace the machine-facing system probes, the child and the pipe reader only.
        from unittest.mock import MagicMock, Mock
        import tempfile
        self.a.model=self.out/"model"
        x=dummy(0,self.p,self.pin)
        base=9_000_000_000
        child=MagicMock()
        child.__enter__.return_value=child
        child.returncode=78 if fault=="quarantine" else 0
        child.wait.return_value=child.returncode
        def process(cmd,**kw):
            self.assertEqual(cmd,[self.a.binary,self.a.fixtures,"8192",*M["CMD"][0]])
            self.assertTrue(all(kw["env"][k]=="1" for k in (
                "OS_WRITER_HANDOFF","OS_PAIRED_HOST","OS_REQUIRE_POWER","OS_PROJECT_COMBINED_ACK",
                "OS_LOCAL_M5_QUEUE","OS_CORE_QUEUE")))
            if fault=="launch":
                raise OSError("private data")
            if fault=="stderr":
                kw["stderr"].write(b"never exported")
            return child
        def receive(proc,trace,start,guard,swaps):
            self.assertEqual(proc,child)
            if fault=="quarantine":
                raise ValueError("missing or oversized host response")
            trace.update(samples=x["trace"]["samples"],attempted=4)
            if fault=="wrong status":
                x["events"][0]["status"]="cancelled"
            return x["ack_ns"],[encode(M["pilot"]["C"]["relative"](x["events"][0],-start))]
        timer=SimpleNamespace(time_ns=Mock(side_effect=[x["started_ns"],x["ended_ns"]]),
                              monotonic_ns=Mock(side_effect=[base,base+x["elapsed_ns"]]))
        driver=SimpleNamespace(power=lambda:"AC Power",system_swaps=lambda:7,platform=lambda:self.p["device"],
              verify=M["reg"],estimate=lambda pt:dict(estimated_resident_bytes=M["reg"]["classic"]["estimate"](pt)))
        ctx=({"chat":{"load_driver":lambda:driver}},)
        checks=Mock(side_effect=[ctx,ValueError("changed input") if fault=="after" else ctx])
        step=M["bind"](M["step"],checked=checks)
        study=M["pilot"]["C"]["study"]
        with patch.dict(study,capture=M["bind"](study["capture"],time=timer)), \
                patch.dict(M["pilot"]["R"],receive=receive), \
                patch.dict("os.environ",OS_LOCAL_M5_QUEUE="1"), \
                patch.object(tempfile,"tempdir",str(self.out)), \
                patch("subprocess.Popen",side_effect=process) as spawn:
            result=step(self.a,self.trial)
        self.assertEqual(spawn.call_count,1)
        self.assertEqual(checks.call_count,2 if fault in ("none","after","wrong status") else 1)
        self.assertEqual(result,self.inspect())
        self.assertFalse((self.root/"00.stderr").exists())
        return result

    def test_mock_child_and_ack(self):
        self.assertEqual(self.fake_step()["verified"],1)

    def test_spawn_error(self):
        err=self.fake_step("launch")["failures"][0]
        self.assertEqual(err,dict(index=0,phase="launch",reason="launch",child_exit=None))

    def test_quarantine(self):
        err=self.fake_step("quarantine")["failures"][0]
        self.assertEqual(err,dict(index=0,phase="capture",reason="native drain quarantined",child_exit=78))
        self.assertEqual(self.export()["verified"],0)

    def test_no_stderr(self):
        self.assertEqual(self.fake_step("stderr")["failures"][0]["reason"],"unexpected stderr")

    def test_recheck_inputs(self):
        self.assertEqual(self.fake_step("after")["failures"][0]["phase"],"attestation")
        self.assertFalse((self.root/"00.json").exists())

    def test_wrong_status(self):
        self.assertEqual(self.fake_step("wrong status")["failures"][0]["phase"],"state")
        self.assertFalse((self.root/"00.json").exists())

    def test_bad_failure_and_ambiguous_attempt(self):
        self.fake_step("quarantine")
        path=self.root/"00.failure.json"
        v=M["reg"]["parse"](path.read_bytes())
        for override in (dict(reason="interrupted"),dict(phase="attestation"),
                         dict(child_exit=None),dict(child_exit=True),dict(raw="unexpected")):
            path.write_bytes(encode(dict(v,**override)))
            with self.assertRaises(ValueError):
                self.inspect()
        path.write_bytes(encode(v))
        (self.root/"00.json").write_bytes(encode(dummy(0,self.p,self.pin)))
        with self.assertRaises(ValueError):
            self.inspect()

    def test_prior_seal_required_for_every_api(self):
        m=M["replay"]
        fake=dict(S,replay_parent=lambda *args: (_ for _ in ()).throw(ValueError("missing external proof")))
        with self.assertRaisesRegex(ValueError,"missing external proof"):
            M["bind"](m,S=fake)(self.root,self.pin,"8"*64,"no access",*self.inputs,full_source=False)
        with self.assertRaises(ValueError):
            M["disjoint"](self.parent/"new",self.parent)
        with self.assertRaises(ValueError):
            M["disjoint"](self.parent,self.parent/"file")


def source_check():
    """Optional extra check from a full source tree. Never stages, builds or launches."""
    proof=handoff["parent"]()
    _,meta=S["compose"](parent=proof)
    pin=digest(encode(meta))
    build=dict(schema=1,stage_sha256=pin,binary=digest(b"synthetic handoff"),
               objects=prior["stub"](S["OBJECTS"]),release=S["release_reference"](),
               release_rechecked=True)
    plan=Trial(proof,pin,True).plan(build,meta["files"][M["READER"]])
    if plan["stage"]!=meta:
        raise ValueError("source divergence")
    bad=synthetic_stage(proof)
    try:
        Trial(proof,bad,True).plan(dict(build,stage_sha256=bad),digest(b"synthetic reader"))
    except ValueError as exc:
        if str(exc)=="wrong handoff stage":
            return
        raise
    raise AssertionError("surrogate source should fail full regeneration")


if __name__=="__main__":
    import sys
    if "--full-source" in sys.argv[1:]:
        sys.argv.remove("--full-source")
        source_check()
    unittest.main()
