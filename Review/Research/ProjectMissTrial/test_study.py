"""No queue, model, Git or native process. Real public references, synthetic trial data."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"study.py"))
X,F,V,M = (S[k] for k in ("X","F","V","M"))
fixture = runpy.run_path(str(HERE.parent/"ProjectMissAttribution/test_review.py"))
encode,digest = S["encode"],S["digest"]
pins = {"k32":"1"*64}
AFTER,G = 123456789,1<<30
PARENT = dict(pin="a"*64,evidence="b"*64,report_sha256="c"*64)


def parent():
    rows = [dict(index=i,case=case,arm=arm,matched_prior=True,failures=[])
            for i,(case,arm) in enumerate(M["ORDER"])]
    rows[3].update(prior_index=12,prior_first_error=48,prior_ids_required=49,
        prompt_sha256=X["src"]["PROMPTS"]["original"],history_sha256=M["src"]["HISTORY"]["archive_logbook"],
        supplied_count=55,proposals=fixture["O"][:49]+[15]*7)
    return dict(complete=True,partial=False,conditional_only=True,attempts=8,processes=8,failures=[],
                release_qualified=False,plan_sha256=PARENT["pin"],evidence_sha256=PARENT["evidence"],
                prior=dict(plan=S["L"]["OLD"],evidence=S["L"]["EVIDENCE"],rows_bound=18,rows_replayed=18),
                rows=rows,pairs=[{}]*4)


def setup():
    fake = (dict(matched=PARENT),SimpleNamespace(decode=lambda *a,**k:""),{},set(),AFTER,
            {k:k.encode() for k in fixture["FREE"]})
    def dummy_digest(x):
        if x in (b"original",b"sham"):
            return X["src"]["PROMPTS"][x.decode()]
        return digest(x)
    with patch.dict(S["Study"].__init__.__globals__,prerequisites=lambda *a:fake,digest=dummy_digest):
        return S["Study"](None,None,"2"*64)


def sample(t):
    def group(n):
        return dict(dirty_bytes=n,swapped_or_compressed_bytes=0,clean_bytes=0,reclaimable_bytes=0,
                    resident_bytes=n,wired_bytes=2*G)
    return dict(seconds=t,rows={"TOTAL":group(9*G),"mapped file":group(G)})


def record(j,prev,src):
    raw = encode(dict(kind="conditional_feedback",proposals=src["proposals"],active_kv=src["active_kv"],
                      consumed=src["consumed"],supplied_count=j["supplied_count"],text=None,prompt_ids=None,
                      duration_ns=1500000000,kv_group_size={"key":32,"value":64},
                      kv_allocated_bytes=33792*48640,phys_footprint_peak_bytes=9*G,resident_bytes=130000000))
    route = S["receipt"](j,digest(encode(src["consumed"])))
    route["cursors"] = src["cursors"]
    t = dict(index=j["index"],command=j["command"],binary_sha256=pins["k32"],previous_sha256=prev,
             checkpoint_sha256=S["lib"]["assets"]["checkpoint_sha256"],preflight_swapouts=0,
             power_start="AC Power",power_end="AC Power",swapouts=0,elapsed_s=3.1,wall_s=3.1,
             attempted=3,exit_poll=False,missed=[],samples=[sample(q) for q in (1,2,3)],
             result_sha256=digest(raw),sampled_peak_bytes=10*G,spawn_ns=AFTER+(j["index"]+1)*4*10**9,
             route=route,stderr_sha256=digest(S["PREFIX"]+encode(route)),exit_code=0,
             before=dict(cpu_idle_pct=[45,68],gpu_busy_pct=15))
    return raw,t


class Tests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=HERE)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.study = setup()
        self.data = fixture["fixture"]()

    def save(self,name,count=4,torn=False):
        root = self.root/name
        root.mkdir()
        raw = encode(self.study.plan(pins))
        pin = prev = digest(raw)
        (root/"plan.json").write_bytes(raw)
        for i,j in enumerate(self.study.jobs[:count]):
            (root/f"{i:02}.attempt.json").write_bytes(encode(dict(index=i,plan=pin,previous=prev)))
            if torn and i+1==count:
                break
            raw,t = record(j,prev,self.data[i])
            (root/f"{i:02}.result.json").write_bytes(raw)
            (root/f"{i:02}.trace.json").write_bytes(encode(t))
            prev = digest(encode(t))
        return root,pin

    def test_parent_gate(self):
        ok = lambda r:S["require_matched"](r,fixture["O"],PARENT["pin"],PARENT["evidence"])
        ok(parent())
        for drift in (dict(processes=7),dict(complete=False),dict(partial=True),dict(failures=[{}]),
                      dict(plan_sha256="f"*64),dict(pairs=[{}]*3)):
            with self.assertRaises(ValueError):
                ok(dict(parent(),**drift))
        for i in (0,47,48):
            r = parent()
            r["rows"][3]["proposals"][i] += 1
            with self.assertRaises(ValueError):
                ok(r)
        with patch.dict(S["Study"].__init__.__globals__,prerequisites=lambda *a:(_ for _ in ()).throw(ValueError())):
            with self.assertRaises(ValueError):
                S["stage"](S["Study"](None,None),self.root/"no-stage")

    def test_full_replay_precedes_source(self):
        # Only the prior raw reader is mocked. No historical inputs are regenerated.
        refs,_,base,order,after = X["published"]()
        objects = dict(zip(S["g"]["OBJECTS"],base["objects"],strict=True))
        calls = []
        result = parent()
        def read(root,pin,partial,evidence):
            calls.append((root,pin,partial,evidence))
            return result
        old = SimpleNamespace(registered=lambda *a:dict(objects=objects,registered_cli={}),
                              replay=read,old=SimpleNamespace(objects=objects,blocked=set()))
        fixture_order = SimpleNamespace(replay=lambda *a:order,tok=None,
                                        data={(32704,k):(b"fake",) for k in fixture["FREE"]})
        (self.root/"07.trace.json").write_bytes(encode(dict(spawn_ns=after,wall_s=1)))
        triple = (self.root,PARENT["pin"],PARENT["evidence"])
        with patch.dict(M,Study=lambda *a:old),patch.dict(S["L"],Study=lambda *a:fixture_order):
            checked = S["prerequisites"](None,triple,fixture["FREE"])
            self.assertEqual(checked[0]["matched"]["report_sha256"],digest(encode(result)))
            self.assertEqual(calls,[(self.root,PARENT["pin"],False,PARENT["evidence"])])
            result["rows"][3]["proposals"][48] = 220
            with self.assertRaises(ValueError):
                S["Study"](None,triple)

    def test_complete_and_tamper(self):
        source,pin = self.save("complete")
        out = self.root/"export"
        result = self.study.seal(source,pin,out)
        self.assertTrue(result["complete"])
        self.assertFalse(result["quality_credit"] or result["release_qualified"] or result["timing_eligible"])
        self.assertEqual(result,self.study.replay(out,pin,False,result["evidence_sha256"]))
        self.assertTrue(result["result"]["conditional"][0]["free_elm_and_stop"])
        with self.assertRaises(ValueError):
            self.study.replay(out,pin,False,"0"*64)
        self.study.source = "0"*64
        with self.assertRaises(ValueError):
            self.study.replay(out,pin)

    def test_stop_boundary(self):
        for i in (2,3):
            self.data[i]["proposals"][55] = 151643
            fixture["feedback"](self.data[i])
        r = self.study.replay(*self.save("other-stop"))
        self.assertTrue(r["result"]["conditional"][0]["exact_elm_then_stop_class"])
        self.assertFalse(r["result"]["conditional"][0]["free_elm_and_stop"])
        for i in (2,3):
            self.data[i]["proposals"][44] = fixture["Q"][44]
        self.data[3]["proposals"][45] = 151645
        for i in (2,3):
            fixture["feedback"](self.data[i])
        r = self.study.replay(*self.save("earlier"))
        self.assertIsNone(r["result"]["conditional"][1]["at_48"])
        self.assertIsNone(r["result"]["conditional"][1]["exact_elm_then_stop_class"])

    def test_stopped_controls(self):
        self.data[0]["proposals"][63] = 15
        src,pin = self.save("drift",1)
        result = self.study.seal(src,pin,self.root/"halt",True)
        self.assertEqual(result["pending"],[1,2,3])
        self.assertIn("unassisted_prefix_drift",result["failures"][0]["reasons"])
        self.assertIsNone(result["result"])
        with self.assertRaises(ValueError):
            self.study.replay(*self.save("extra",2),partial=True)
        with self.assertRaises(ValueError):
            self.study.seal(*self.save("empty",0),self.root/"bad",True)

    def test_interruption_and_stale_state(self):
        src,pin = self.save("torn",2,True)
        self.assertEqual(self.study.seal(src,pin,self.root/"stop",True)["failures"][0]["reasons"],["interrupted"])
        with self.assertRaises(ValueError):
            self.study.seal(*self.save("missing",3),self.root/"incomplete",True)
        self.data[3]["active_kv"] = self.data[1]["active_kv"]
        result = self.study.replay(*self.save("state"),partial=True)
        self.assertIn("feedback_or_state_drift",result["failures"][0]["reasons"])
        self.data[2]["consumed"][42] = fixture["Q"][42]
        with self.assertRaises(ValueError):
            self.study.replay(*self.save("invalid-feedback"),partial=True)

    def test_wire_and_resources(self):
        j = self.study.jobs[2]
        raw,t = record(j,"p",self.data[2])
        def observe(data):
            return self.study.observation(raw,data,j,"p",AFTER,pins)
        for key,value in (("echo_sha256","c"*64),("reused",1),("width",6),("native_calls",62),
                          ("cursors",list(range(32704,32767))),("limit_per_call",64)):
            alt = deepcopy(t)
            alt["route"][key] = value
            alt["stderr_sha256"] = digest(S["PREFIX"]+encode(alt["route"]))
            with self.subTest(key=key),self.assertRaises(ValueError):
                observe(alt)
        for key,value in (("power_start","Battery Power"),("elapsed_s",4),("swapouts",1),
                          ("before",dict(cpu_idle_pct=[45,68],gpu_busy_pct=16)),("exit_code",1),
                          ("spawn_ns",AFTER),("missed",[0.75]),("samples",[sample(.76),sample(2.6),sample(3.0)])):
            with self.subTest(key=key),self.assertRaises(ValueError):
                observe(dict(t,**{key:value}))

    def test_supervision_without_launch(self):
        src,pin = self.save("jobs",0)
        seen = []
        def fake(c,study,model,cli,j,binary,prev,folder,state):
            i = j["index"]
            self.assertTrue((src/f"{i:02}.attempt.json").exists())
            self.assertEqual((folder/"teacher.json").read_bytes(),encode(fixture["O"][42:42+j["supplied_count"]]))
            seen.append(i)
            return record(j,prev,self.data[i])
        temp = lambda **kw:TemporaryDirectory(dir=self.root,**kw)
        lib = dict(S["lib"],driver=dict(platform=lambda:S["lib"]["classic"]["HOST"]))
        harness = dict(lib=lib,device=dict(capture=fake),builds=lambda *a:pins,TemporaryDirectory=temp,
                       os=SimpleNamespace(getenv=lambda _:"1"),
                       shutil=SimpleNamespace(disk_usage=lambda _:SimpleNamespace(free=20*G)))
        run = S["run"]
        def attempt(i):
            run(self.study,src,pin,i,{"k32":self.root/"fake"},self.root)
        with patch.dict(run.__globals__,**harness),redirect_stdout(StringIO()):
            with self.assertRaises(ValueError):
                attempt(1)
            for i in range(4):
                attempt(i)
            with self.assertRaises(ValueError):
                attempt(3)
        self.assertEqual(seen,list(range(4)))
        self.assertTrue(self.study.replay(src,pin)["complete"])

    def test_spent_process_failure(self):
        src,pin = self.save("aborted",1,True)
        (src/"00.trace.json").write_bytes(encode(dict(index=0,previous=pin,failed_phase="verify",exit_code=0)))
        result = self.study.seal(src,pin,self.root/"receipt",True)
        self.assertEqual(result["attempts"],1)
        self.assertEqual(result["processes"],0)
        self.assertIsNone(result["result"])
        self.assertEqual(result["failures"],[dict(index=0,reasons=["verify"],exit_code=0)])
        (src/"01.attempt.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            self.study.replay(src,pin,True)

    def test_synthetic_swift_transform(self):
        # Public templates only. No real stock tree, stage or compiler.
        src = M["src"]
        swift = src["read"](src["HERE"]/"Matched.swift",src["SWIFT"]).decode()
        text = "final class PromptReader {"+src["CALL"]+"\n}\n"+swift
        app = V["reader"](text,V["sources"](),swift)
        self.assertEqual(app.count("osc_generate("),1)
        self.assertIn("input, 2,",app)
        self.assertIn("for position in 0..<63",app)
        self.assertIn("let offset = position - 42",app)
        self.assertNotIn("encoded.append(10)",app)
        self.assertLess(app.index("audit.snapshot"),app.index("osc_generate("))
        self.assertLess(app.index("osc_generate("),app.index("audit.finish"))
        kit = V["session"]("    package var kvAllocatedBytes: Int\n"+src["SESSION"])
        self.assertIn("observed.count == 64",kit)
        a = "    static let prompts:\n    static let metadata:\n"
        template = a+'guard env["OS_CORE_QUEUE"]\n'+src["ARGS"]+"offline matched-history"+src["LOAD"]+src["RUN"]
        cmd = V["cli"](template,{"a":["b"]})
        self.assertNotIn("--matched-history",cmd)
        self.assertIn('"consumed": result.echoed',cmd)
        self.assertIn("FEEDBACK ",cmd)
        self.assertIn("OS_REQUIRE_POWER",cmd)
        with self.assertRaises(ValueError):
            V["compose"]({},b"{}\n",fixture["PLAN"],src)


if __name__=="__main__":
    unittest.main()
