"""Synthetic CPU checks. No child, checkpoint, compiler, lock or device."""
import copy
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
T=runpy.run_path(str(HERE/"pilot.py"))
A,R,W=T["A"],T["R"],T["W"]
JOBS=A["JOBS"]
BUILD=dict(stage=R["STAGE"],inputs=R["S"]["INPUTS_PIN"],binary="f"*64,
           objects={k:str(i+1)*64 for i,k in enumerate(R["OBJECTS"])})
DOC=A["plan"](BUILD)
put,enc,sha=A["put"],A["enc"],A["sha"]
PIN=sha(enc(DOC))
BASE=json.loads((W["parent"]()[1]/"data/rows.jsonl").read_bytes().splitlines()[0])["result"]
ROOTS=["1"*64,"2"*64]
NS,GB=10**9,1<<30
SOURCE=None


def boundary(s):
    return dict(monotonic_ns=(100+s)*NS,unix_ns=(10**9+s)*NS,swapouts_pages=2,power="AC Power")


def sample(sec):
    def group(b):
        return dict(dirty_bytes=b,swapped_or_compressed_bytes=0,clean_bytes=0,
                    reclaimable_bytes=0,resident_bytes=b,wired_bytes=GB)
    return dict(seconds=sec,rows={"TOTAL":group(10*GB),"mapped file":group(GB)})


def event(job,previous):
    result=copy.deepcopy(BASE)
    start=32*job["index"]+2
    launch=(start+1000)*NS
    for warm,turn in enumerate((result,result["warm"])):
        short=job["on"] if warm else job["challenge"]
        stamps=turn["phase"]["elapsed_ns"]
        stop=stamps["native_return"]-80_000_000
        if short and warm:
            stamps["native_return"]-=60_000_000
        end=stamps["native_return"]+2_000_000
        receipt=dict(challenge=int(not warm and short),requested=int(job["on"]),eligible=warm,
                     initial=1 if short else 2,submitted=2-int(short) if warm else 5,
                     waited=1 if warm else 4,active=16415 if warm else 16388,
                     start_offset_ns=27*NS if warm else 0,api_return_ns=end,stop_ns=stop,
                     stop_id=151645,active_sha256=ROOTS[warm] if job["audit"] else "")
        if warm:
            receipt.update(post_roots=ROOTS.copy(),post_begin_ns=end+1000,post_end_ns=end+450_000_000,
                           entry_mono_ns=launch+NS//2,post_mono_ns=launch+NS//2+27*NS+end+450_000_000)
        turn["window"]=receipt
    trace=dict(command=A["COMMAND"],binary_sha256=BUILD["binary"],attempted=28,missed=[],swapouts=0,
               power_start="AC Power",power_end="AC Power",elapsed_s=29.,wall_s=29.,sampled_peak_bytes=10*GB,
               samples=[sample(i) for i in range(1,29)])
    return dict(job=job,previous=previous,binary=BUILD["binary"],start=boundary(start-1),end=boundary(start+30),
                before=dict(cpu_idle_pct=[70,68],gpu_busy_pct=15),spawn_ns=(100+start)*NS,
                reaped_ns=(100+start+29)*NS,launch_mono_ns=launch,reap_mono_ns=launch+29*NS,trace=trace,
                peak_rss=4*GB,resident=[5*GB,6*GB],exit=0,result=result)


def record(folder, count=15, change=None):
    put(folder/"plan.json",DOC)
    put(folder/"started.json",boundary(0))
    prev=sha(enc(boundary(0)))
    for job in JOBS[:count]:
        row=event(job,prev)
        if change:
            change(row)
        put(folder/("%02d.json"%job["index"]),row)
        prev=sha(enc(row))
    if count==15:
        put(folder/"closed.json",dict(pin=PIN,previous=prev,end=boundary(500)))
    return prev


def validate(row):
    return A["validate"](row,JOBS[4],DOC,boundary(0),"previous",0,[ROOTS,[151645,151645]])


class Tests(unittest.TestCase):
    def tmp(self):
        x=tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(x.cleanup)
        return Path(x.name)

    def test_sealed_schedule_and_detached_cost(self):
        folder=self.tmp()
        record(folder)
        summary,_=A["review"](folder,PIN)
        self.assertEqual((summary["verified"],summary["api_wins"],summary["correct_stops"]),(15,6,30))
        self.assertEqual(summary["visible_misses_by_arm"],[6,6])
        self.assertTrue(summary["service_signal"])
        self.assertEqual(summary["timed_mean_ms"]["stock"]["api"],842.795)
        self.assertEqual(summary["timed_mean_ms"]["one_initial"]["api"],782.795)
        self.assertEqual(summary["timed_mean_ms"]["one_initial"]["stop"],760.795)
        self.assertEqual(summary["timed_mean_ms"]["stock"]["post_stop"],80)
        self.assertFalse(summary["original_gate_pass"] or summary["release_eligible"])
        warm=summary["attempts"][4]
        self.assertEqual(warm["hash_ns"],449_999_000)
        self.assertEqual(warm["times"][1]["post_stop_ns"],20_000_000)
        self.assertEqual(warm["launch_to_entry_ns"]+warm["post_end_ns"]+warm["post_to_reap_ns"],warm["child_ns"])
        self.assertEqual(summary,A["review"](folder,PIN,summary["evidence_sha256"])[0])
        for a,b in (("a"*64,None),(PIN,"0"*64)):
            with self.assertRaises(ValueError):
                A["review"](folder,a,b)
        (folder/"extra").write_bytes(b"")
        with self.assertRaises(ValueError):
            A["review"](folder,PIN)

    def test_integrity_auth_and_pressure(self):
        row=event(JOBS[4],"previous")
        validate(row)
        for key,value in (("result.warm.token_ids",[0]),("result.tokens_sha256","0"*64),
                          ("result.warm.reused_tokens",16387),("result.window.requested",0),
                          ("result.warm.window.initial",2),("result.warm.window.stop_id",151643),
                          ("result.warm.window.post_roots",["1"*64,"e"*64]),
                          ("result.warm.window.active_sha256","e"*64),
                          ("result.warm.window.post_begin_ns",1),("result.warm.window.entry_mono_ns",44),
                          ("result.warm.window.api_return_ns",42),("result.warm.window.active",16416),
                          ("result.warm.window.submitted",2),("result.window.stop_ns",1),
                          ("result.warm.window.stop_ns",100),("result.window.challenge",1),
                          ("result.warm.phase.planes",81),("resident",[2*GB,12*GB]),
                          ("reaped_ns",100),("reap_mono_ns",100),("trace.missed",[1]),
                          ("trace.sampled_peak_bytes",12*GB),("trace.wall_s",29.2),
                          ("before.gpu_busy_pct",16),("before.cpu_idle_pct",[70,64]),
                          ("end.swapouts_pages",3),("start.power","Battery Power"),
                          ("binary","0"*64),("exit",1),("previous","unrelated")):
            with self.subTest(field=key):
                edited=copy.deepcopy(row)
                p=key.split(".")
                item=edited
                for name in p[:-1]:
                    item=item[name]
                item[p[-1]]=value
                with self.assertRaises(ValueError):
                    validate(edited)
        row["trace"]["samples"].pop(6)
        row["trace"]["attempted"]-=1
        with self.assertRaises(ValueError):
            validate(row)

    def test_untimed_refill_is_a_required_case(self):
        row=event(JOBS[2],"prev")
        self.assertIsNone(A["answers"](row["result"],JOBS[2])[1])
        row["result"]["window"]["initial"]=2
        with self.assertRaises(ValueError):
            A["answers"](row["result"],JOBS[2])

    def test_no_admission_from_interruption(self):
        d=self.tmp()
        prev=record(d,3)
        with self.assertRaises(ValueError):
            A["review"](d,PIN)
        self.assertFalse(A["review"](d,PIN,partial=True)[0]["complete"])
        put(d/"failure.json",dict(pin=PIN,index=3,phase="sampling",previous=prev,exit=1,peak=GB,sample_count=1))
        r=A["review"](d,PIN,partial=True)[0]
        self.assertEqual(r["failure"]["phase"],"sampling")
        self.assertNotIn("service_signal",r)
        self.assertEqual(r["verified"],3)

    def test_early_answer_mismatch_stops_before_timings(self):
        d=self.tmp()
        root=d/"trial"
        root.mkdir()
        put(root/"plan.json",DOC)
        seen=[]
        def mocked(*args):
            job,prev=args[2],args[5]
            seen.append(job["index"])
            row=event(job,prev)
            if job["index"]==1:
                row["result"]["warm"]["window"].update(active_sha256="3"*64,
                    post_roots=["1"*64,"3"*64])
            return row
        def exercise():
            return T["collect"](d,PIN,d)
        with patch.dict(T["collect"].__globals__,dict(guard=lambda *_:boundary(0),stable=lambda *_:None,
                           identities=lambda *_:[],event=mocked)),patch.object(T["signal"],"signal"), \
                patch.object(T["signal"],"setitimer"),patch("builtins.print"):
            with self.assertRaises(ValueError):
                exercise()
            with self.assertRaises(ValueError):
                exercise()
        self.assertEqual(seen,[0,1])
        self.assertEqual(A["review"](root,PIN,partial=True)[0]["failure"]["phase"],"state")

    def test_mocked_full_supervisor_and_spent_registration(self):
        d=self.tmp()
        root=d/"trial"
        root.mkdir()
        put(root/"plan.json",DOC)
        guards=iter([boundary(0),boundary(500),boundary(510)])
        indices=[]
        def mocked(*args):
            indices.append(args[2]["index"])
            return event(args[2],args[5])
        with patch.dict(T["collect"].__globals__,dict(guard=lambda *_:next(guards),
                        stable=lambda *_:None,identities=lambda *_:[],event=mocked)), \
                patch.object(T["signal"],"signal"),patch.object(T["signal"],"setitimer"), \
                patch("builtins.print"):
            result=T["collect"](d,PIN,d)
            with self.assertRaises(ValueError):
                T["collect"](d,PIN,d)
        self.assertEqual(indices,list(range(15)))
        self.assertEqual(result,A["review"](root,PIN,result["evidence_sha256"])[0])

    def test_monitor_with_mocked_wait_and_sample_cap(self):
        class Stub:
            pid=7
            returncode=None
        state=dict(peak=0,sample_count=0)
        huge=sample(1)
        huge["rows"]["TOTAL"]["wired_bytes"]=12*GB
        # No real wait, clock, meter, child or signal.
        with patch.object(T["os"],"wait4",return_value=(0,0,None)), \
                patch.object(T["time"],"monotonic_ns",return_value=101*NS), \
                patch.object(T["POWER"],"powered",return_value=True), \
                patch.object(T["C"],"boundary",return_value=boundary(1)), \
                patch.dict(T["driver"],observe=lambda *_:huge):
            with self.assertRaisesRegex(ValueError,"sampled peak"):
                T["observe"](Stub(),100*NS,0,state,boundary(0))
        self.assertEqual(state,dict(peak=12*GB,sample_count=1))

    def test_replay_rejects_changed_plan_and_chain(self):
        d=self.tmp()
        record(d,4)
        edit=copy.deepcopy(DOC)
        edit["jobs"][0]["on"]=True
        (d/"plan.json").write_bytes(enc(edit))
        with self.assertRaises(ValueError):
            A["review"](d,sha(enc(edit)),partial=True)
        (d/"plan.json").write_bytes(enc(DOC))
        (d/"01.json").write_bytes((d/"00.json").read_bytes())
        with self.assertRaises(ValueError):
            A["review"](d,PIN,partial=True)

    def test_private_output_allowlist(self):
        raw={}
        for warm,place in ((False,raw),(True,raw.setdefault("follow_up",{}))):
            place.update(engine="oscilla-cpp-metal",prefill="mlx",kv_bits=16,kv_allocated_bytes=1,
                         prompt_ids=[1]*(16414 if warm else 16384),token_ids=[1]*(1 if warm else 4),
                         reused_tokens=0,text="private",ttft_s=.1,first_text_s=.1,decode_tps=0,
                         phys_footprint_peak_bytes=1,resident_bytes=2,phase={},memory={},window={})
        redacted=T["sanitize"](raw)[0]
        self.assertNotIn("text",redacted)
        self.assertNotIn("prompt_ids",redacted["warm"])
        raw["another_path"]="never retain"
        with self.assertRaises(ValueError):
            T["sanitize"](raw)

    def test_no_benefit_without_both_orders(self):
        d=self.tmp()
        def change(row):
            if row["job"]["index"]==4:
                row["result"]["warm"]["window"]["stop_ns"]+=1
        record(d,change=change)
        outcome=A["review"](d,PIN)[0]
        self.assertFalse(outcome["service_signal"])
        self.assertEqual(outcome["api_wins"],6)

    def test_source(self):
        if SOURCE is None:
            self.skipTest("add --source for public overlay")
        files=R["stage"](SOURCE)
        self.assertEqual(W["inventory"](files),R["STAGE"])
        self.assertNotIn("OscillaEngine.o",R["RELEASE"])
        self.assertNotIn("OscillaSessionKit.o",R["RELEASE"])
        self.assertIn(b'enabled("OS_TURN_PARENT_CHECK") && enabled("OS_TURN_AUDIT")',files["src/Engine.cpp"])
        self.assertIn(b"narrow && i == 0 ? 1u : 2u",files["src/Engine.cpp"])
        self.assertIn(b"UnsafeRawPointer(p) == src",files["PromptReader.swift"])
        self.assertIn(b"activeDigests(tensors, buffers, pitch, [reused, active])",files["PromptReader.swift"])
        cmd=files["Command.swift"]
        self.assertLess(cmd.index(b"let returned ="),cmd.index(b"try readPost()"))
        self.assertLess(cmd.index(b"try readPost()"),cmd.index(b"let memory ="))


if __name__=="__main__":
    if "--source" in sys.argv:
        i=sys.argv.index("--source")
        SOURCE=Path(sys.argv[i+1])
        del sys.argv[i:i+2]
    unittest.main()
