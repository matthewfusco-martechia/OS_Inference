"""No model, capture, process launch or compiler. Synthetic checker inputs only."""
from copy import deepcopy
from pathlib import Path
import runpy
from types import FunctionType
import unittest

HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE / "study.py"))
S, I, N = M["S"], M["Interrupt"], M["N"]
ARMS = M["ARMS"]
T = runpy.run_path(str(HERE.parent / "ProjectPathCheck/test_veto.py"))
# Replace only the fixture generator's on-disk natural controls with invented
# digests and sequences. The actual checker still validates the full transaction.
def synthetic(_, n):
    return T["fixture"](n,"agent_a","decode","token","one",None)[1]


build = FunctionType(T["example"].__code__,
                     dict(T["example"].__globals__,control=dict(T["control"], references=synthetic)))


def example(arm="cut", trigger=8, arrival="encoding"):
    args = list(build(N,M["PARENT"][arm],trigger,"encoding" if arrival=="final" else arrival))
    args[5] = args[3]["arm"] = arm
    for dec in args[3]["decoders"]:
        for step in dec["veto"]["steps"]:
            drop = "discarded_ns" in step
            step.update(layers=8 if drop and arrival=="encoding" else 40, published=not drop)
            if arm=="cut" and dec["depth"]==1 and not step["resumed"] and step["step"]:
                step["layer8_ns"] = step["encoded_ns"] if step["layers"]==8 else step["attempt_ns"]+5
    return tuple(args)


def panel():
    rows = []
    for command,arm in zip(*I.schedule(N,"screen"),strict=True):
        value = int(command[3])
        r = I.verify(*example(arm,value))
        # Policy-only fixtures. Absolute nanoseconds here are invented.
        wait = (50 if arm=="old" else 10)*10**6 if value else 0
        r.update(command=command,arm=arm,queue_ns=wait,intended_ns=wait+230_000_000,
                 submit_ns=wait+230_000_000,finish_ns=60_000_000_000,background_ns=60_100_000_000,
                 missed_polls=0,swapouts=0,sampled_peak_bytes=10**10,sampled_below_12_gib=True)
        rows.append(r)
    return rows,dict(n=N,profile="screen")


class InterruptTests(unittest.TestCase):
    def test_isolated_paired_launcher(self):
        script=runpy.run_path(str(HERE/"pair.py"))["render"]()
        self.assertEqual(M["digest"](script),"6a596096c1e5014c428fcea459a659f65bfffc7b33db7aaa4513317c51bfec0d")
        self.assertIn(b'generation-interrupt) script="Research/ProjectGenerationInterrupt/study.py"',script)
        self.assertIn(b'oscilla-heavy-inference.lock',script)
        self.assertIn(b'for index in "$idx" "$((idx+1))"',script)
        with self.assertRaises(ValueError):
            runpy.run_path(str(HERE/"pair.py"))["render"](HERE/"stage.py")

    def test_in_memory_source(self):
        base = HERE.parents[2]/"project-sender-fault"
        if not base.is_dir():
            self.skipTest("optional external parent absent")
        parent = S["inventory"](base)
        raw = S["transform"](parent)
        self.assertEqual(S["tree"](raw), S["SOURCE"])
        self.assertEqual(S["tree"](parent), S["BASE"])
        self.assertEqual(S["stage"](base), S["SOURCE"])
        self.assertEqual({x for x in raw if raw[x]!=parent[x]}, {
            S["BUILD"],S["CORE"]+"BeforeCommit.hpp",S["CORE"]+"Engine.cpp",
            S["CORE"]+"Metal/MetalBackend.mm",S["HOST"]+"WarmRing.h",
            S["HOST"]+"VetoControl.swift",S["HOST"]+"WarmControl.swift"})
        code = raw[S["CORE"]+"Metal/MetalBackend.mm"].decode().split(
                    "bool MetalBackend::submitGuarded(",1)[1]
        branch = code.index("if (check->interrupt(")
        early = code[branch:code.index("return false;",branch)]
        self.assertIn("[enc endEncoding];",early)
        self.assertIn("MTLCommandBufferStatusNotEnqueued",early)
        self.assertIn("!active",early)
        self.assertIn("i == 7 && check && check->hint && step",code)
        self.assertIn("auto *p = check ? &draft : slot;",code)
        self.assertNotIn("setBytes",code)
        self.assertNotIn(" enqueue]",code)
        self.assertEqual(code.count(".contents"),1)
        seq = ("if (check->interrupt(","if (check->discard(","*slot = draft;",
               "check->record.published = 1;","commands[s] = cb;","[cb commit];")
        self.assertTrue(all(code.count(k)==1 for k in seq))
        self.assertEqual(list(map(code.index,seq)),sorted(map(code.index,seq)))
        with self.assertRaises(ValueError):
            S["transform"](dict(parent, **{S["BUILD"]: b""}))

    def test_arrivals(self):
        for arm in ARMS:
            self.assertEqual(I.verify(*example(arm,0))["layer8_checks"],0)
            for k in (8,16):
                for when in ("early","encoding","final","late"):
                    args = example(arm,k,when)
                    original = deepcopy(args[3])
                    r = I.verify(*args)
                    self.assertEqual(args[3],original)
                    dropped = arm=="cut" and when in ("encoding","final")
                    self.assertEqual(r["published_slots"],r["committed"])
                    self.assertEqual(r["discarded_after_layers"],
                                     (8 if when=="encoding" else 40) if dropped else None)
                    self.assertEqual(r["detected_ordinal"],k if dropped or when=="early" else k+1)
                    self.assertTrue(r["native_resumed"] and r["ticket_correct"])
                    self.assertFalse(r["task_exact"]["agent_a"])
                    self.assertTrue(r["task_exact"]["agent_b"])
        for key,value in (("layer8_ns",None),("layer8_ns",True),("published",True),
                          ("layers",40),("layers",8.0),("rechecked",False),("committed_ns",1)):
            args = example()
            args[3]["decoders"][0]["veto"]["steps"][7][key] = value
            with self.subTest(key=key),self.assertRaises(ValueError):
                I.verify(*args)

    def test_invalid_resume_or_receipt(self):
        for mutation in ("private","owner","cache","stale","cancel","grant","mask","late","cross","step"):
            args = example()
            e,a = args[2],args[3]["decoders"][0]["veto"]["steps"]
            if mutation=="private": e["chat"]["reused"]=30660
            if mutation=="owner": e["owner_denied"]=False
            if mutation=="cache": e["agent_b"]["cache_sha256"]="b"*64
            if mutation=="stale": e["chat"]["admission"]["paused"]=0
            if mutation=="cancel": e["chat"]["status"]="cancelled"
            if mutation=="grant": e["agent_a"]["native_resume_ns"]=e["chat"]["end_ns"]-10
            if mutation=="mask": del a[2]["layer8_ns"]
            if mutation=="late": a[7]["encoded_ns"]=a[7]["layer8_ns"]=e["agent_a"]["drained_ns"]+1
            if mutation=="cross": a[8]["layer8_ns"]=a[8]["encoded_ns"]
            if mutation=="step": a[8]["step"]=1
            with self.subTest(key=mutation),self.assertRaises(ValueError):
                I.verify(*args)

    def test_registration_and_gates(self):
        with self.assertRaises(ValueError):
            I.schedule(8192,"screen")
        with self.assertRaises(ValueError):
            I.options("recheck")
        self.assertEqual(len(I.files()["stage"]),64)
        rows,p = panel()
        out = I.outcome(rows,p)
        self.assertTrue(out["advance"])
        self.assertEqual(out["early_win_blocks"],[0,1,2,3])
        self.assertFalse(out["release_qualified"] or out["paired_p95_established"])
        self.assertFalse(I.outcome(rows[:-1],p)["advance"])
        with self.assertRaises(ValueError):
            I.outcome(rows[::-1],p)
        for key,value in [(k,10**17) for k in (*M["V"]["PEAKS"],"background_ns","finish_ns")] + [
                ("swapouts",1),("missed_polls",1),("sampled_below_12_gib",False),
                ("queue_ns",20_000_001),("on_time_service",False),("ticket_correct",False)]:
            changed = deepcopy(rows)
            changed[3][key] = value
            with self.subTest(key=key):
                self.assertFalse(I.outcome(changed,p)["advance"])
        rows[1]["sampled_peak_bytes"] += 1
        self.assertFalse(I.outcome(rows,p)["advance"])
        rows[1]["sampled_peak_bytes"] -= 1
        for r in rows:
            if r["arm"]=="cut" and r["mode"]=="decode":
                r["discarded_after_layers"]=40
        self.assertFalse(I.outcome(rows,p)["advance"])


if __name__=="__main__":
    unittest.main()
