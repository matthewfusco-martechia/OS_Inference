"""Screen logic and timing checks with synthetic observations. No model invocation."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
D = runpy.run_path(str(HERE/"pairs.py"))
R = runpy.run_path(str(HERE/"receipt.py"))
T = runpy.run_path(str(HERE.parent/"ProjectLiveCheck/check_interactive_test.py"))


def example(n):
    event,_ = T["example"](n,"agent_a","decode","token")
    width = 2048 if n==8192 else 2044
    kept = n-width
    counts = (1092,273,0) if n==8192 else (4368,273,0)
    meta = dict(requested=True,route="packed",schema=1,run="p",n=n,mode="decode",value=4,
                profile=D["PROFILE"]+f"-p7-v1-{n}",fallback="none",modes=["naxlocal64"]*7,jobs=[])
    meta["modes"][3 if n==8192 else 4] = "nax64"
    for i,name in enumerate(("agent_a","agent_b","chat")):
        x = event[name]
        public = kept if i<2 else 0
        prompt = n if i<2 else (128 if n==8192 else 160)
        active = x["active_tokens"]
        chunks = [[width]*(n//width-1)+[width-1],[width-1],[]][i]
        pred = next((q["at_ns"] for q in x.get("polls",[]) if q["layer"]==40),x["first_ns"])-1
        meta["jobs"].append(dict(slot=i,prompt_rows=prompt,reused_rows=x["reused"],
            processed_rows=prompt-x["reused"],prefix_rows=public,chunk_rows=chunks,
            calls=counts[i],tail_calls=273 if counts[i] else 0,active_rows=active,
            active_bytes=active*46080,private_rows=active-public,allocated_bytes=x["allocated_bytes"],
            prediction_ns=pred,first_ns=x["first_ns"],visible_ns=x["visible_ns"]))
    return event,meta


def fake(n):
    commands,arms = D["jobs"](n)
    rows = []
    for cmd,arm in zip(commands,arms):
        _,label,mode,value = cmd
        solo = mode=="alone"
        t = .94 if arm=="packed" else 1.
        rows.append(dict(command=cmd,arm=arm,mode=mode,value=int(value),solo=solo,clean=mode=="decode",
            a_first_s=t,a_visible_s=t+.01,a_prediction_s=t-.02,b_first_s=t/3,b_visible_s=t/3+.005,
            finish_ns=round(t*5e9),intended_ns=200_000_000,calls=int(arm=="packed" and not solo)*1365,
            tokens=7 if solo else 63,jobs=1 if solo else 3,exact=1 if solo else 2,
            sampled_peak_bytes=11<<30,missed_polls=0,swapouts=0,sampled_below_12_gib=True,
            ticket_correct=True,all_visible=True,on_time_service=not solo))
    return rows


class Pairs(unittest.TestCase):
    def test_arms(self):
        for n in D["N"]:
            r,meta = example(n)
            row = D["check_route"](r,meta,"packed")
            self.assertEqual(row["calls"],1365 if n==8192 else 4641)
            self.assertTrue(row["clean"])
            for change in (dict(calls=0),dict(tail_calls=True),dict(prediction_ns=1),
                           dict(prefix_rows=0),dict(chunk_rows=[]),dict(active_bytes=0)):
                invalid = deepcopy(meta)
                invalid["jobs"][0].update(change)
                with self.assertRaises(ValueError):
                    D["check_route"](r,invalid,"packed")
            with self.assertRaises(ValueError):
                D["check_route"](r,meta,"stock")
            with self.assertRaises(ValueError):
                D["check_route"](r,dict(meta,fallback="unsupported_device"),"packed")

    def test_selection(self):
        for n in D["N"]:
            rows = fake(n)
            out = D["outcomes"](n,rows)
            self.assertEqual(out["fresh"]["pairs"],6)
            self.assertAlmostEqual(out["fresh"]["saved_pct"],6)
            self.assertEqual(out["reused"]["pairs"],8)
            self.assertTrue(out["advance"])
            self.assertFalse(D["outcomes"](n,rows[:-1])["advance"])
            for change in (dict(a_first_s=9),dict(intended_ns=4_000_000_000),dict(on_time_service=False),
                           dict(missed_polls=1),dict(sampled_below_12_gib=False),dict(b_first_s=2)):
                bad = deepcopy(rows)
                bad[3].update(change)
                self.assertFalse(D["outcomes"](n,bad)["advance"])
            rows[1],rows[0] = rows[0],rows[1]
            with self.assertRaises(ValueError):
                D["outcomes"](n,rows)

    def test_gap(self):
        event = dict(clock_ns=500_000_000,end_ns=1_500_000_000,mode="decode")
        result = lambda times:R["coverage"](dict(samples=[{"seconds":x} for x in times]),event,2_200_000_000)
        self.assertEqual(result([1.,2.])["in_service_samples"],1)
        with self.assertRaises(ValueError):
            result([2.])
        event["clock_ns"] = 1_200_000_000
        with self.assertRaises(ValueError):
            result([1.,2.])
        event["mode"] = "alone"
        self.assertEqual(result([1.,2.])["in_service_samples"],0)

    def test_hold(self):
        class Driver:
            def system_swaps(self):
                return 4
            def observe(self,pid,start):
                return dict(rows={"mapped file":{}},seconds=time.monotonic()-start)
        cmd = [sys.executable,"-I","-B","-S","-c",
               'import sys;print("event\\nready",flush=True);assert sys.stdin.buffer.read(1)==b"x"']
        t = dict(attempted=0,samples=[],missed=[])
        begin = time.monotonic_ns()
        with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=0) as c:
            ack,lines = R["receive"](c,t,begin,Driver(),4)
        self.assertEqual(lines,[b"event"])
        R["check_held"](t,1,ack)
        with self.assertRaises(ValueError):
            R["check_held"](t,ack+1,ack)
        with self.assertRaises(ValueError):
            R["check_held"](t,1,3500000)


if __name__=="__main__":
    unittest.main()
