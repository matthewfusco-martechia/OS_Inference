"""Synthetic checks of both physical sizes, including late tickets, missed callbacks and trace replay."""
from copy import deepcopy
from pathlib import Path
import runpy
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE/"interactive.py"))
T = runpy.run_path(str(HERE/"check_interactive_test.py"))
S = M["S"]
FIX = (("alone","alone","direct"),("agent_a","prefill","deadline"),
       ("agent_a","prompt_ready","deadline"),("agent_a","decode","token"),
       ("agent_a","terminal","token"),("agent_b","prefill","missed"),
       ("agent_b","decode","deadline"),("agent_b","terminal","deadline"),
       ("before_b","deferred","deadline"),("after_b","deferred","missed"))


class Sender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = S["context"](M["ROOT"],TOKENIZER)
        cls.plans = {n:M["plan"](cls.ctx,"1"*64,n,"pilot") for n in M["W"]["N"]}

    def test_sender(self):
        for n,p in self.plans.items():
            for entry in FIX:
                row,refs = T["example"](n,*entry)
                cmd = ["interactive","p",row["mode"],str(row["value"])]
                out = M["one"](self.ctx,dict(p,controls=refs),row,cmd)
                self.assertEqual(out["phase"],entry[1])
                self.assertEqual(out["on_time_service"],entry[0]=="agent_a" and entry[1]!="terminal")
                self.assertGreaterEqual(out["intended_ns"],out["submit_ns"])
                self.assertEqual(out["tokens"],7 if entry[0]=="alone" else 63 if n==8192 else 56)
                self.assertEqual(out["exact"],1 if entry[0]=="alone" else 3 if n==8192 else 2)

    def test_anchor(self):
        V = runpy.run_path(str(HERE/"check_interactive.py"))
        for n,p in self.plans.items():
            parent = M["ROOT"]/f"docs/prefill/project-cycle/evidence/stop-{n}"
            orig = V["references"](parent,n)
            for ref,other in zip(p["controls"],orig,strict=True):
                self.assertEqual(ref,{k:other[k] for k in ref})
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                raw = M["encode"](p)
                (root/"plan.json").write_bytes(raw)
                self.assertEqual(M["validate"](self.ctx,root,M["digest"](raw))["n"],n)
                for key,value in (("n",20),("checker","c"*64),("ack",False),("paired_p95_ceiling",2.0)):
                    bad = M["encode"](dict(p,**{key:value}))
                    (root/"plan.json").write_bytes(bad)
                    with self.assertRaises(ValueError):
                        M["validate"](self.ctx,root,M["digest"](bad))

    def test_clocks(self):
        p = self.plans[8192]
        row,refs = T["example"](8192,*FIX[0])
        cmd = p["commands"][0]
        row["run"] = cmd[1]
        counter = dict(resident_bytes=1000,dirty_bytes=650,swapped_or_compressed_bytes=50,
                       reclaimable_bytes=0,clean_bytes=400,wired_bytes=1050)
        obs = dict(rows={"mapped file":counter,"TOTAL":counter},seconds=1.0)
        trace = dict(command=cmd,binary_sha256=p["binary"],power_start="AC Power",power_end="AC Power",
                     attempted=1,samples=[obs],missed=[],swapouts=0,sampled_peak_bytes=1050,elapsed_s=2.,wall_s=2.)
        item = dict(trace=trace,started_ns=1000,ended_ns=2_000_001_000,elapsed_ns=2_000_000_000,
                    ack_ns=1_600_000_000,swap_before=15,swap_after=15,pin="a"*64,index=0,events=[row])
        review = lambda x:M["summarize"](self.ctx,dict(p,controls=refs),"a"*64,[x])
        self.assertEqual(review(item)["summary"]["exact_direct"],1)
        for change in (dict(index=1),dict(swap_after=16),dict(ack_ns=1000),dict(ended_ns=10**10)):
            with self.assertRaises(ValueError):
                review(dict(item,**change))
        changed = deepcopy(item)
        changed["events"][0]["chat"]["ids"].pop()
        with self.assertRaises(ValueError):
            review(changed)


if __name__=="__main__":
    TOKENIZER = Path(sys.argv.pop(1))
    unittest.main()
