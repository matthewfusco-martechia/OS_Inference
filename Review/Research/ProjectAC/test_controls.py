"""CPU rejection checks. Replace only the historical busy samples for synthetic tests."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
C = runpy.run_path(str(HERE/"controls.py"))
P = C["plan"]()
FIXTURES = HERE.parents[1]/"docs/prefill/project-cycle/evidence"
V = C["v"]
REFS = V["archive"]()[1]


def entry(name):
    n = name.split("-")[2]
    old = FIXTURES/("epilogue-"+n)/"records"
    key = name.rsplit("-",1)[0]
    row,clock = (json.loads((old/(key+ending)).read_bytes()) for ending in (".json",".clock.json"))
    row["before"] = dict(cpu_idle_pct=[90,86],gpu_busy_pct=11)
    samples = None if name.startswith("audit") else json.loads((old/"memory.json").read_bytes())["traces"][key]
    return dict(clock=clock,row=row,samples=samples,readiness=[dict(cpu_idle_pct=[80,82],gpu_busy_pct=24),
                                                              row["before"]])


class ControlTests(unittest.TestCase):
    def verify(self,k,x,start=(0,0)):
        return C["verify_one"](k,x,P,REFS,start)

    def test_balance(self):
        self.assertEqual(len(set(P["schedule"])),20)
        for n in ("8192","32704"):
            for kind in ("dictionary","logbook"):
                labels = [k.split("-")[1] for k in P["schedule"] if k.startswith(kind) and n in k]
                self.assertEqual(labels[:2],labels[2:][::-1])
                self.assertEqual(set(labels),{"original","current"})

    def test_controls(self):
        for name in P["schedule"]:
            if name.startswith("audit-original"):
                continue
            self.verify(name,entry(name))

    def test_busy_or_impure(self):
        name = "dictionary-current-8192-1"
        for k,v in [("swapouts_pages",1),("reused_tokens",1),("peak_gib",12),("completed",False),
                    ("binary_sha256","a"*64),("correct_positions",0),("ttft_s",0)]:
            e = entry(name)
            e["row"][k]=v
            with self.assertRaises(ValueError):
                self.verify(name,e)
        for i,g in ((0,4),(1,20)):
            e = entry(name)
            e["readiness"][i]["gpu_busy_pct"] = g
            with self.assertRaises(ValueError):
                self.verify(name,e)
        e = entry(name)
        e["row"]["before"] = dict(cpu_idle_pct=[93,90],gpu_busy_pct=0)
        with self.assertRaises(ValueError):
            self.verify(name,e)

    def test_after_stop_is_checked(self):
        name = "dictionary-current-8192-2"
        e = entry(name)
        self.assertLess(len(V["visible"](e["row"]["token_ids"])),63)
        e["row"]["token_ids"][-1] ^= 1
        e["row"]["tokens_sha256"] = V["helpers"]["digest"](e["row"]["token_ids"])
        with self.assertRaises(ValueError):
            self.verify(name,e)

    def test_cache_and_clock(self):
        k = "audit-current-32704-0"
        e = entry(k)
        for key,value in (("cache_sha256","a"*64),("active_bytes",46080)):
            x = deepcopy(e)
            x["row"][key] = value
            with self.assertRaises(ValueError):
                self.verify(k,x)
        end = self.verify(k,e)
        with self.assertRaises(ValueError):
            self.verify(k,e,end)
        e["clock"]["end_power"]="Battery Power"
        with self.assertRaises(ValueError):
            self.verify(k,e)

    def test_registration(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            payload = C["encode"](P)
            pin = C["sha256"](payload).hexdigest()
            path = root/"plan.json"
            path.write_bytes(payload)
            self.assertEqual(C["replay"](root,pin,0),(0,0))
            with self.assertRaises(ValueError):
                C["replay"](root,pin)
            path.write_bytes(payload+b" ")
            with self.assertRaises(ValueError):
                C["replay"](root,pin,0)


if __name__=="__main__":
    unittest.main()
