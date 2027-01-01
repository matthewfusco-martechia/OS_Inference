from copy import deepcopy
from pathlib import Path
import runpy
import unittest

A = runpy.run_path(str(Path(__file__).with_name("audit.py")))


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.ref = A["evidence"]()

    def reject(self, key, values):
        for k, value in values.items():
            with self.subTest(key=k):
                row = deepcopy(self.data)
                row[key][k] = value
                with self.assertRaises(ValueError):
                    A["audit"](row,self.ref)

    def test_bound_result(self):
        p = A["audit"](self.data,self.ref)
        self.assertFalse(p["prior_accepted"])
        self.assertFalse(p["service_eligible"])
        self.assertFalse(p["timing_credit"])
        self.assertEqual(p["ordered_gap_ticks"], self.data["trial"]["result"]["ordered_gap_ticks"])

    def test_first_refusal(self):
        self.reject("first_registration", dict(delta=[0,0], compiler=0, submitted=True, supervisor=0, wrapper=0))

    def test_mutated_program(self):
        self.reject("build", dict(program="0"*64,host="0"*64,steps=2,guards=8,exits=[0,1]))

    def test_guard_observations(self):
        x = self.data["trial"]
        self.reject("trial", dict(swaps_delta=[1,0],gpu=[0,0,0,16],cpu=[[64,100]]*4,
                    sample_age_ns=x["sample_age_ns"][:-1],sampled_bytes=[12<<30]*len(x["sampled_bytes"]),
                    sampled_peak_bytes=0,reap_ns=x["sample_age_ns"][-1]+1_500_000_001,
                    exit_codes=dict(x["exit_codes"],child=2)))

    def test_clocks(self):
        t = self.data["trial"]
        v = t["cpu_gpu_relative_ticks"]
        for index,new in ((0,0),(8,v[3]),(15,v[14]),(16,v[16]+1),(17,2**64-1)):
            changed = v.copy()
            changed[index] = new
            self.reject("trial", {"cpu_gpu_relative_ticks":changed})

    def test_scope(self):
        x = self.data["trial"]
        self.reject("trial", dict(order=x["order"][::-1],planes_sha256="0"*64,input=[2044,5120],
                    wire_length=1119,libraries=x["libraries"][::-1],guarded_bytes=x["guarded_bytes"]-1,
                    result=dict(x["result"],simultaneous_issue_proven=True)))
        self.reject("claims",dict.fromkeys(self.data["claims"],True))
