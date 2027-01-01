from copy import deepcopy
from pathlib import Path
import runpy
import unittest

m = runpy.run_path(str(Path(__file__).with_name("audit.py")))


class Events(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d, cls.native = m["evidence"]()

    def reject(self,*keys,value):
        obj = copy = deepcopy(self.d)
        for k in keys[:-1]:
            obj = obj[k]
        obj[keys[-1]] = value
        with self.assertRaises(ValueError):
            m["audit"](copy,self.native)

    def test_rejection(self):
        r = m["audit"](self.d,self.native)
        self.assertEqual((r["signed_ticks"],r["digest_matches"]),(-1375,344))
        self.assertFalse(r["timing"] or r["advance"])

    def test_no_relaxation(self):
        edge = m["first_edge"]
        self.assertEqual(edge([[0,50],[49,60]]),-1)
        for case in ([[0,50],[50,60]],[[0,50],[51,60]],[[False,50],[49,60]],
                     [[5,5],[4,6]],[[0,50],[49,49]],[[0,1]]):
            with self.assertRaises(ValueError):
                edge(case)
        self.reject("trial","gap_ticks",value=-1250)
        self.reject("trial","relative_ticks",value=[[0,415000],[413750,13836583]])
        self.reject("trial","first_edge",value=["pre_norm","k"])

    def test_ledger(self):
        for i in range(86):
            self.reject("trial","reference",i,value="e"*64)
        self.reject("trial","header",value="f"*64)
        self.reject("trial","returned_matches",value=343)
        self.reject("trial","reference",value=self.d["trial"]["reference"][:-1])

    def test_order(self):
        for i in range(4):
            for k,bad in (("path","other"),("order",5),("ledger_sha","e"*64),("side_bytes",0),
                          ("dispatches",67),("waits_signals",[30,30,12,11]),("commitments",[])):
                self.reject("trial","windows",i,k,value=bad)
        self.reject("trial","windows",value=self.d["trial"]["windows"][1:])
        self.reject("trial","wire_bytes",value=10924)

    def test_no_promotion(self):
        for key in self.d["claims"]:
            self.reject("claims",key,value=True)
        self.reject("decision",value="pass")
        self.reject("trial","events",value=self.d["trial"]["events"]+["E"])
        self.reject("trial","full_swap_coverage",value=True)
        for key in ("supervisor","wrapper","acceptance","child"):
            self.reject("exits",key,value=0)
        self.reject("exits","contained",value=False)
        self.reject("exits","diagnostic",value=False)

    def test_controls(self):
        self.reject("setup","commands",value=True)
        self.reject("setup","libraries",2,value="f"*64)
        self.reject("setup","program",value=m["S"]["BUILD"])
        self.reject("trial","samples",0,value=12<<30)
        self.reject("trial","ages_ns",1,value=2900000000)
        self.reject("trial","sampled_high",value=0)
        self.reject("trial","load_through_last_check","cpu",3,0,value=64)
        self.reject("trial","load_through_last_check","gpu",0,value=16)
        self.reject("trial","stable_ns",value=299000000000)
