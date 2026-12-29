"""Public replay, sign and lane fixtures, and exhaustive small timing predicates."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
import unittest

HERE=Path(__file__).resolve().parent
P=runpy.run_path(str(HERE/"pipeline.py"))
run=P["replay"]


class Cases(unittest.TestCase):
    def test_word_order(self):
        codec=P["load"](P["DECODE"])
        self.assertEqual(P["panel_fixture"](codec),
                         "ac1fb7307499f662a9db604833f540f0bfa31b8036b3ed44733370380dd317ca")
        with self.assertRaisesRegex(ValueError,"affine words"):
            P["panel_fixture"](codec,"nibble")

    def test_live_buffers_and_waits(self):
        # One slot finishes at 12, 24 and 36. Two slots finish at 12, 21 and 30.
        chain=[(2,7,0)]*3
        self.assertEqual(run(chain,2,None,5,1),dict(elapsed=38,producer_stall=9,worker_end=29))
        self.assertEqual(run(chain,2,None,5,2),dict(elapsed=32,producer_stall=3,worker_end=17))
        self.assertEqual(run(chain,2,None,0,2,join=3)["elapsed"],38)
        self.assertEqual(run(chain,2,None,0,2)["elapsed"],29)
        for slots in (0,3):
            with self.assertRaises(ValueError):
                run(chain,2,7,5,slots)
        for bad in [(-1,1,0),(1,0,0),(1,10,11)]:
            with self.assertRaises(ValueError):
                run([bad],1,1,1,1)

    def test_avoid_double_count(self):
        chain=[(10,10,10),(4,10,3)]
        self.assertEqual(run(chain,2,0,0,2)["elapsed"],29)
        self.assertEqual(run(chain,2,5,0,2)["elapsed"],31)
        self.assertEqual(run(chain,2,5,0,2,strict=True)["elapsed"],39)

    def test_duration_inverse(self):
        chain=[(8,7,1),(2,5,0),(7,2,1),(1,8,2)]
        for count in (1,2):
            for q in range(9):
                f=lambda p: run(chain,3,q,p,count)["producer_stall"]==0
                expected=[i for i in range(30) if f(i)]
                self.assertEqual(expected,list(range(P["largest"](29,f)+1)))
        self.assertIsNone(P["largest"](9,lambda t:False))

    def test_clock_and_numeric_tampering(self):
        with self.assertRaises(ValueError):
            P["load"](P["PACK"],b"{}")
        src={k:P["load"](k) for k in P["PINS"] if k.endswith(".jsonl")}
        mutations=[
            lambda f:f[P["FUSE"]][0].update(seed=1),
            lambda f:f[P["PACK"]][0].update(weights_sha256="other"),
            lambda f:f[P["FUSE"]][0]["trials"][4].update(ns=0),
            lambda f:f[P["PACK"]][0]["trials"][0].update(method="transient"),
            lambda f:f[P["OLD"].format(0)][0].update(preexpanded_max_bf16_diff_count=1)]
        for mutate in mutations:
            changed=deepcopy(src)
            mutate(changed)
            with self.assertRaises(ValueError):
                P["bridge"](changed,2048,4)

    def test_reference(self):
        report=P["report"]()
        self.assertEqual(report,json.loads((HERE/"report.json").read_bytes()))
        self.assertFalse(report["dispatch"] or report["trial_recommended"])
        for key,count,hidden in [("8192",156,0),("32704",624,5)]:
            x=report["lengths"][key]
            self.assertEqual(x["consumers"],count)
            self.assertEqual(x["fully_covered"],hidden)
            self.assertLess(max(x["bridge_saved_pct"].values()),0)
            self.assertLess(x["no_prep_sensitivity"]["hot"]["favorable_saved_pct"],3)
            self.assertIsNone(x["gates"]["original60"]["maximum_consumer_ns"])
            self.assertGreater(x["gates"]["original30"]["favorable_tops"],40)
            self.assertEqual(x["bytes"]["cpu_write"],count*(340<<20))
            self.assertEqual(x["bytes"]["gpu_rhs_dense"],32*x["bytes"]["cpu_write"])

if __name__=="__main__":
    unittest.main()
