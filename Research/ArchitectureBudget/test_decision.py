"""Standard library only. Public summaries and small synthetic counterexamples."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import runpy
import struct
import unittest
from unittest.mock import patch


D = runpy.run_path(str(Path(__file__).with_name("decision.py")))
ROOT, REPORT, AC = D["ROOT"], D["REPORT"], D["AC"]
REPORT_PIN = "fa9e739e62d5afb91de0d64370bbc1d65193cb7242eaea453d727919ceb8840d"


def partitions(n):
    for mask in range(1 << (n-1)):
        ends = [0]+[k for k in range(1,n) if mask & (1 << (k-1))]+[n]
        yield tuple(b-a for a,b in zip(ends,ends[1:]))


class Boundaries(unittest.TestCase):
    def test_every_small_partition(self):
        for seq in partitions(6):
            def old(parts):
                labels=[i for i,z in enumerate(parts) for _ in range(z)]
                return {(q,k) for q in range(6) for k in range(q+1) if labels[q]!=labels[k]}
            for new in partitions(6):
                a,b=old(seq),old(new)
                self.assertEqual(D["seam_cost"](seq,new),(len(a-b),len(b-a)))
        for bad in ([], [3,4], [3,0,3], [3,-1,4], [True,5], [2.,4]):
            with self.assertRaises(ValueError):
                D["seam_cost"]((6,),bad)

    def test_equal_logits_do_not_fix_value_precision(self):
        # Two keys, equal scores 0. An affine group with endpoints 0 and 15,
        # unit step and nearest quantization maps a 1.25 value to 1.0.
        # The second V word is 0 and both weights are exactly one half.
        def bf16(value):
            raw=struct.pack(">f",value)
            self.assertEqual(raw[2:],b"\0\0")
            return raw[:2].hex()
        self.assertEqual(D["seam_cost"]((2,),(1,1)),(0,1))
        self.assertEqual((bf16(1.25/2),bf16(1/2)),("3f20","3f00"))

    def test_no_new_seams_or_projection_tails(self):
        for n,half,merge,whole in [(8192,6289920,8386560,25159680),
                                    (32704,25065984,33421444,501321660)]:
            g = D["geometry"](n)
            self.assertEqual((g["changed_at_512"],g["changed_merging_neighbors"],
                              g["changed_merging_all"]),(half,merge,whole))
            sizes = g["chunks"]
            self.assertEqual(sum(sizes)+1,n)
            self.assertEqual(sizes[-1],sizes[0]-1)
            for w in (1,2,4,len(sizes)):
                # Rebuild one layer in actual issue order. F from the previous
                # chunk can be consumed only after its full attention joined.
                jobs = iter(D["waves"](n,w))
                done = []
                for j,m in enumerate(sizes):
                    if j%w==0:
                        continue
                    covered=[]
                    for role in range(3):
                        i,r,lo,end,a,p = next(jobs)
                        self.assertEqual((i,r),(j,role))
                        self.assertEqual(lo%64,0)
                        covered.extend(range(lo,end))
                        pairs=sum(sum(sizes[:j])+q+1 for q in range(lo,end))
                        self.assertEqual(a,4*39*40*128*pairs)
                        self.assertEqual(p,D["POST"][r]*39*sizes[0])
                    self.assertEqual(covered,list(range(m)))
                    done.append(j-1)
                self.assertIsNone(next(jobs,None))
                self.assertEqual(done,[i for i in range(len(sizes)) if (i+1)%w])
        for n,w in ((8193,2),(8192.,4),(32704,3),(8192,True)):
            with self.assertRaises(ValueError):
                list(D["waves"](n,w))


class Estimates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = D["load"](ROOT)

    def test_inverse_of_each_independent_join(self):
        # Include ties, exactly attainable deadlines and impossible cases.
        for specs in product(((1,3),(5,2),(4,11),(1,1)),repeat=3):
            for deadline in range(1,20):
                r=D["required_rate"](specs,deadline)
                if deadline<sum(x for x,_ in specs):
                    self.assertIsNone(r)
                    continue
                cost=lambda rate:sum(max(f,w/rate) for f,w in specs)
                self.assertEqual(cost(r),deadline)
                self.assertGreater(cost(r*F(99999,100000)),deadline)
        for tasks in ([],[(0,1)],[(True,4)],[(2,-3)]):
            with self.assertRaises(ValueError):
                D["required_rate"](tasks,2)

    def test_conservation_and_thresholds(self):
        for n in D["WIDTH"]:
            z=D["service"](self.data,n)
            y=D["analyze"](z)
            arithmetic=self.data[REPORT.format("ArithmeticRates")]["lengths"][str(n)]
            self.assertLess(abs(y["conditional"]["single_resource_helper_s_free_remainder"]-
                                arithmetic["cumulative_s"]),F(1,10**9))
            self.assertGreater(y["conditional"]["targets"]["original60"]["helper_service_cut_pct_charged"],50)
            self.assertFalse(y["observed"]["ac"]["current"]["correct_wrong_capped"]==(4,0,0))
            self.assertEqual(y["logical"]["causal_pairs"],n*(n-1)//2)
            for model in y["conditional"]["windows"].values():
                for key in z["cases"]:
                    f=model[key]
                    self.assertLessEqual(f["independent_saved_s"],z["cases"][key][0])
                    self.assertLessEqual(f["hot_proxy_saved_s"],f["independent_saved_s"])
                    self.assertEqual(f["fixed_if_selected_free_s"]+f["selected_s"],z["c"])
                    self.assertIsNone(f["goals"]["original60"]["shared_rate_tops"])
                    self.assertGreater(f["independent_floor_s"],z["o"]*F(2,5))
            four=y["conditional"]["windows"]["4"]["lower"]
            self.assertLess(four["prior_dual_rate_proxy_saving_pct"],0)
            self.assertGreater(four["hot_proxy_saving_pct"],3)
            self.assertEqual(four["stressed_hot_proxy_saving_pct"]<3,n==8192)
            self.assertEqual(four["goals"]["original30"]["shared_rate_tops"] is None,n==8192)
            self.assertEqual(four["mixed_grids"],351 if n==8192 else 1404)
            minimum=y["conditional"]["targets"]["original60"]["pooled_tops_at_charged_remainder"]
            self.assertTrue(65<minimum<66)

    def test_byte_and_semantic_tampering(self):
        real=Path.read_bytes
        def wrong(p):
            return real(p)+(b" " if p==ROOT/REPORT.format("HistoryBudget") else b"")
        with patch.object(Path,"read_bytes",wrong), self.assertRaisesRegex(ValueError,"digest"):
            D["load"](ROOT)
        for name in ("id","time","overlap","operator","scope","missing","quality","history"):
            v=deepcopy(self.data)
            ctrl=v[AC]["lengths"]["8192"]
            table=v[D["ENDS"]]
            if name=="id": v[AC]["timed_predictions"]-=1
            if name=="time": ctrl["mean_s"]["current"]-=2
            if name=="overlap":
                p=v[REPORT.format("Amdahl")]["lengths"]["8192"]["profile"]
                p["groups"]["combined"]["interval_s"][0]=p["ac_profile_s"]
            if name=="operator": v[D["PROFILE"].format(8192)]["stages"]["gateUp"]["count"]-=1
            if name=="scope": v[REPORT.format("RequestSchedule")]["dispatch"]=True
            if name=="missing": ctrl["per_document_s"]["current"].popitem()
            if name=="quality": v[D["ENDS"]]=table.replace("| 30/32 |","| 32/32 |")
            if name=="history":
                v[REPORT.format("HistoryBudget")]["lengths"]["8192"]["logical_counts"]["useful_history_pairs"]-=1
            with self.subTest(name=name),self.assertRaises(ValueError):
                D["service"](v,8192)

    def test_stable_summary(self):
        report=D["report"]()
        raw=json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n"
        self.assertEqual(sha256(raw.encode()).hexdigest(),REPORT_PIN)
        self.assertEqual(report["observed_sme_mismatches"],448)
        self.assertFalse(report["dispatch"] or report["measured_candidate"] or report["release"])


if __name__=="__main__":
    unittest.main()
