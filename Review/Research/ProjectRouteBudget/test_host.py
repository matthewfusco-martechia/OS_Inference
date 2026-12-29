"""Includes one build of the existing portable CPU selector only."""
from pathlib import Path
from contextlib import ExitStack
import json
import runpy
import unittest

HERE = Path(__file__).resolve().parent
C = runpy.run_path(str(HERE/"counterexample.py"))
M = C["M"]


class TestBoundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proof, cls.data = C["B"]["evidence"]()
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.policies = stack.enter_context(C["cpu_policies"]())

    def run_one(self, amount=M, edit=None, i=3, old=False, enabled=True):
        return C["attempt"](self.data,self.policies[0 if old else 1],i,amount,edit,enabled)

    def test_both_arms_all_slots(self):
        stored = json.loads((HERE/"result.json").read_bytes())
        for key,t in self.proof["slots"].items():
            self.assertEqual(C["demonstrate"](self.data,self.policies,int(key)),
                             stored["identical_limits"][str(t["n"])])

    def test_boundaries(self):
        for i in (3,12):
            for amount in (M-1,M-18284,16384):
                self.assertEqual(self.run_one(amount,i=i,old=True)["action"],"Compare")
                self.assertEqual(self.run_one(amount,i=i)["reason"],"InsufficientBound")
            self.assertEqual(self.run_one(M+16384,i=i)["action"],"Compare")
            self.assertEqual(self.run_one(M-1,i=i,enabled=False)["reason"],"disabled")

    def test_unmasked_policy_results(self):
        def host(k,v):
            def edit(g):
                g["call"][k]=v
                fn=C["FIX"]["digest"]
                ticket=fn(C["HOST"]["prepare"](self.data,3)["ticket"])
                for a in ("current","original"):
                    g[a]["contract"]=fn(dict(ticket=ticket,call=g["call"]))
            return edit
        for k,v,r in (("kv",(540<<20)-1,"KvLimit"),("pressure",False,"Pressure"),("loaded",False,"Request"),
                      ("host","M4","UnknownDevice"),("fallback",False,"MissingFallback"),
                      ("ceiling",8<<30,"TotalLimit"),("checkpoint","foreign","Model")):
            with self.subTest(key=k):
                self.assertEqual(self.run_one(M-1,host(k,v))["reason"],r)

    def test_independent_ledger_and_stale(self):
        def masked_one_arm(g):
            g["current"]["costs"][0][1]-=16384
            g["current"]["costs"][3][1]+=16384
        def alias(g):
            g["current"]["costs"][1][0]=1
        def stale(g):
            g["original"]["expires"]=g["original"]["issued"]
        def other(g):
            g["current"]["costs"][-1][0]=54
        for edit in (masked_one_arm,alias,stale,other):
            with self.subTest(case=edit.__name__):
                response=self.run_one(edit=edit)
                self.assertEqual(response["action"],"Denied")
                self.assertNotEqual(response["reason"],"InsufficientBound")

    def test_separate_model_backings(self):
        def split(g):
            for arm in ("current","original"):
                a=g[arm]
                # Remove the separate OTHER reservation and verify zero.
                a["costs"].pop()
                a["zero"] |= 4
                second=2953527296
                a["costs"][0][1]-=second
                a["costs"].append([70,second,1])
        self.assertEqual(self.run_one(M,split)["action"],"Compare")
        self.assertEqual(self.run_one(M-16384,split)["reason"],"InsufficientBound")

        def overflow(g):
            split(g)
            for arm in ("current","original"):
                g[arm]["costs"][0][1]=(1<<64)-1
        self.assertEqual(self.run_one(M,overflow)["reason"],"Unconfirmed")

    def test_direct_native_audit(self):
        # Supply an archived receipt to the unmodified C ABI. No launch or owner request.
        for i in (2,3,12,13):
            job = C["HOST"]["prepare"](self.data,i)
            arm = job["arm"]
            g = C["fixture"](self.data,i,M-16384).grant
            for a in ("original","current"):
                del g[a]["contract"]
            at = g[arm]["issued"]+1
            record = self.data["entries"][job["ticket"]["name"]]
            old,new = self.policies
            d = old(g,at)
            key = {k:g[arm][k] for k in C["HOST"]["KEY"]}
            seen = C["HOST"]["observe"](self.data,job,record,d[arm],at,at+1,key)
            self.assertTrue(old(g,at,seen)["matched"])
            self.assertFalse(new(g,at,seen)["matched"])
            self.assertEqual(new(g,at,seen)["cause"],"InsufficientBound")
            for a in ("original","current"):
                g[a]["costs"][0][1]+=16384
                g[a]["costs"][3][1]-=16384
            self.assertTrue(new(g,at,seen)["matched"])


if __name__=="__main__":
    unittest.main()
