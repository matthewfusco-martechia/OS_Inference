"""No processes or native toolchain. Every reservation is synthetic."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
import unittest

D = Path(__file__).resolve().parent
S = runpy.run_path(str(D/"review.py"))
PAGE,MAP=S["PAGE"],S["MAP"]


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx=S["setup"]()
        cls.sim=runpy.run_path(str(D.parent/"ProjectAdaptiveLaunch/replay.py"))

    def setUp(self):
        self.g,self.prior,self.w,self.t=S["fixture"](self.ctx,13)

    def evaluate(self,**fields):
        return S["assess"](self.ctx,self.g,self.prior,dict(self.w,**fields),self.t)

    def test_cards(self):
        cards=self.ctx["cards"]
        self.assertEqual((D/"Cards.h").read_bytes(),S["render"](cards).encode())
        self.assertEqual(len(set(c["ticket"] for c in cards.values())),16)
        self.assertFalse({0,1,10,11}&cards.keys())
        self.assertEqual(self.ctx["verified"]["excluded"]["fast-k32-01"]["accepted"],7)
        self.assertEqual(len(self.ctx["verified"]["profiles"]),3)
        self.assertEqual(S["report"](self.ctx),json.loads((D/"report.json").read_bytes()))

    def test_capacity(self):
        for i in (2,13):
            self.g,self.prior,self.w,self.t=S["fixture"](self.ctx,i)
            d=self.evaluate()
            self.assertEqual(d["reason"],"QualityState")
            self.assertFalse(d["grant"] or d["launch"] or d["winner"])
            left,right=(d["demand_bytes"][k] for k in ("original","current"))
            self.assertEqual(left,10753196032 if i==2 else 11862065152)
            self.assertEqual(right-left,256<<20)
            for f,unit in (("freePages",PAGE),("secured",1)):
                self.assertEqual(self.evaluate(**{f:left//unit-1})["action"],"Defer")
                self.assertEqual(self.evaluate(**{f:left//unit})["reason"],"AlternativeFit")
                self.assertEqual(self.evaluate(**{f:right//unit-1})["reason"],"AlternativeFit")
                self.assertEqual(self.evaluate(**{f:right//unit})["reason"],"QualityState")
            self.assertEqual(self.evaluate(modelBacking=1,secured=right-MAP)["reason"],"QualityState")
            self.assertEqual(self.evaluate(secured=right-MAP)["reason"],"StockFit")
            self.assertEqual(self.evaluate(modelBacking=1,headroom=3<<30)["reason"],"StockFit")
            self.assertEqual(self.evaluate(readyBytes=MAP+(320<<20)+1)["action"],"Reject")
            for k,v in (("modelBacking",2),("secured",0),("headroom",0),("freePages",-1),
                        ("readyBytes",0),("headroom",(1<<64)-1),("swaps",0)):
                self.assertEqual(self.evaluate(**{k:v})["action"],"Reject",k)

    def test_invalid(self):
        for k in ("held","descriptors","untouched","attested","boundsVerified"):
            self.assertEqual(self.evaluate(**{k:1})["action"],"Reject")
        for k in ("ticket","selectedBinary","prompt","arm"):
            self.assertEqual(self.evaluate(**{k:"other"})["action"],"Reject")
        for k in (*self.ctx["launch"]["KEY"],"alternative","slot"):
            self.assertEqual(self.evaluate(**{k:self.w[k]+1})["action"],"Reject",k)
        for k in ("mapBytes","geometry"):
            for i in range(len(self.w[k])):
                v=self.w[k][:]
                v[i]+=1
                self.assertEqual(self.evaluate(**{k:v})["action"],"Reject")
        for k,v in (("host","Apple M4"),("power","other"),("ram",24<<30),
                    ("checkpoint","other"),("tokenizer","other"),("execution","other"),
                    ("n",8192),("width",2048),("page",4096),("out",65),("loaded",False),
                    ("reused",1),("reserve",0),("kv",1<<32),("ceiling",12<<30)):
            g=deepcopy(self.g)
            self.g["call"][k]=v
            self.assertEqual(self.evaluate()["action"],"Reject",k)
            self.g=g

    def test_binding_and_stale(self):
        for k,v in (("stamp","old"),("summary","other"),("reviewed",26),
                    ("reviewEpoch",4),("reviewExpires",30)):
            self.assertEqual(self.evaluate(**{k:v})["reason"],"Calibration")
        self.assertEqual(self.evaluate(stamp="old",secured=1)["reason"],"StockFit")
        self.assertEqual(self.evaluate(pressure=31)["reason"],"Telemetry")
        self.assertEqual(self.evaluate(swaps=2)["reason"],"Telemetry")
        self.assertEqual(self.evaluate(begin=19)["action"],"Reject")
        self.t=50
        self.assertEqual(self.evaluate()["action"],"Reject")
        for a in S["ARMS"]:
            self.g[a]["expires"]=10**9
        self.t=self.w["begin"]+S["AGE"]
        self.assertEqual(self.evaluate(reviewExpires=10**9)["reason"],"QualityState")
        self.t+=1
        self.assertEqual(self.evaluate(reviewExpires=10**9)["reason"],"Telemetry")

    def test_ledger(self):
        for k in ("original","current"):
            g=deepcopy(self.g)
            self.g[k]["costs"][1][0]=self.g[k]["costs"][0][0]
            self.assertEqual(self.evaluate()["action"],"Reject")
            self.g=g
        # Same total, one missing MODEL byte, both leases.
        for a in S["ARMS"]:
            self.g[a]["costs"][0][1]-=1
            self.g[a]["costs"][1][1]+=1
        self.assertEqual(self.evaluate()["action"],"Reject")
        self.prior["action"]="Defer"
        self.assertEqual(self.evaluate()["action"],"Defer")
        self.prior["action"]="ExistingPolicy"
        self.assertEqual(self.evaluate()["action"],"Reject")

    def test_boundary_does_not_commit(self):
        # Real AdaptiveLaunch.attempt entry and FixtureOwner, no child or native compiler.
        ctx=self.ctx
        host=ctx["launch"]
        for slot in ctx["cards"]:
            g,prior,w,t=S["fixture"](ctx,slot)
            owner=self.sim["FixtureOwner"](ctx["data"],slot)
            owner.grant=deepcopy(g)
            for key in S["ARMS"]:
                owner.grant[key]["contract"]=host["digest"](dict(ticket=owner.ticket,call=g["call"]))
            def fake(snapshot,at):
                self.assertEqual(snapshot,g)
                self.assertEqual(at,t)
                return prior
            policy=S["boundary"](ctx,slot,fake,lambda:w,lambda:t)
            result=host["attempt"](ctx["data"],policy,slot,opt_in=True,owner=owner,
                                   driver=object(),now=lambda:t)
            self.assertEqual(result["status"],"handoff")
            self.assertEqual(result["reason"],"QualityState")
            self.assertIsNone(result["chosen"])
            self.assertFalse(result["spawn_attempts"] or result["accepted_predictions"]
                             or owner.spent or owner.active)
            self.assertTrue(owner.attempted)
            self.assertEqual(policy(g,t)["action"],"Denied")

    def test_boundary_expiry_and_mutation(self):
        clock=iter([30,50])
        f=S["boundary"](self.ctx,13,lambda *_:self.prior,lambda:self.w,lambda:next(clock))
        self.assertEqual(f(self.g,30)["action"],"Denied")
        f=S["boundary"](self.ctx,12,lambda *_:self.prior,lambda:self.w,lambda:30)
        self.assertEqual(f(self.g,30)["action"],"Denied")
        def tamper(s,t):
            s["call"]["request"]+=1
            return self.prior
        f=S["boundary"](self.ctx,13,tamper,lambda:self.w,lambda:30)
        self.assertEqual(f(self.g,30)["action"],"Denied")

if __name__=="__main__":
    unittest.main()
