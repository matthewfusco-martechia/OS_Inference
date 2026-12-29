"""Mutation controls for retained digit summaries. No model or device."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
T = runpy.run_path(str(HERE/"test_study.py"))
V = runpy.run_path(str(HERE/"catalog_check.py"))
validate = V["validate"]
D=T["D"]


class Test(unittest.TestCase):
    def simulate(self,n=4):
        f = T["Test"]()
        f.setUp()
        self.addCleanup(f.doCleanups)
        for i in range(n):
            f.add(i)
        if n<4:
            T["G"]["write"](f.root/f"{n:02}.attempt.json",
                           T["encode"](dict(plan=f.pin,index=n,previous=f.previous)))
        d=f.study.replay(f.root,f.pin)
        # The mock runner uses an artificial active plane. The strict reader
        # rejects its roots. Use actual published hashes only for this test.
        if n:
            with self.assertRaisesRegex(ValueError,"digit state"):
                validate(d,f.pin,d["evidence_sha256"],n<4)
        for c in d["cases"][:min(n,2)]:
            for k in ("prefill","final"):
                c["state"][k+"_sha256"]=T["BANK"]["earlier"][k]["sha256"]
        validate(d,f.pin,d["evidence_sha256"],n<4)
        return d

    def test_display(self):
        d=self.simulate()
        self.assertEqual(d["contrast"]["proposals"],[23,19])
        self.assertEqual(d["contrast"]["unassisted_exact"],0)
        self.assertTrue(d["contrast"]["both_near_tie"])

    def test_failed_attempt(self):
        for i in range(4):
            d=self.simulate(i)
            self.assertIsNone(d["contrast"])
            self.assertEqual(d["pending"],list(range(i+1,4)))
            d["contrast"]={}
            with self.assertRaisesRegex(ValueError,"digit contrast"):
                validate(d,d["plan_sha256"],d["evidence_sha256"],True)

    def test_changed_measurement(self):
        ref=self.simulate()
        for path,x in (
            (("cases",3,"decision","birch","score"),1.7),
            (("cases",1,"decision","birch_minus_cedar","steps"),0),
            (("cases",1,"decision","runner_up_bf16"),0x4000),
            (("cases",3,"decision","cedar","rank"),2),
            (("cases",2,"state","scratch_bytes"),311296),
            (("cases",3,"state","final_sha256"),"0"*64),
            (("cases",3,"token_ids",63),0),
            (("cases",0,"earlier_active_match"),False),
            (("cases",0,"peak_bytes"),12<<30),
            (("contrast","unassisted_exact"),1),
            (("contrast","common_history_at_48"),True),
            (("parents","groups-comparison","index"),5),
            (("eligible_for_unseen",),True),
        ):
            d=deepcopy(ref)
            at=d
            for k in path[:-1]:
                at=at[k]
            at[path[-1]]=x
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate(d,d["plan_sha256"],d["evidence_sha256"],False)

    def test_tie(self):
        ids=T["BANK"]["anchors"]["g32"]
        d=D["decision"](T["witness"](ids,0x4000),ids)
        V["decision"](d,19)
        self.assertEqual(d["birch_minus_cedar"]["steps"],0)
        with self.assertRaises(ValueError):
            V["decision"](dict(d,emitted=23),23)


if __name__=="__main__":
    unittest.main()
