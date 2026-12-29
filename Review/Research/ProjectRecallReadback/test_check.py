"""Model-free fixtures. Reuse the trial scanner with inert, locally invented input IDs."""
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
C = runpy.run_path(str(HERE/"check.py"))
S = C["S"]
T = S["O"]["trusted"](HERE.parent/"ProjectRecallTrial/test_study.py",
                     "4a19304b9fc214709b60ec2543f79d524ec12d6d204d62a0d3492950641c98e1")
sha,enc,read,parse = (S[k] for k in ("digest","encode","read","parse"))


class Tests(unittest.TestCase):
    attempt,through,replay,emit,_emit = (getattr(T["Trial"],k) for k in ("attempt","through","replay","emit","_emit"))

    def setUp(self):
        tmp = TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.s = T["Fake"]()
        ctx = C["source"]()[0]
        self.s.old,self.s.order_plan = ctx.old,ctx.order_plan
        self.plan = self.s.plan(T["BINARY"])
        self.pin = self.previous = sha(enc(self.plan))
        S["write"](self.root/"plan.json",enc(self.plan))

    def verified(self):
        d = parse(enc(self.replay()))
        summary = C["planes"](self.root,self.plan,d,self.pin,d["evidence_sha256"],not d["complete"])
        self.assertEqual(summary,C["validate"](self.plan,d,self.pin,d["evidence_sha256"],not d["complete"]))
        html = C["view"]("fixture-01",d,lambda n,t:t,lambda h,items,c:str(items))
        self.assertNotIn("token_ids",html)
        return d,summary,html

    def reject(self,d,stopped):
        self.assertRaises(ValueError,C["validate"],self.plan,d,self.pin,d["evidence_sha256"],stopped)

    def test_observed_order_anchors_and_full(self):
        self.through(12)
        doc,summary,html = self.verified()
        rows = summary["readback"]
        self.assertEqual([d["official"] for d in rows[::3]],[7,8,6,8])
        self.assertEqual([d["raw"] for d in rows[2::3]],[8]*4)
        self.assertEqual([d["first_difference_through_stop"] for d in rows[2::3]],[48,None,42,None])
        self.assertEqual([r["forced_tail_changes"]>0 for r in rows[2::3]],[True]*4)
        self.assertEqual(rows[2]["through_stop_changes"],1)
        self.assertGreater(rows[2]["unequal_stop_region_changes"],0)
        self.assertIn("Same through stop",html)
        self.assertRaises(ValueError,C["view"],"<tag>",doc,None,None)
        self.reject(doc,True)
        for i,fields in [(1,{"first_difference":42}),(4,{"key_group":32}),(7,{"correct_positions":8}),
                         (10,{"phase":"verify"}),(5,{"visible_ids":48}),(2,{"peak_bytes":12<<30}),
                         (4,{"stop_callback_ns":0}),(5,{"arm":"stock"}),(9,{"index":False})]:
            wrong = deepcopy(doc)
            wrong["cases"][i].update(fields)
            self.reject(wrong,False)
        for i,k,v in [(0,"prefill_sha256","7"*64),(1,"canonical_match",False),(9,"historical_state_match",True),
                      (0,"prefix_verified",False),(2,"final_sha256",doc["cases"][1]["state"]["final_sha256"])]:
            wrong = deepcopy(doc)
            wrong["cases"][i]["state"][k]=v
            self.reject(wrong,False)
        wrong = deepcopy(doc)
        wrong["cases"][1]["token_ids"][-1]^=1
        self.reject(wrong,False)
        self.reject(dict(doc,cases=doc["cases"][:-1]),False)
        self.reject(dict(doc,extra="unexpected field"),False)

    def test_shifted_official_eight(self):
        # Nine numeric fields. The short extra run is invisible to the six-digit filter.
        self.through(2)
        ids = ([16,220]+T["fixture"](self.s,2)["token_ids"])[:64]
        self.emit(2,ids)
        d,s,_ = self.verified()
        observed = s["readback"][2]
        self.assertEqual((observed["official"],observed["raw"]),(8,0))
        self.assertFalse(observed["exact_stopped"])
        self.assertEqual(s["status"],"scored_negative")
        self.assertIn("loss",d["first_failure"]["codes"])
        self.reject(dict(d,orders_passed=True),True)
        self.reject(dict(d,first_failure=None),True)
        bad = deepcopy(d)
        bad["cases"][2]["slots"]["Hazel"]["raw_slot"]=True
        self.reject(bad,True)

    def test_premature_stop_and_forged_credit(self):
        self.through(2)
        ids = T["fixture"](self.s,2)["token_ids"]
        ids[48] = 151645  # Correct digits downstream cannot count.
        self.emit(2,ids)
        d,s,_ = self.verified()
        self.assertEqual(s["readback"][2]["official"],7)
        self.assertIsNone(s["readback"][2]["first_difference_through_stop"])
        self.assertFalse(s["orders_passed"])
        c = deepcopy(d)
        c["cases"][2]["slots"]["Elm"]["official"]=True
        c["cases"][2]["correct_positions"]=8
        self.reject(c,True)

    def test_exact_text_but_different_stop(self):
        self.through(2)
        ids = T["fixture"](self.s,2)["token_ids"]
        ids[55] = 151643
        self.emit(2,ids)
        doc,s,_ = self.verified()
        self.assertTrue(s["readback"][2]["exact_stopped"])
        self.assertEqual(doc["first_failure"]["codes"],["stop_changed"])

    def test_exact_visible_but_cap(self):
        self.through(2)
        ids = T["fixture"](self.s,2)["token_ids"]
        ids[55:] = [220]*9
        self.emit(2,ids)
        doc,s,_ = self.verified()
        self.assertTrue(doc["cases"][2]["exact"])
        self.assertFalse(s["readback"][2]["exact_stopped"])
        self.assertIn("incomplete_or_wrong",doc["first_failure"]["codes"])

    def test_late_safety_failure(self):
        self.through(11)
        ids = T["fixture"](self.s,11)["token_ids"]
        ids[28] = 16 if ids[28]==15 else 15
        self.emit(11,ids)
        doc,s,_ = self.verified()
        self.assertTrue(s["orders_passed"])
        self.assertFalse(s["dictionary_passed"])
        self.assertIn("loss",doc["first_failure"]["codes"])
        self.reject(dict(doc,status="all_seen_checks"),True)

    def test_post_stop_rerun_mismatch(self):
        self.emit(0)
        ids = list(self.s.refs["original"]["ids"])
        ids[63] ^= 1
        self.emit(1,ids)
        d,s,_ = self.verified()
        self.assertEqual(s["readback"][1]["forced_tail_changes"],1)
        self.assertEqual(d["first_failure"]["codes"],["anchor_drift"])
        self.assertFalse(d["triplets"][0]["controls_match"])

    def test_raw_evidence_can_detect_unsupported_summary(self):
        self.through(2)
        self.emit(2,self.s.refs["original"]["ids"])
        d,_,_ = self.verified()
        # The summary alone lacks the K16 plane list. Check its roots against the receipt.
        d["cases"][1]["state"]["prefill_sha256"]="5"*64
        self.assertRaises(ValueError,C["planes"],self.root,self.plan,d,self.pin,d["evidence_sha256"],True)
        altered = deepcopy(self.plan)
        altered["jobs"][1]["order"].reverse()
        h = sha(enc(altered))
        self.assertRaises(ValueError,C["validate"],altered,dict(d,plan_sha256=h),h,d["evidence_sha256"],True)

    def test_rehashed_plane_drift(self):
        self.emit(0)
        def change(row,t):
            shadow = row["recall_probe"]["canonical_k32"]
            planes = list(shadow["final"]["planes"])
            planes[-1] = "e"*64
            shadow["final"] = S["D"]["K"]["mark"]("k32",shadow["prompt_sha256"],32704,32767,planes)
        self.emit(1,change=change)
        d,_,_ = self.verified()
        self.assertEqual(d["first_failure"]["codes"],["shadow_planes"])
        d["cases"][1]["state"]["canonical_match"]=True
        self.reject(d,True)

    def test_interrupted_resource_and_dictionary(self):
        self.through(9)
        self.attempt(9)
        d,s,_ = self.verified()
        self.assertEqual(s["status"],"hold")
        self.assertTrue(s["orders_passed"])
        self.assertFalse(s["dictionary_passed"])
        self.reject(dict(d,dictionary_passed=True),True)
        S["write"](self.root/"09.failure.json",enc(dict(phase="collect",code="resource")))
        d,s,_ = self.verified()
        self.assertEqual(s["status"],"resource_hold")
        self.assertEqual(s["skipped"],2)
        self.assertRaises(ValueError,C["validate"],self.plan,d,self.pin,"e"*64,True)

    def test_no_drop_incomplete(self):
        self.through(3)
        d = self.replay(partial=True)
        self.reject(d,True)
        self.reject(d,False)

if __name__=="__main__":
    unittest.main()
