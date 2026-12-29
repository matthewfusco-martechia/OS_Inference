"""Two public reports and in-memory hypothetical follow-ups. No device or tokenizer."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest


mod = runpy.run_path(str(Path(__file__).with_name("review.py")))
review, public, stamp = (mod[k] for k in ("review","public_bank","digest"))
stages = mod["STUDIES"]


def add(bank, kind="early-keys", count=3, failure="birch_not_recovered"):
    order, observed = (bank[n][2] for n in ("order-01","choice-01"))
    previous = bank[stages[stages.index(kind)-1]][2] if kind!=stages[0] else order
    rows = []
    for i in range(count):
        j,m = divmod(i,3)
        row = deepcopy(observed["cases"][2*j+min(1,m)])
        mode = ("reference","shadow","bf16")[m]
        row.update(index=i,mode=mode)
        state = row["state"]
        state.update(mode=mode,case=row["name"],predictions_sha256=row["predictions_sha256"],stop_id=row["stop"])
        if m:
            pre,end = (("reference_prefill","reference_final") if kind=="question-precision" else
                       ("prefill_sha256","reference_final_sha256"))
            row["comparison"] = {pre:state["prefill_sha256"],end:state["final_sha256"],
                                 "controls_match":True,"candidate_checked":m==2}
        rows.append(row)
    if failure:
        last = rows[-1]
        last["failures"] = [failure]
        if failure == "birch_not_recovered":
            last["quality"] = dict(quality_holds=[failure])
            if kind=="question-precision":
                last["failures"].append("incomplete_answer")
                last["comparison"]["changed_attention_layers"] = [0]
    doc = dict(plan_sha256=stamp([kind,"plan"]),evidence_sha256=stamp([kind,"evidence"]),
               parent_pin=previous["plan_sha256"],parent_evidence=previous["evidence_sha256"],
               order_pin=order["plan_sha256"],order_evidence=order["evidence_sha256"],
               cases=rows,pending=list(range(count,9)),complete=count==9 and not failure,
               failures=[dict(index=count-1,codes=rows[-1]["failures"])] if failure else [],
               documents=1,eligible_for_unseen=False,timing_eligible=False,release_qualified=False,
               original_gate_unchanged=True)
    bank[kind] = kind,{},doc
    return rows


class JoinTests(unittest.TestCase):
    def setUp(self):
        self.bank = public()

    def test_snapshot_alone_never_claims_a_comparison(self):
        out = review(self.bank)
        self.assertEqual((out["observer_pairs"],out["planned"],out["compared"]), (3,0,0))
        self.assertFalse(out["all_planned_match"] or out["historical_state_observed"])
        self.assertEqual(out["studies"]["early-keys"]["status"],"absent")

    def test_complete_and_mixed_cases(self):
        rows = add(self.bank,count=9,failure=None)
        self.assertTrue(review(self.bank)["all_planned_match"])
        # Within-build roots still agree. Only the comparison to the observer catches the drift.
        for j,root in ((0,"prefill"),(2,"final")):
            h = stamp(root)
            for i in (3*j,3*j+1):
                rows[i]["state"][root+"_sha256"] = h
            rows[3*j+1]["comparison"][("reference_" if j else "")+root+"_sha256"] = h
        out = review(self.bank)
        self.assertEqual((out["planned"],out["compared"],out["matched"],out["unavailable"]),(3,3,1,0))
        self.assertEqual([(r["question"],r["snapshots"]) for r in out["unexplained"]],
                         [("sham",["prefill"]),("exchange",["final"])])
        self.assertEqual([x["eligible"] for x in out["studies"]["early-keys"]["pairs"]],[False,True,False])

    def test_scored_negatives_do_not_erase_controls(self):
        for kind in stages:
            rows = add(self.bank,kind)
            rows[2]["state"]["final_sha256"] = stamp(kind)  # never match a BF16 candidate as a control
        out = review(self.bank)
        self.assertEqual((out["matched"],out["planned"],out["unavailable"]),(4,12,8))
        for k in stages:
            s = out["studies"][k]
            self.assertEqual(s["first_failure"]["index"],2)
            self.assertEqual([x["status"] for x in s["pairs"]],["match","not_attempted","not_attempted"])
        self.assertFalse(any(out[k] for k in ("all_planned_match","release_qualified","timing_eligible","eligible_for_unseen")))

    def test_interrupted_or_partial_pair(self):
        for n,fault,status in [(1,None,"partial"),(2,"interrupted","failed"),(2,None,"match")]:
            rows = add(self.bank,count=n,failure=fault)
            if fault:
                del rows[1]["state"],rows[1]["token_ids"]
            stage = review(self.bank)["studies"][stages[0]]
            self.assertEqual(stage["pairs"][0]["status"],status)
            self.assertEqual(stage["status"],"stopped" if fault else "partial")
            self.assertEqual(stage["pending"],list(range(n,9)))

    def test_bad_controls_never_become_comparable(self):
        for field in ("final_sha256","prefill_sha256","prompt_sha256","final_rows","stop_id","state",
                      "token_ids","slots","proof","post_stop"):
            rows = add(self.bank)
            r = rows[1]
            if field=="post_stop":
                r["token_ids"][-1] += 1
                r["state"]["predictions_sha256"] = r["predictions_sha256"] = stamp(r["token_ids"])
            elif field=="slots":
                r[field]["Birch"]["anywhere"] = True
            elif field=="proof":
                r["comparison"]["controls_match"] = False
            elif field in r:
                del r[field]
            else:
                r["state"][field] = stamp("mutated")
            out = review(self.bank)
            self.assertEqual(out["studies"][stages[0]]["pairs"][0]["status"],"invalid",field)
            self.assertEqual(out["compared"],0)

    def test_no_imputed_anchor(self):
        add(self.bank)
        del self.bank["choice-01"]
        self.assertEqual(review(self.bank)["studies"][stages[0]]["pairs"][0]["status"],"no_observer")
        del self.bank["order-01"]
        self.assertEqual(review(self.bank)["studies"][stages[0]]["pairs"][0]["status"],"no_order")

    def test_reject_non_scored_parent_and_forged_link(self):
        add(self.bank,failure="memory")
        add(self.bank,stages[1])
        self.assertFalse(review(self.bank)["studies"][stages[1]]["linked"])
        self.bank[stages[0]][2]["parent_pin"] = stamp("wrong")
        self.assertEqual(review(self.bank)["compared"],0)

    def test_duplicate_and_schedule_drift(self):
        rows = add(self.bank)
        self.bank["duplicate"] = self.bank[stages[0]]
        with self.assertRaises(ValueError):
            review(self.bank)
        del self.bank["duplicate"]
        rows[1]["name"] = "exchange"
        with self.assertRaises(ValueError):
            review(self.bank)
        add(self.bank)
        self.bank[stages[0]][2]["pending"] = []
        with self.assertRaises(ValueError):
            review(self.bank)

    def test_tampered_public_anchor(self):
        self.bank["choice-01"][2]["cases"][0]["state"]["active_bytes"] -= 1
        with self.assertRaises(ValueError):
            review(self.bank)


if __name__=="__main__":
    unittest.main()
