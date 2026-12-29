"""Synthetic decisions and stopped registrations. No native or tokenizer access."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

HERE=Path(__file__).resolve().parent
A=runpy.run_path(str(HERE/"panel.py"))
T=runpy.run_path(str(HERE.parent/"ProjectEarlierValue/test_study.py"))
B=runpy.run_path(str(HERE.parent/"ProjectOutcomes/catalog.py"))


def sample():
    t=T["Trials"]("test_qualified_and_sealed")
    t.setUp()
    return t


def verify(doc):
    return A["validate"](doc,doc["plan_sha256"],doc["evidence_sha256"],not doc["complete"])


class Panel(unittest.TestCase):
    def setUp(self):
        self.t=sample()
        self.addCleanup(self.t.doCleanups)

    def render(self,d):
        return A["render"]("unit",d,lambda *x:"evidence",
            lambda labels,rows,help:repr((labels,rows,help)))

    def test_strict_recovery(self):
        doc=self.t.finish()
        v=verify(doc)
        self.assertEqual(v,B["derived"]("earlier-value",doc))
        self.assertEqual(v["status"],"recovered_both")
        self.assertEqual([r["literal"] for r in v["rows"]],[6,6,8])
        self.assertEqual([r["official"] for r in v["rows"]],[6,6,8])
        self.assertEqual([r["stop"] for r in v["rows"]],[48,48,55])
        self.assertEqual(v["rows"][2]["through_first_stop"],42)
        self.assertFalse(v["assisted"] or v["release_qualified"] or v["timing_eligible"])
        self.assertIn("8/8",self.render(doc))

    def test_same_wrong_answer(self):
        doc=self.t.finish(T["BASE"])
        v=verify(doc)
        self.assertEqual(v["status"],"scored_failure")
        self.assertIsNone(v["rows"][-1]["first_difference"])
        self.assertIn("First failed check",self.render(doc))

    def test_control_post_stop(self):
        self.t.emit(0,None,None)
        self.t.emit(1,T["BASE"][:-1]+[T["BASE"][-1]+1],None)
        v=verify(self.t.replay())
        self.assertEqual(v["status"],"unverified")
        self.assertEqual(v["rows"][1]["first_difference"],63)
        self.assertIsNone(v["rows"][1]["through_first_stop"])
        self.assertEqual(v["skipped"],1)

    def test_spent(self):
        self.t.attempt(0)
        doc=self.t.replay()
        v=verify(doc)
        self.assertEqual(v["rows"],[None])
        self.assertEqual(v["skipped"],2)
        self.assertIn("Unattempted",self.render(doc))

    def test_cap(self):
        doc=self.t.finish([15]*64)
        self.assertEqual(verify(doc)["status"],"scored_failure")
        self.assertIn("No stop",self.render(doc))

    def test_unknown_piece(self):
        t=self.t.s.target
        d=self.t.finish(t[:48]+[198]+t[49:]+[198]*8)
        v=verify(d)
        self.assertIsNone(v["rows"][-1]["literal"])
        self.assertIn("Unknown",self.render(d))
        self.assertEqual(v["status"],"scored_failure")

    def test_earlier_stop_cannot_claim_tail(self):
        t=self.t.s.target
        d=self.t.finish(t[:28]+[151645]+t[29:]+[198]*8)
        v=verify(d)
        self.assertEqual(v["rows"][-1]["stop"],28)
        self.assertFalse(v["rows"][-1]["recovered"])
        self.assertLess(v["rows"][-1]["official"],8)

    def test_resource_hold(self):
        d=self.t.finish(change=lambda r,t:r["layer_history"].update(mlx_peak_bytes=12<<30))
        self.assertEqual(verify(d)["status"],"unverified")

    def test_changes_refused(self):
        d=self.t.finish()
        for alter in (lambda x:x.update(parent_pin="a"*64),lambda x:x.update(assisted=True),
                lambda x:x.update(parent_evidence="b"*64),lambda x:x.update(eligible_for_unseen=True),
                lambda x:x["cases"][2].update(correct_positions=7),
                lambda x:x["cases"][1]["token_ids"].__setitem__(61,1),
                lambda x:x["cases"][0]["slots"][A["NAMES"][0]].update(raw_slot=False),
                lambda x:x["cases"][2]["state"].update(changed_value_words=0),
                lambda x:x["cases"][2].update(differences_vs_anchor=[]),
                lambda x:x["cases"][0]["state"].update(final_sha256="a"*64),
                lambda x:x["cases"][2]["decision"].update(first_stop_index=54),
                lambda x:x["cases"].pop()):
            v=deepcopy(d)
            alter(v)
            with self.assertRaises(ValueError):verify(v)

    def test_parent_catalog(self):
        plan=self.t.plan
        p=self.t.pin
        folder=self.t.root
        meta=dict(kind="earlier-value",pin=p)
        key="hsv-01"
        bank=B["EVIDENCE"]
        catalog={key:{"stamp":B["receipt"]((bank/key/"index.json").read_bytes())}}
        _,parent=B["quality_sources"](folder,meta,bank,catalog)
        self.assertEqual(parent,[str(bank/key/"data"),plan["parent_pin"],plan["parent_evidence"]])
        for wrong in ({},{key:{"stamp":"b"*64}}):
            with self.assertRaises(ValueError):B["quality_sources"](folder,meta,bank,wrong)

    def test_source_and_attempt_identity(self):
        with self.assertRaises(ValueError):A["checked"]("ProjectEarlierValue/study.py","0"*64)
        self.assertEqual(A["inventory"]({"plan.json","00.attempt.json"}),["00.attempt.json","plan.json"])
        for names in (["plan.json"],["plan.json","01.attempt.json"],
                      ["plan.json","00.attempt.json","00.result.json"]):
            with self.assertRaises(ValueError):A["inventory"](names)


if __name__=="__main__":unittest.main()
