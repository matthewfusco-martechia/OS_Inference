"""No model or device. Synthetic telemetry over the four published anchors."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

ROOT=Path(__file__).resolve().parent
V=runpy.run_path(str(ROOT/"view.py"))
T=runpy.run_path(str(ROOT/"test_study.py"))
check=V["verified_view"]


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        T["Study"].setUpClass()

    def panel(self,*args):
        t=T["Study"]()
        self.addCleanup(t.doCleanups)
        t.setUp()
        return t.write(*args)

    def test_completed(self):
        doc=self.panel(16)
        score=check(doc,doc["pin"],doc["evidence"],False)
        self.assertEqual((score["matched_ids"],score["active_pairs"],score["correct_stops"]),(644,8,12))
        self.assertFalse(score["ranked"])
        for k in ("reference","native"):
            x=score["by_arm"][k]
            self.assertEqual((x["correct"],x["wrong"],x["unverified"],x["deferred"]),(6,2,0,0))
            self.assertIsNotNone(x["correct_stop_s"])
            self.assertAlmostEqual(x["launch_visible_s"]-x["prepared_visible_s"],3e-6)
        self.assertIn("missed Elm twice",V["render"]("trial",doc,lambda *a:"",lambda n:n))

    def test_changed(self):
        doc=self.panel(16)
        for edit in (lambda d:d.update(fast_evidence="1"*64), lambda d:d.update(adaptive_authority=True),
                     lambda d:d.update(correct_stops=16),lambda d:d.update(matched_state_pairs=9),
                     lambda d:d["rows"][8].update(active_sha256="3"*64),
                     lambda d:[r.update(active_sha256=None) for r in d["rows"]],
                     lambda d:d["rows"][0].update(guard="swap"),
                     lambda d:d["rows"][0].update(execution_ok=False),
                     lambda d:d["rows"][0].update(route="native"),
                     lambda d:d["rows"][0].update(stop_id=151643),
                     lambda d:d["rows"][0].update(tokens_sha256="1"*64),
                     lambda d:d["rows"][0].update(prompt_after_sha256="1"*64),
                     lambda d:d["rows"][0].update(fields={"bogus":4}),
                     lambda d:d["rows"][0].update(engine_ttft_ns=0),
                     lambda d:d["rows"][0].update(audit_ns=2*10**9),
                     lambda d:d["rows"][4].update(credited=True),
                     lambda d:d["rows"][6].update(arm="reference"),
                     lambda d:d["rows"][0].update(launch_to_visible_ns=1),
                     lambda d:d["groups"]["reference"].update(correct_stops=8),
                     lambda d:d["pairs"][2]["native_minus_reference_ns"].update(launch_to_credited_stop_ns=0)):
            changed=deepcopy(doc)
            edit(changed)
            with self.assertRaises(ValueError):
                check(changed,doc["pin"],doc["evidence"],False)

    def test_refusal(self):
        for n,change in ((8,"state"),(16,"swap"),(14,"digit"),(12,"over")):
            d=self.panel(n,change)
            score=check(d,d["pin"],d["evidence"],True)
            self.assertEqual(score["verified"],n-1)
            self.assertEqual(sum(v["unverified"] for v in score["by_arm"].values()),1)
            self.assertTrue(all(s["ttft_s"] is s["correct_stop_s"] is None for s in score["by_arm"].values()))
            self.assertIn("No timing means",V["render"]("trial",d,lambda *a:"",lambda n:n))
            self.assertRaises(ValueError,check,d,d["pin"],d["evidence"],False)

    def test_incomplete(self):
        d=self.panel(7)
        for stopped in (False,True):
            self.assertRaises(ValueError,check,d,d["pin"],d["evidence"],stopped)

    def test_failed_attempt_and_genuine_deferred_suffix(self):
        t=T["Study"]()
        self.addCleanup(t.doCleanups)
        t.setUp()
        T["outer"](t.root,t.pin,0,1)
        refusal=T["review"](t.root,t.pin,t.parent)[2]
        def show(d):
            return V["render"]("trial",d,lambda *a:"",lambda n:n)
        self.assertIn("outer before start",show(refusal))
        self.assertIn("missing receipt",show(refusal))
        changed=self.panel(1,"digit")
        self.assertIn("wrong stop",show(changed))
        self.assertIn("First changed ID",show(changed))
        changed["failure"]["issues"]=[]
        self.assertRaises(ValueError,show,changed)
        refusal["rows"][1]["received"]=5
        self.assertRaises(ValueError,show,refusal)
        fake=self.panel(8)
        fake["failure"]={"index":8,"issues":[]}
        fake["rows"][8]["status"]="ok"
        fake["groups"]["native"].update(unverified_attempts=1,deferred=3)
        self.assertRaises(ValueError,show,fake)


if __name__=="__main__":
    unittest.main()
