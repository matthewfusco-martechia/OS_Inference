"""Synthetic only. Stub the stage, host checks and entire device capture path."""
from pathlib import Path
import os
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
a = runpy.run_path(str(HERE/"audit.py"))
f = runpy.run_path(str(HERE.parent/"ProjectFastK32Check/test_fast.py"))
api, c, encode, sha = (a[k] for k in ("api","c","encode","digest"))


class AuditTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.root = self.path/"input"
        self.root.mkdir()
        old = SimpleNamespace(tok=f["TOK"], data=f["DATA"], after=0, objects={}, blocked=set(), binding={})
        self.audit = object.__new__(a["Audit"])
        with patch.dict(c,Prior=lambda *_:old):
            self.audit.study = api["Study"](None,None)
        self.audit.jobs = self.audit.study.jobs[6:8]
        self.audit.plan = dict(synthetic=True,jobs=self.audit.jobs)
        self.audit.after = 0
        self.audit.cache = f["route"](self.audit.jobs[0])["active_kv"]
        self.audit.build = lambda _:None
        raw = encode(self.audit.plan)
        (self.root/"plan.json").write_bytes(raw)
        self.pin = sha(raw)
        self.count = 0

    def simulate(self, index, issue=None):
        def fake_capture(_c,study,model,cli,job,binary,previous,folder,state):
            self.count += 1
            self.assertEqual(job["index"], index+6)
            self.assertEqual(job["name"], "archive_dictionary")
            self.assertTrue(job["audit"])
            if issue == "early":
                state.update(phase="process",code=None)
                raise RuntimeError("do not expose /private/synthetic/location")
            kept, trace = f["synthetic"](job,previous,binary,issue)
            state.update(phase="stdout",code=0)
            if issue == "late":
                trace["samples"][1]["seconds"] = 2.501
                trace["samples"][2]["seconds"] = 3.5
                trace.update(elapsed_s=3.6,wall_s=3.6)
            if issue == "clock":
                trace["wall_s"] += .25
            if issue == "unsafe":
                trace["route"]["message"] = "do not expose"
            if issue == "text":
                kept = kept.replace(b'"text":null', b'"text":"do not expose"')
            if issue == "digest":
                trace["result_sha256"] = "d"*64
            if issue == "repeat_clock":
                trace["spawn_ns"] -= 4*10**9
            return kept, trace
        with patch.dict(os.environ,OS_CORE_QUEUE="1",OS_LOCAL_M5_QUEUE="1"), \
             patch.dict(a["device"],capture=fake_capture), \
             patch.dict(a["lib"]["driver"],platform=lambda:a["lib"]["classic"]["HOST"]), \
             patch.object(a["shutil"],"disk_usage",return_value=SimpleNamespace(free=100<<30)):
            return a["run"](self.audit,self.root,self.pin,index,None,None)

    def test_complete(self):
        self.assertFalse(self.simulate(0)["complete"])
        answer = self.simulate(1)
        self.assertTrue(answer["dictionary_pair_matched"])
        self.assertTrue(answer["original_failure_preserved"])
        self.assertFalse(answer["timing_eligible"] or answer["release_qualified"])
        self.assertEqual([r["job"] for r in answer["rows"]],[6,7])
        self.assertEqual([r["matching_ids"] for r in answer["rows"]],[64,64])
        sealed = self.audit.seal(self.root,self.pin,self.path/"export")
        self.assertEqual(sealed,answer)
        self.assertEqual(self.audit.replay(self.path/"export",self.pin,sealed["evidence_sha256"]),answer)
        with self.assertRaises(ValueError):
            self.audit.replay(self.path/"export",self.pin,"f"*64)
        with self.assertRaises(ValueError):
            self.simulate(1)
        self.assertEqual(self.count,2)

    def test_no_reuse_or_out_of_order_attempt(self):
        with self.assertRaises(ValueError):
            self.simulate(1)
        self.simulate(0)
        with self.assertRaises(ValueError):
            self.simulate(0)
        self.assertEqual(self.count,1)
        with self.assertRaises(ValueError):
            self.audit.seal(self.root,self.pin,self.path/"export")

    def test_stop_preserves_redacted_observation(self):
        self.simulate(0)
        report = self.simulate(1, "late")
        self.assertEqual(report["failures"],[dict(index=1,reasons=["poll_gap"])])
        self.assertAlmostEqual(report["rows"][1]["max_gap_s"],1.501)
        self.assertFalse(report["dictionary_pair_matched"])
        raw = (self.root/"01.capture.json").read_bytes()
        result = a["parse"](a["parse"](raw)["result_json"])
        self.assertIsNone(result["text"])
        self.assertIsNone(result["prompt_ids"])
        self.assertEqual(self.audit.seal(self.root,self.pin,self.path/"export"),report)

    def test_adverse(self):
        for issue, code in [("clock","wall_monotonic_disagreement"),("digest","stdout_roundtrip"),
                            ("peak","sampled_peak_at_or_above_12_gib"),("ids","anchor_predictions"),
                            ("ticket","foreign_ticket"),("stop","anchor_predictions"),
                            ("final","native_vs_retained_06"),("prefill","native_vs_retained_06")]:
            with self.subTest(issue=issue):
                root = self.root
                self.root = self.path/issue
                self.root.mkdir()
                (self.root/"plan.json").write_bytes(encode(self.audit.plan))
                report = self.simulate(0, issue)
                self.assertIn(code,report["rows"][0]["codes"])
                with self.assertRaises(ValueError):
                    self.simulate(1)
                self.root = root

    def test_changed_state_with_good_ids(self):
        self.simulate(0)
        report = self.simulate(1,"final")
        row = report["rows"][1]
        self.assertEqual(row["matching_ids"],64)
        self.assertEqual(row["codes"],["reference_vs_new_native"])
        self.assertEqual(row["first_changed_plane"],dict(stage="final",plane=4))

    def test_capture_failure_is_bounded(self):
        for issue in ("unsafe","text","early"):
            with self.subTest(issue=issue):
                root = self.root
                self.root = self.path/issue
                self.root.mkdir()
                (self.root/"plan.json").write_bytes(encode(self.audit.plan))
                report = self.simulate(0,issue)
                self.assertFalse((self.root/"00.capture.json").exists())
                self.assertNotIn(b"do not expose",(self.root/"00.review.json").read_bytes())
                expected = {"early":"process","unsafe":"route_counters","text":"sanitize"}
                self.assertEqual(report["rows"][0]["codes"],[expected[issue]])
                self.root = root

    def test_interrupted_cannot_be_completed(self):
        self.simulate(0)
        (self.root/"00.review.json").unlink()
        report = self.audit.replay(self.root,self.pin)
        self.assertEqual(report["rows"][0]["codes"],["missing_review"])
        with self.assertRaises(ValueError):
            self.simulate(1)

    def test_wrong_chain_or_tag(self):
        self.simulate(0)
        file = self.root/"00.review.json"
        data = a["parse"](file.read_bytes())
        data["outcome"]["codes"] = ["injected"]
        file.write_bytes(encode(data))
        with self.assertRaises(ValueError):
            self.audit.collect(self.root,self.pin)

    def test_overlap(self):
        self.simulate(0)
        report = self.simulate(1,"repeat_clock")
        self.assertIn("launch_order",report["rows"][1]["codes"])


if __name__=="__main__":
    unittest.main()
