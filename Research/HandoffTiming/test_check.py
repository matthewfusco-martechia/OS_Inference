"""Synthetic clocks only. Exercise the pinned K32 checks without a tokenizer or a device."""
from copy import deepcopy
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
C = runpy.run_path(str(HERE / "check.py"))
H = C["H"]
T = C["load"](C["REVIEW"] / "Research/ProjectLongHandoff/test_study.py",
              "79073a8c8d86308cd2381fcaa5a0a6e10f8dddd2808783b5c79de246f633d304")


def fixture():
    # The published helper lifts the 8K service clocks and inserts K32 controls.
    # It does not have the real receiver, preflight, screen, or child binary.
    warm, p, pin = T["F"]["screen"]()
    example = T["F"]["capture"](p, pin, 15)
    screen = H["W"]["link"](pin, "5"*64, p["binary"], p["stage"], [example])
    host = H["Study"](T["CTX"], dict(warm.links, screen=screen, sustained_g64=None), set())
    plan = host.plan("e"*64, 32704, "screen")
    root, _, stamp = H["SHORT"]
    records = T["synthetic"](H["records"](warm, root, stamp, 3), host, plan)
    for r in records:
        r["swap_after"] = r["swap_before"] = 0
    return host, plan, records


class Timing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        guard = patch("subprocess.Popen", side_effect=AssertionError("no process allowed"))
        guard.start()
        cls.addClassCleanup(guard.stop)
        cls.service, cls.plan, cls.rows = fixture()

    def setUp(self):
        self.records = deepcopy(self.rows)
        self.w = self.records[2]["events"][0]["windows"]

    def report(self):
        return self.service.summarize(self.plan, self.records[0]["pin"], self.records)

    def diagnostic(self):
        return C["diagnose"](self.plan, self.records, self.report())

    def test_synthetic_never_qualifies(self):
        result = self.diagnostic()
        self.assertEqual(result["status"], "unverified")
        self.assertEqual(result["holds"], [])
        self.assertEqual(result["trigger_discards"], 4)
        self.assertEqual([r["trigger"] for r in result["windows"]], [8,16,16,8])
        self.assertEqual([r["slot"] for r in result["windows"]], [0,1,0,1])
        self.assertEqual([r["remaining_deliveries"] for r in result["windows"]], [20,12,12,20])
        self.assertEqual(result["peak_required_kv_bytes"], 1900 << 20)
        self.assertEqual((result["correct"], result["attempted"], result["cancelled"]), (19,20,1))
        for name in ("verified_replay","crossover_candidate","timing_eligible","can_launch",
                     "release_qualified","paired_p95_established"):
            self.assertIs(result[name], False)
        self.assertNotIn(b'"ids"', C["encode"](result))

    def test_matched_idle_and_both_clocks(self):
        result = self.diagnostic()
        idle = self.records[1]["events"][0]["windows"]
        for w, r, first in zip(self.w, result["windows"], idle, strict=True):
            self.assertEqual(r["phase"], "during_encoding")
            self.assertEqual(r["idle_ns"], first["chat"]["visible_ns"] - first["submit_ns"])
            self.assertEqual(r["scheduled_ns"], w["chat"]["visible_ns"] - w["signal_ns"])
            self.assertEqual(r["scheduled_ns"], r["sender_ns"] + r["submitted_ns"])
            self.assertEqual(r["submitted_ns"], r["queue_ns"] + r["service_ns"])
            self.assertEqual(r["queue_ns"], sum(r[k] for k in
                ("submit_to_receipt_ns", "receipt_to_request_ns", "request_to_drain_ns", "drain_to_claim_ns")))
            self.assertEqual({r[k] for k in
                ("trigger", "request_ordinal", "discard_ordinal", "drain_ordinal")}, {w["ordinal"]})

    def test_cutoff_is_inclusive_to_one_ns(self):
        # Adjust the idle first callback and its event clocks together in the
        # synthetic trace so that only the scheduled clock crosses the cutoff.
        idle = self.records[1]["events"][0]["windows"][0]
        w = self.w[0]
        scheduled = w["chat"]["visible_ns"] - w["signal_ns"]
        minimal = (scheduled*10 + 10)//11
        for length, expected in ((minimal, []), (minimal-1, ["scheduled"])):
            t = idle["chat"]
            shift = (idle["submit_ns"] + length) - t["visible_ns"]
            for k in ("token_times_ns","callback_times_ns"):
                t[k][0] += shift
            t["visible_ns"] += shift
            self.assertEqual(self.diagnostic()["windows"][0]["misses"], expected)

    def test_slow_queue_despite_fast_service(self):
        w = self.w[0]
        for ns, expected in ((20_000_000, []), (20_000_001, ["queue"])):
            pickup = w["submit_ns"] + ns
            w["chat"]["begin_ns"] = w["agent"]["polls"][-1]["at_ns"] = pickup
            self.assertEqual(self.diagnostic()["windows"][0]["misses"], expected)

    def test_invisible_delivery_does_not_score(self):
        for i in (1,2):
            t = self.records[i]["events"][0]["windows"][3]["chat"]
            for seen in (t["callback_times_ns"][0]-1, t["token_times_ns"][1]+1):
                with patch.dict(t, {"visible_ns": seen}), self.assertRaises(ValueError):
                    self.diagnostic()

    def test_late_receipt_keeps_all_windows(self):
        w = self.w[3]
        step, = [s for s in w["ring"]["veto"]["steps"] if "discarded_ns" in s]
        # A late sender can still win after endEncoding but before the hint.
        step["encoded_ns"] = w["chat"]["received_ns"] - 1
        out = self.diagnostic()
        self.assertEqual(out["holds"], ["3:trigger_discard"])
        self.assertEqual(len(out["windows"]), 4)
        self.assertEqual(out["windows"][3]["phase"], "after_encoding")
        self.assertEqual(out["trigger_discards"], 3)

    def test_no_credit_for_earlier_receipt_or_callback_hint(self):
        w = self.w[0]
        step, = [s for s in w["ring"]["veto"]["steps"] if "discarded_ns" in s]
        step["attempt_ns"] = w["chat"]["received_ns"] + 1
        self.assertEqual(self.diagnostic()["windows"][0]["phase"], "before_encoding")
        veto = w["ring"]["veto"]
        veto["steps"].remove(step)
        veto["attempted"] -= 1
        veto["discarded"] = 0
        out = self.diagnostic()
        self.assertEqual(out["windows"][0]["phase"], "no_trigger_encoding")
        self.assertEqual(out["holds"], ["0:trigger_discard"])

    def test_drop_marker_and_resumption(self):
        for field, value in (("ordinal",15), ("resumed",True), ("rechecked",False)):
            with self.subTest(field=field):
                step, = [s for s in self.w[1]["ring"]["veto"]["steps"] if "discarded_ns" in s]
                with patch.dict(step, {field:value}), self.assertRaises(ValueError):
                    self.diagnostic()
        agent = self.w[2]["agent"]
        agent["native_resume_ns"] = self.w[2]["chat"]["begin_ns"]
        with self.assertRaises(ValueError):
            self.diagnostic()

    def test_cancellation_and_isolation(self):
        cancel = self.records[0]["events"][0]["windows"][1]
        for item, change in ((cancel["cancellation"], {"after":5}), (cancel["chat"], {"gate_ns":1}),
                             (self.w[2], {"stale_release_denied":False}),
                             (self.w[3]["chat"], {"reused":1}),
                             (self.w[2]["agent"]["admission"], {"reserve":2560*46080}),
                             (self.w[3]["agent"], {"cache_sha256":"1"*64})):
            with patch.dict(item, change), self.assertRaises(ValueError):
                self.diagnostic()

    def test_swaps_and_memory_hold(self):
        self.records[2].update(swap_before=4, swap_after=4)
        self.assertEqual(self.diagnostic()["holds"], ["swap_counter_between_processes"])
        self.records[2]["events"][0]["after"]["peak_mlx_bytes"] = 12 << 30
        out = self.diagnostic()
        self.assertIn("resources", out["holds"])
        self.assertEqual(out["windows"], [])
        self.assertFalse(out["functional_screen"])

    def test_reordered_partner_or_summary_drift(self):
        report = self.report()
        report["runs"][1]["windows"].reverse()
        with self.assertRaises(ValueError):
            C["diagnose"](self.plan, self.records, report)
        report = self.report()
        report["summary"]["all_correct"] = False
        with self.assertRaises(ValueError):
            C["diagnose"](self.plan, self.records, report)

    def test_sealed_shape_cannot_replace_ancestry(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            receipt, _ = T["seal"](self.service, self.plan, self.records, root)
            _, plan, _ = C["sealed"](receipt, 3, "long-handoff")
            self.assertEqual(plan["stage"], H["STAGE"])
            with self.assertRaises(ValueError):
                C["review"](receipt, tokenizer=None, control=receipt, screen=receipt)
            with self.assertRaises(ValueError):
                C["sealed"]((*receipt[:2],"e"*64), 3, "long-handoff")
            (root / "02.json").write_bytes(b"{}\n")
            with self.assertRaises(ValueError):
                C["sealed"](receipt, 3, "long-handoff")


if __name__ == "__main__":
    unittest.main()
