from copy import deepcopy
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
A = runpy.run_path(str(HERE / "audit.py"))
S = runpy.run_path(str(HERE / "stage.py"))
cross = A["crossover"]


class TestAudit(unittest.TestCase):
    def test_registered_results(self):
        out = A["audit"]()
        s = out["sensitivity_only"]
        for clock, limit in (("intended_ns", 23_919_749), ("submit_ns", 23_928_583)):
            self.assertEqual(s[clock]["finite_cap_ns"], limit)
            self.assertEqual(s[clock]["at_20ms_slack_ns"], limit - 20_000_000)
            self.assertEqual([s[clock][k] for k in
                              ("observed_over", "at_20ms_over", "over_with_zero_queue")], [100, 2, 1])
        self.assertFalse(any(out[k] for k in
                             ("historical_target_met", "veto_advanced", "candidate_measured", "release")))
        self.assertEqual(out["veto_windows"]["in_encode"], 8)
        self.assertEqual(out["a_wrong_loaded"], 108)
        self.assertEqual(out["veto"]["b_rechecks_after_a_service"], 108)
        for key, n in (("warm", 100), ("veto", 8)):
            self.assertEqual(out[key]["all_peak_endpoints_in_b_prompt"], n)
            self.assertEqual(out[key]["peak_mlx_bytes"], [10_748_253_836])
        comparison = out["loaded_peak_pair"]
        self.assertEqual(comparison["sampled_delta_bytes"], 3_473_480)
        self.assertEqual(comparison["coincidence_residual_bytes"], 0)
        self.assertEqual(out["recheck_minus_old"]["alone"]["peak_delta_bytes"]["sampled_peak_bytes"],
                         8_388_584)

    def test_rank_not_sum(self):
        # Five high service and five high queue on *different* rows.
        # Adding p95s would pass immediately. Clipping queue cannot help six high-service rows.
        a, b, q = [100] * 100, [100] * 90 + [121] * 10, [0] * 90 + [1] * 5 + [50] * 5
        self.assertEqual(cross(a, b, q)["finite_cap_ns"], 39)
        q[-1] = 1
        self.assertFalse(cross(a, b, q)["possible_with_zero_queue"])
        self.assertIsNone(cross(a, b, q)["finite_cap_ns"])
        self.assertIsNone(cross(a, a, q)["finite_cap_ns"])
        for bad in ([1] * 99, [True] * 100, [-1] * 100, a):
            with self.assertRaises(ValueError):
                cross(a, a, bad)

    def test_all_peak_endpoints(self):
        est = lambda x: x
        b = dict(begin_ns=5000, first_callback_ns=9000,
                 admission=dict(required=1_793_064_960), polls=[dict(at_ns=6000, layer=31)])
        e = dict(reply_ns=3000, chat=dict(return_ns=4000), agent_b=b)
        top = dict(seconds=.000007, estimated_resident_bytes=4)
        raw = dict(events=[e], trace=dict(samples=[top]))
        row = dict(sampled_peak_bytes=4)
        self.assertEqual(A["location"](row, raw, est), (31, 31))
        for t in (.000004, .000006, .000009, .000010):
            raw["trace"]["samples"] = [top, dict(top, seconds=t)]
            self.assertIsNone(A["location"](row, raw, est))

    def test_no_credit_for_drift(self):
        report, items = A["veto"]()
        changed = deepcopy(report)
        changed["summary"]["memory_regressions"].pop()
        with self.assertRaises(ValueError):
            A["contrast"](changed, items)
        for k in ("queue_ns", "submit_ns", "intended_ns", "overshoot_ns"):
            wrong = report["runs"][3].copy()
            wrong[k] += 1
            with self.assertRaises(ValueError):
                A["clocks"](wrong, items[3])
        items[3]["events"][0]["received_ns"] = items[3]["events"][0]["signal_ns"]
        with self.assertRaises(ValueError):
            A["windows"](report, items)


class TestSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = S["original"]["read"](S["ROOT"])
        cls.rendered = S["render"]()

    def test_exact_pins_and_unmodified_fallback(self):
        self.assertEqual(len(self.base), 44)
        self.assertEqual(S["inventory"](self.rendered), S["OUTPUT"])
        for k in self.base:
            with self.assertRaises(ValueError):
                S["transform"](dict(self.base, **{k: self.base[k] + b" "}))
        for k in ("Sources/OscillaEngine/Metal/MetalBackend.mm", "Sources/OscillaEngine/Engine.cpp",
                  S["HOST"] + "LiveInbox.swift", S["HOST"] + "InteractiveProducer.swift"):
            self.assertEqual(self.base[k], self.rendered[k])

    def test_one_hint_per_ordinal(self):
        dyn = self.rendered[S["ENGINE"] + "DynamicDecode.hpp"].decode()
        final = self.rendered[S["ENGINE"] + "BeforeCommit.hpp"].decode()
        reader = self.rendered[S["READER"]].decode()
        self.assertIn("if (pending(emitted))", dyn)
        self.assertIn("!trace.recheck &&\n#endif\n                    pending(emitted)", dyn)
        self.assertIn("initial && trace.recheck && ordinal > 1", final)
        self.assertIn("step != waited || ordinal != delivered", final)
        self.assertIn("if job.slot != 0 { context.pointee.recheck = 0 }", reader)
        self.assertEqual(dyn.count("pending(emitted)"), 2)
        self.assertEqual(reader.count("pendingForDrain("), 1)
        # Exhaust the symbolic phase predicates. Stops and the last ID
        # cannot start a new attempt. All resumed attempts use depth two.
        for slot in (0, 1):
            for initial in (True, False):
                for selected in (True, False):
                    for limit in (1, 2, 8, 16, 64, 256):
                        moved = selected and slot == 0
                        for k in range(1, limit + 1):
                            early = initial and k < limit and (k == 1 or not moved)
                            late = initial and k < limit and moved and k > 1
                            self.assertEqual(early + late, int(initial and k < limit))

    def test_restore_and_scope(self):
        key = S["HOST"] + "InteractiveContract.swift"
        src = self.rendered[key].decode()
        original = self.base[key].decode()
        for call in ("producer.take(", "abortAndJoin()", "reader.runDynamic(", "try resolve(",
                     "try early.map(resolve)", "inbox.submit(", "gpu.synchronize()", "Memory.clearCache()"):
            self.assertEqual(src.count(call), original.count(call))
        code = src[src.index("private func receiver"):src.index("private func observe")]
        checks = ["case .some(.served(let ticket))", "inbox.identify(early.receipt) === ticket",
                  "passes[2] === pass", "chat.prefixUsed == 0", "let original = Memory.cacheLimit",
                  "min(original, 192 << 20)", "defer { if limit != original { Memory.cacheLimit = original",
                  "Memory.cacheLimit = limit", "markBudget(1)", "try agent(1)\n            guard",
                  "markBudget(40)", "guard Memory.cacheLimit == original", "markBudget(41)"]
        positions = [code.index(s) for s in checks]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(code.count("try agent(1)"), 2)  # Fallback returns before temporary setter.
        self.assertIn("try agent(1)\n            return", code)


if __name__ == "__main__":
    unittest.main()
