"""Offline synthetic panels. No external tokenizer, device, live traces or model required."""
from copy import deepcopy
from pathlib import Path
import runpy
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE / "review.py"))
T = runpy.run_path(str(HERE.parent / "ProjectWarmEligibility/test_check.py"))


def observation(i, submission, queue, service):
    costs = dict(submission=submission, queue=queue, service=service,
                 intended=submission+queue+service, submitted=queue+service)
    return dict(index=i, ns={k: v*10**6 for k, v in costs.items()}, route="agent_a",
                phase="prefill", value=99, on_time=True)


def pair(i, idle, busy):
    return dict(pair=i, order="alone_first" if i%2 == 0 else "agents_first",
                idle=observation(2*i + i%2, *idle), busy=observation(2*i+1 - i%2, *busy))


class Arithmetic(unittest.TestCase):
    def test_nearest_rank_and_unmatched_p95_jobs(self):
        # The rank-95 busy observation is paired with 10 ms. The idle p95 is 20 ms.
        # Five higher busy observations must not interpolate into the decision.
        pairs = [pair(i, (0, 0, 20 if i < 6 else 10),
                      (0, 0, 10 if i < 94 else 22 if i == 94 else 1000)) for i in range(100)]
        ratio = R["compare"](pairs, "intended")
        self.assertEqual(ratio["ratio"], 1.10)
        self.assertEqual(ratio["delta_ms"], 2)
        self.assertEqual(R["parts"](pairs)["intended"]["paired_delta"]["p95_ms"], 12)
        rank = R["tail"](pairs, "intended")["ranks_95_to_100"][0]
        self.assertEqual((rank["pair"], rank["matched_idle_ms"]), (94, 10))
        self.assertEqual(R["rank95"](list(range(1, 51))), 48)
        self.assertEqual(R["rank95"](list(range(1, 91))), 86)

    def test_submission_queue_service_and_signed_changes(self):
        pairs = [pair(i, (0, 1, 50), (0, 1, 50)) for i in range(94)]
        pairs += [pair(i, (0, 1, 50), (2, 25, 45)) for i in range(94, 98)]
        pairs += [pair(98, (0, 1, 50), (100, 1, 30)), pair(99, (0, 1, 50), (1, 91, 40))]
        intended, submitted = [R["tail"](pairs, k) for k in R["WAITS"]]
        self.assertEqual(intended["largest"], {"service": 4, "submission": 1, "queue": 1})
        self.assertEqual(intended["largest_excess"], {"queue": 5, "submission": 1})
        first = intended["ranks_95_to_100"][0]
        self.assertEqual(first["delta_ms"], dict(submission=2, queue=24, service=-5))
        self.assertNotIn(98, [x["pair"] for x in submitted["ranks_95_to_100"]])
        self.assertEqual(submitted["at_or_above_p95"], 99)
        self.assertEqual(submitted["largest_excess"]["no_excess"], 94)
        self.assertEqual(R["leader"]({"queue": 1, "service": 1}), "tie")
        self.assertEqual(R["leader"]({"queue": 1, "service": -2}), "no_excess")
        pairs[-1]["busy"]["ns"]["intended"] += 1
        with self.assertRaisesRegex(ValueError, "nonadditive"):
            R["tail"](pairs, "intended")


class LinkedPanel(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        self.study = T["offline"]()
        self.screen, self.tail = root / "screen", root / "tail"

    def panel(self, n, profile, one=False):
        sp, ss = T["stage"](self.study, self.screen, "screen", n=n, faster=one)
        tp, ts = T["stage"](self.study, self.tail, profile, n=n)
        self.pins = dict(screen_pin=sp, screen_stamp=ss, tail_pin=tp, tail_stamp=ts,
                         stage="prompt" if profile == "prompt" else "generation")
        return self.review()

    def review(self, **kw):
        return R["_review"](self.study, self.screen, self.tail, include_pairs=True,
                            **dict(self.pins, **kw))

    def test_prompt_and_clock_origins(self):
        out = self.panel(8192, "prompt")
        self.assertIs(out["target_met"], True)
        self.assertEqual(len(out["pairs"]), 100)
        for i, p in enumerate(out["pairs"]):
            self.assertEqual(p["idle"]["index"], 2*i+i%2)
            self.assertEqual(p["busy"]["index"], 2*i+1-i%2)
            self.assertEqual(p["idle"]["ns"]["submission"], 0)
            for arm in ("idle", "busy"):
                q = p[arm]["ns"]
                self.assertEqual(q["intended"], q["submission"]+q["queue"]+q["service"])
                self.assertEqual(q["queue"], q["to_inbox"]+q["inbox_to_start"])
                self.assertEqual(q["service"], q["to_first_id"]+q["id_to_callback"]+q["callback_to_visible"])
        self.assertEqual(out["by_order"]["alone_first"]["mean_trigger_value"], 750)
        self.assertEqual(out["by_order"]["agents_first"]["mean_trigger_value"], 736)
        self.assertEqual(out["work"]["busy"]["agents_exact"], 200)
        self.assertEqual(out["work"]["idle"]["agent_jobs"], 0)
        self.assertEqual(out["tail"]["intended"]["at_or_above_p95"], 100)
        self.assertNotIn("by_signal_ordinal", out)
        with self.assertRaises(ValueError):
            self.review(tail_stamp="1"*64)
        with self.assertRaises(ValueError):
            self.review(stage="generation")
        (self.tail / "100.json").unlink()
        with self.assertRaisesRegex(ValueError, "unsealed"):
            self.review()

    def test_generation_scores_and_correct_depth(self):
        out = self.panel(32704, "generation", one=True)
        self.assertIs(out["target_met"], False)
        self.assertEqual(out["eligibility"]["ring"], "one")
        self.assertEqual(out["detected_requests"], 100)
        self.assertEqual([x["n"] for x in out["by_signal_ordinal"].values()], [50, 50])
        busy = out["work"]["busy"]
        self.assertEqual((busy["agent_jobs"], busy["agents_exact"]), (200, 100))
        self.assertEqual(busy["all_jobs_exact_panels"], 0)
        self.assertEqual(busy["roles"]["chat"]["exact"], 100)
        self.assertEqual(busy["roles"]["agent_a"]["exact"], 0)
        self.assertEqual(busy["roles"]["agent_a"]["ids_excluding_terminal_stop"], 2000)
        self.assertAlmostEqual(busy["agents_exact_per_panel_minute"], 6000/busy["panel_seconds"])
        with self.assertRaisesRegex(ValueError, "approved screen"):
            # Reverse the decision using another valid synthetic screen.
            other = self.screen.parent / "other"
            sp, ss = T["stage"](self.study, other, "screen", n=32704)
            self.screen = other
            self.review(screen_pin=sp, screen_stamp=ss)

    def test_raw_vs_durations_and_summary(self):
        out = self.panel(8192, "original-generation")
        self.assertIs(out["target_met"], False)
        self.assertEqual(out["eligibility"]["ring"], "two")
        plan = self.study.load(self.tail, self.pins["tail_pin"])
        report = self.study.parse((self.tail / "verified.json").read_bytes())
        event, = self.study.parse((self.tail / "01.json").read_bytes())["events"]
        row = report["runs"][1]
        for name, value in [("submit_ns", event["submit_ns"]), ("service_ns", row["submit_ns"]),
                            ("queue_ns", row["first_callback_ns"]), ("finish_ns", row["service_ns"]),
                            ("exact", 2), ("queued_at_ns", event["received_ns"])]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                R["clocks"](event, dict(row, **{name: value}), 1, plan)
        bad = deepcopy(event)
        bad["chat"]["begin_ns"] = bad["submit_ns"]-1
        with self.assertRaisesRegex(ValueError, "chronology"):
            R["clocks"](bad, row, 1, plan)
        for key in ["target_met", "missed_target_arrivals", "from_submit", "correct_per_minute"]:
            changed = deepcopy(report["summary"])
            if key == "from_submit":
                changed[key]["ratio"] += .001
            else:
                changed[key] = True if key == "target_met" else changed[key]+1
            with self.subTest(key=key), self.assertRaises(ValueError):
                R["reconcile"](out["eligibility"], out["pairs"], changed, out["work"]["busy"])


if __name__ == "__main__":
    unittest.main()
