"""Regression review against frozen public traces, with deliberate corruptions."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

api = runpy.run_path(str(Path(__file__).with_name("analysis.py")))


class Finish(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reports = {n: api["analyze"](n) for n in api["SCREENS"]}

    def test_coverage_and_outcomes(self):
        for n, index, prior in ((8192, 24, 23), (32704, 15, 16)):
            report = self.reports[n]
            self.assertFalse(report["launch"] or report["qualified"])
            self.assertEqual(len(report["pairs"]), 8)
            pair, = [p for p in report["pairs"] if p["over_limit"]]
            self.assertEqual((pair["priority"]["index"], pair["sharing"]["index"]), (index, prior))
            for record in report["pairs"]:
                for arm in ("sharing", "priority"):
                    side = record[arm]
                    self.assertEqual(side["wrong"], [] if n == 8192 else ["agent_a"])
                    self.assertEqual(sum(side["segments_ns"].values()), side["finish_ns"])

    def test_before_chat(self):
        fail, = [p for p in self.reports[8192]["pairs"] if p["over_limit"]]
        self.assertEqual(fail["finish_delta_ns"], 5236457833)
        self.assertEqual(fail["delta_ns"]["before_ticket"], 3478022042)
        self.assertEqual(fail["priority"]["reused"], 6144)

    def test_unrelated(self):
        fail, = [p for p in self.reports[32704]["pairs"] if p["over_limit"]]
        self.assertEqual(fail["finish_delta_ns"], 21128653375)
        self.assertEqual(fail["delta_ns"]["before_ticket"], 0)
        self.assertEqual(fail["delta_ns"]["second_to_first"], 16012087916)
        for arm in ("priority", "sharing"):
            self.assertTrue(fail[arm]["deferred"])
            self.assertEqual(fail[arm]["reused"], 0)

    def test_compressed_or_swapped_includes_other_cases(self):
        self.assertEqual(self.reports[8192]["all_nonzero_combined"], [24, 25])
        self.assertEqual(self.reports[32704]["all_nonzero_combined"], [5, 6, 10, 14, 15])
        for report in self.reports.values():
            for pair in report["pairs"]:
                self.assertEqual(pair["sharing"]["combined_bytes"], 0)
                self.assertEqual(pair["priority"]["combined_bytes"] > 0, pair["over_limit"])

    def test_original_inclusive_limit(self):
        def record(t):
            return dict(finish_ns=t, wrong=[], reused=0,
                        segments_ns={k: t if k == "before_ticket" else 0 for k in api["PARTS"]})
        self.assertFalse(api["compare"](record(100), record(110))["over_limit"])
        self.assertTrue(api["compare"](record(100), record(111))["over_limit"])

    def test_corruptions(self):
        runs, events = api["inventory"](8192)
        refs = api["controls"](runs, events)
        for change in (
                lambda r,a,b,c: b.update(reused=0),
                lambda r,a,b,c: c.update(arrival_ns=c["arrival_ns"]+1),
                lambda r,a,b,c: a.update(cache_sha256="0"*64),
                lambda r,a,b,c: a["ids"].pop(),
                lambda r,a,b,c: b.update(begin_ns=a["last_ns"]-1),
                lambda r,a,b,c: r.update(finish_ns=r["finish_ns"]+1),
                lambda r,a,b,c: r["tasks"]["agent_a"]["score"].update(exact=False)):
            run, group = deepcopy(runs[24]), deepcopy(events[24])
            change(run, *group)
            with self.assertRaises(ValueError):
                api["split"](8192, 24, run, group, refs)
