"""Run from any directory with python3 -I -B -S test_poll.py PUBLIC_PACKAGE."""
from copy import deepcopy
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
audit = runpy.run_path(str(HERE / "audit.py"))
window = runpy.run_path(str(HERE / "window.py"))
Window, FOUR, FINE = (window[k] for k in ("Window", "FOUR", "FINE"))


class PackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.report, cls.rows = audit["load"](PACKAGE)

    def test_all_pairs_retained(self):
        result = audit["analyze"](PACKAGE)
        self.assertEqual(result["pairs"], 8)
        self.assertEqual(result["total_finish_change_ns"], 5_586_461_292)
        self.assertEqual(result["largest_pair_change_ns"], 4_880_122_001)
        self.assertEqual(result["required_beyond_b_first_delta_ns"], 1_201_064_932)
        self.assertEqual(result["peak_change_bytes"], {
            "lifetime_footprint_bytes": 98_058_168, "lifetime_rss_bytes": 376_832,
            "sampled_peak_bytes": -15_597_088, "peak_mlx_bytes": 0})
        self.assertEqual((result["a_extra"],result["b_extra_after_return"]), (222,624))
        self.assertEqual((result["extra_pickups"],result["inside_eval"],
                          result["pending_by_eval_entry"]), (4,4,0))
        self.assertFalse(any(result[k] for k in ("advance","p95_established","later_eligibility_proven")))

    def test_wrong_bytes_rejected_in_memory(self):
        read = Path.read_bytes
        for path in ("index.json","data/registry.json","data/plan.json","data/15.json",
                     "verified.json","data/verified.json","summary.json"):
            def altered(p):
                return read(p) + (b" " if p == PACKAGE / path else b"")
            with self.subTest(path=path), patch.object(Path,"read_bytes",altered):
                with self.assertRaisesRegex(ValueError,"digest"):
                    audit["load"](PACKAGE)

    def test_bad_downstream_or_wrong_clock(self):
        # B 40 and 0 remain obligatory even after chat. The ordinary reference
        # clock is from shared opening through the final ID, before final audit.
        for change in ("tail","receipt","sample","finish","visibility","reserve","status"):
            row, run = deepcopy(self.rows[6]), deepcopy(self.report["runs"][6])
            event, marker = row["events"][0], row["marker"]
            if change == "tail":
                event["agent_b"]["polls"].pop()
            elif change == "receipt":
                event["received_ns"] = event["chat"]["received_ns"] = event["agent_a"]["polls"][-2]["at_ns"]
            elif change == "sample":
                marker["samples"][0][-1]["at_ns"] = event["chat"]["begin_ns"] + 1
            elif change == "finish":
                run["finish_ns"] = run["service_ns"]
            elif change == "visibility":
                event["chat"]["visible_ns"] += 1
            elif change == "reserve":
                event["agent_b"]["admission"]["required"] -= 1
            else:
                event["chat"]["status"] = "cancelled"
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit["inspect"](row, run)

    def test_synthetic_receipt_at_entry_during_and_after(self):
        job = {"polls":[dict(layer=c,at_ns=t,rows=2048) for c,t in ((41,10),(81,25))]}
        w = dict(slot=0,captured=39,evaluated=1,stages=[41,81],pickup=81,start=0,end=2048)
        sample = [dict(code=81,start_ns=12,at_ns=22)]
        for at in (11,12,13,22,23,25):
            item, = audit["opportunities"](job,w,sample,"four",0,at)
            self.assertEqual(item["arrival_after_start"] <= 0, at <= 12)
            self.assertEqual(0 < item["arrival_after_start"] < item["ended"], 12 < at < 22)
        for at in (10,26):
            with self.assertRaises(ValueError):
                audit["opportunities"](job,w,sample,"four",0,at)


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.epoch, self.receipt = object(), object()
        self.events = ("accepted","served_by_a","sender_joined")

    def simulate(self, events, one=True):
        w = Window(self.epoch,single_sender=one)
        for event in events:
            w.note(self.epoch,event,self.receipt)
        return w

    def test_exact_closure_and_replay(self):
        for events in (self.events, ("accepted","sender_joined","served_by_a")):
            w = self.simulate(events)
            self.assertEqual(w.open_b(self.epoch,sealed_until_b_returns=True), FINE)
            with self.assertRaises(ValueError):
                w.open_b(self.epoch)
            with self.assertRaises(ValueError):
                w.note(self.epoch,"accepted",object())

    def test_failure_or_uncertainty_never_downgrades(self):
        for extra in ("revoked","reissued","cancelled","failed","deferred","accepted","served_by_a"):
            w = self.simulate(self.events+(extra,))
            self.assertEqual(w.open_b(self.epoch,sealed_until_b_returns=True), FOUR)
        for events in ((),self.events[:1],self.events[:2],self.events[1:],("accepted","sender_joined")):
            w = self.simulate(events)
            self.assertEqual(w.open_b(self.epoch,sealed_until_b_returns=True), FOUR)
        for one,sealed in ((False,True),(True,False),(1,True),(True,1)):
            self.assertEqual(self.simulate(self.events,one).open_b(self.epoch,sealed_until_b_returns=sealed), FOUR)

    def test_foreign_sender_or_grant(self):
        for scope,receipt in ((object(),self.receipt),(self.epoch,object())):
            w = self.simulate(("accepted","sender_joined"))
            w.note(scope,"served_by_a",receipt)
            self.assertEqual(w.open_b(self.epoch,sealed_until_b_returns=True), FOUR)
        w = self.simulate(self.events)
        for candidate in (object(),self.epoch):
            with self.assertRaises(ValueError):
                w.open_b(candidate,sealed_until_b_returns=True)


if __name__ == "__main__":
    PACKAGE = Path(sys.argv.pop(1))
    unittest.main()
