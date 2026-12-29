"""Arithmetic and host-clock tests. Optional sealed replay via --tail PATH."""
from pathlib import Path
import runpy
import sys
import unittest

M = runpy.run_path(str(Path(__file__).with_name("audit.py")))
reduce_wait, components = M["reduction"], M["components"]
TAIL = None


def busy():
    callbacks = list(range(11, 132, 10))
    a = dict(ids=[0]*13, callback_times_ns=callbacks, token_times_ns=[x-1 for x in callbacks],
             requested_ordinal=9, drained_ordinal=9, requested_ns=92, drained_ns=93,
             native_resume_ns=98, return_ns=140)
    event = dict(agent_a=a, agent_b=dict(begin_ns=141), value=8, route="agent_a", trigger="token",
                 disposition="served", signal_ns=82, submit_ns=83, received_ns=84, reply_ns=85,
                 chat=dict(begin_ns=94, visible_ns=95, return_ns=96))
    marker = dict(decoders=[dict(slot=0, depth=1, initial=dict(submitted=8, waited=8),
                                 resumed=dict(waited=4))])
    return event, marker


class Audit(unittest.TestCase):
    def test_rank_is_recomputed_after_row_local_cuts(self):
        # The five large waits on each side are disjoint. The two component
        # p95s are 1 and 1 but the actual combined p95 is 101.
        queue = [100]*5 + [1]*95
        service = [1]*5 + [100]*5 + [1]*90
        waits = [a+b for a, b in zip(queue, service)]
        self.assertEqual(M["rank95"](waits), 101)
        result = reduce_wait(waits, queue, 50)
        self.assertEqual(result["minimum_common_cut_ns"], 51)
        self.assertEqual(result["remaining_above_limit"], 5)
        self.assertEqual(result["zero_interval_p95_ns"], 1)
        self.assertEqual(result["minimum_common_fraction"], .51)

    def test_six_blockers_veto_without_dropping_an_outlier(self):
        a = reduce_wait([110]*100, [0]*6 + [10]*94, 100)
        self.assertIsNone(a["minimum_common_cut_ns"])
        self.assertIsNone(a["minimum_common_fraction"])
        self.assertEqual(a["remaining_above_limit"], 6)

    def test_minimum_can_exceed_difference_of_ranks(self):
        # Five shallow overruns with no room and five larger ones with room.
        a = reduce_wait([100]*90 + [101]*5 + [122]*5, [0]*95 + [22]*5, 100)
        self.assertEqual(a["minimum_common_cut_ns"], 22)
        self.assertEqual(a["minimum_common_fraction"], 1.)
        self.assertEqual(reduce_wait([100], [0], 100)["minimum_common_cut_ns"], 0)
        for bad in (101, -1, True, 0.5):
            with self.assertRaises(ValueError):
                reduce_wait([100], [bad], 100)

    def test_one_ns_and_inclusive_limit_on_the_original_clock(self):
        pairs = [dict(idle=dict(ns=dict(intended=101)),
                      busy=dict(ns=dict(intended=112, queue=1, submission=0)))]*100
        detail = [dict(receipt_to_next_callback=1, request_to_drain=0, drain_to_pickup=0)]*100
        out = M["timing"](pairs, detail, "intended")
        self.assertEqual((out["ceiling_ns"], out["required_p95_drop_ns"]), (111, 1))
        with self.assertRaises(ValueError):
            M["timing"](pairs[:-1], detail, "intended")

    def test_marker_and_publisher_times(self):
        e, marker = busy()
        self.assertEqual(sum(components(e, marker).values()), 11)
        for k, val in (("reply_ns", 91), ("received_ns", 82), ("signal_ns", 80), ("value", 9)):
            with self.assertRaises(ValueError):
                components(dict(e, **{k: val}), marker)
        marker["decoders"][0]["initial"]["submitted"] += 1
        with self.assertRaises(ValueError):
            components(e, marker)

    def test_reject_false_resume_or_callback_reordering(self):
        for k, val in (("requested_ns", 90), ("drained_ordinal", 10), ("native_resume_ns", 99+2)):
            e, marker = busy()
            e["agent_a"][k] = val
            with self.assertRaises(ValueError):
                components(e, marker)

    def test_counter_scope(self):
        rows = [dict(started_ns=i*100, ended_ns=i*100+20, swap_before=v, swap_after=v)
                for i, v in enumerate((0, 3, 7, 7))]
        gaps = M["gaps"](rows)
        self.assertEqual(gaps["within_pair"]["swap_counter_increase"], 3)
        self.assertEqual(gaps["between_pairs"]["swap_counter_increase"], 4)
        rows[-1]["swap_before"] = 1
        with self.assertRaises(ValueError):
            M["gaps"](rows)

    def test_exact_sealed_replay(self):
        if TAIL is None:
            self.skipTest("supply --tail PATH to include the sealed replay")
        out = M["audit"](TAIL)
        self.assertFalse(out["target_met"])
        self.assertEqual(out["first_digits"], 400)
        self.assertEqual(out["clocks"]["intended"]["required_p95_drop_ns"], 28_529_792)
        self.assertEqual(out["clocks"]["submitted"]["required_p95_drop_ns"], 28_520_042)
        self.assertEqual(out["loaded"]["agent_a"]["exact"], 0)
        self.assertEqual(out["loaded"]["agent_b"]["exact"], 100)
        self.assertEqual(out["pairs_both_at_least_300ms_with_counter_change"], 1)
        self.assertEqual(out["within_run_swapouts"], 0)
        self.assertEqual(out["groups"]["busy"]["maxima_bytes"]["sampled_peak_bytes"], 11_765_385_616)
        with self.assertRaises(ValueError):
            M["audit"](M["SCREEN"])  # screen is insufficient for tail qualification


if __name__ == "__main__":
    if "--tail" in sys.argv:
        pos = sys.argv.index("--tail")
        TAIL = sys.argv.pop(pos+1)
        sys.argv.pop(pos)
    unittest.main()
