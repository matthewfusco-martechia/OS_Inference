from copy import deepcopy
from pathlib import Path
import runpy
import unittest

M = runpy.run_path(str(Path(__file__).with_name("audit.py")))
edge, audit = M["strict_edge"], M["audit"]


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.control = M["evidence"]()

    def reject(self, section, entries):
        for k, val in entries.items():
            with self.subTest(key=k):
                changed = deepcopy(self.data)
                changed[section][k] = val
                with self.assertRaises(ValueError):
                    audit(changed, self.control)

    def test_reproduce(self):
        self.assertEqual(audit(self.data, self.control), dict(
            decision="hold_stage_dependency", first_intersection_ticks=1250,
            partial_peak_bytes=2707605880, arithmetic=None,
            timing=False, contained=False, advancement=False))

    def test_dependency(self):
        edge([0, 415000], [415000, 13836583])
        edge([0, 415000], [415001, 13836583])
        for tick in (413750, 414999):
            with self.assertRaisesRegex(ValueError, "dependency 0->1"):
                edge([0, 415000], [tick, 13836583])

    def test_invalid_clock(self):
        for bad in ([-1, 2], [1, 1], [0], [False, 1], [3, 2], [0, 2**64 - 1]):
            for a, b in ((bad, [1, 2]), ([0, 1], bad)):
                with self.assertRaisesRegex(ValueError, "clock"):
                    edge(a, b)

    def test_rejection_cannot_release(self):
        self.reject("trial", dict(timing=True, arithmetic=True, wrapper=0,
                    supervisor=0, acceptance_exit=0, child=0, cleanup_errno=0,
                    contained=True, empty_snapshots=1, later_empty=False,
                    rejection_audit=1, events=self.data["trial"]["events"] + ["E"]))

    def test_exclude_pre_ticket_refusal(self):
        self.reject("before_registration", dict(ticket=True, swap_delta=[0, 0],
                    supervisor=0, submission=True, arithmetic=False, timing=True))

    def test_cannot_move_clock(self):
        self.reject("trial", dict(first_path="relay", reason="clock",
                    first_dependency=["q", "pre_norm"], reported_overlap_ticks=1249,
                    relative_device_ticks=[[0, 415000], [415000, 13836583]]))

    def test_references(self):
        self.reject("setup", dict(bridge="0"*64, candidate="0"*64, exits=[1, 0, 0]))
        self.reject("trial", dict(parameter_digest="0"*64, output_digest="0"*64,
                    quarantined_bytes=10923, observed_rows=3))

    def test_partial_scope(self):
        t = self.data["trial"]
        self.reject("trial", dict(full_swap_coverage=True, observed_bytes=t["observed_bytes"][:-1],
                    sample_age_ns=t["sample_age_ns"][:-1] + [20_000_000_000],
                    partial_peak_bytes=0, swaps_delta_through_last_check=[1, 0],
                    quiet_elapsed_ns=299_999_999_999))

    def test_claims(self):
        self.reject("claims", dict.fromkeys(self.data["claims"], True))


if __name__ == "__main__":
    unittest.main()
