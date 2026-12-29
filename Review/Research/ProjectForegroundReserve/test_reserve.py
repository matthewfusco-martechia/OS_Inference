"""Replay published receipts. All grant and non-KV amounts in these tests are synthetic."""
from copy import deepcopy
from dataclasses import fields, replace
import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE/"reserve.py"))
ARCHIVE = HERE.parents[1]/"docs/prefill/project-cycle2/evidence"
L = R["Lease"](1, 2, 3, 4, 5, 6, 7, 8, 500, 1000)
RESIDUAL = 1_147_150_376
KV = 117_964_800


def record(n, i):
    return json.loads((ARCHIVE/f"rc-{n}-01/data/{i:02}.json").read_bytes())


def trial(n=32704, i=9):
    # Keep the exact native KV requests. Only the owner, ledger, clock and
    # allowance claims are test doubles. No active grant exists in these panels.
    gate = R["Gate"](n, i, L)
    c = gate.case
    _, a, t, *_ = record(n, i)["row"]["admissions"]
    outer = R["Snapshot"](L, c.profile, 500, True, 11, 0, 7, c.parent_prompt, a, (
        ("prefix", 31, c.prefix), ("parent", 32, c.flight), ("reserved_kv", 33, KV),
        ("route", 34, 128 << 20), ("foreground", 35, RESIDUAL)))
    child = R["Snapshot"](L, c.profile, 700, True, 12, 2, 8, c.ticket_prompt, t, (
        ("prefix", 31, c.prefix), ("flight", 32, c.flight), ("ticket_kv", 33, KV),
        ("paused", 34, 128 << 20), ("route", 35, RESIDUAL)))
    return gate, outer, child


def shift(s, change):
    entries = list(s.charges)
    for i, delta in ((3, -change), (4, change)):
        role, backing, amount = entries[i]
        entries[i] = role, backing, amount+delta
    assert sum(x[2] for x in s.charges) == sum(x[2] for x in entries)
    return replace(s, charges=tuple(entries))


class TestReserve(unittest.TestCase):
    def test_public_report(self):
        report = R["_verified"]()[1]
        self.assertEqual((HERE/"report.json").read_text(), report+"\n")
        doc = R["review"]()
        for k in ("dispatch_allowed", "allocation_credit", "fallback_allowed", "chat_quality_assessed"):
            self.assertIs(doc[k], False)
        self.assertIsNone(doc["scratch_upper_bound"])
        self.assertEqual(doc["original_32k_overshoot"], 57_100_736)
        self.assertEqual(doc["panels"][1]["original_agent_failures"],
                         ["fresh-a", "fresh-edited-a", "fresh-edited-b"])
        for panel in doc["panels"]:
            self.assertEqual(len(panel["observations"]), 5)
            for obs in panel["observations"]:
                m = obs["mlx"]
                self.assertTrue(m["new_high"])
                self.assertEqual(m["rise_lower"], m["rise_upper"])
                self.assertEqual(m["rise_upper"], 1_265_115_176)
                self.assertEqual(m["exit_active"]-m["entry_active"], KV)
                self.assertEqual(m["residual_after_full_kv"], RESIDUAL)
                if obs["policy_applied"]:
                    self.assertGreater(obs["cache_at_exit"], obs["limit_at_exit"])
                    self.assertEqual(obs["kv_at_reservation"], obs["kv_at_pickup"])
                else:
                    self.assertEqual(obs["index"], 4)
        stock, fit = doc["panels"][1]["observations"][-2:]
        self.assertEqual((stock["b_kv_including_next_ticket"], fit["b_kv_including_next_ticket"]),
                         (3060 << 20, 2430 << 20))
        self.assertFalse(stock["b_accepted"])
        self.assertTrue(fit["b_accepted"])

    def test_scope(self):
        for n, i in ((32704, 4), (8192, 0), (8192, 10), (32768, 9), (8192., 7), (8192, True)):
            with self.assertRaises(ValueError):
                R["profile"](n, i)
        _, a, t = trial()
        gate, *_ = trial(8192)
        with self.assertRaises(ValueError):
            gate.reserve(a)
        gate, old, _ = trial(i=8)
        gate.reserve(old)
        with self.assertRaises(ValueError):
            gate.pickup(t)

    def test_high_predates_chat(self):
        before = dict(point=5, active=5000, peak=5000+KV+200, offset_ns=99)
        after = dict(point=6, active=5000+KV, peak=before["peak"], offset_ns=105)
        window = R["excursion"](before, after)
        self.assertEqual((window["rise_lower"], window["rise_upper"]), (KV, KV+200))
        self.assertFalse(window["new_high"])
        self.assertIsNone(window["residual_after_full_kv"])
        with self.assertRaisesRegex(ValueError, "unresolved"):
            R["_threshold"](window)
        # Even touching the old high at exit supplies no new high.
        touch = R["excursion"](before, dict(after, active=after["peak"]))
        self.assertIsNone(touch["residual_after_full_kv"])
        high = dict(after, peak=before["peak"]+1)
        self.assertEqual(R["excursion"](before, high)["residual_after_full_kv"], 201)
        self.assertIsNone(R["excursion"](before, dict(high, active=after["active"]-1))["residual_after_full_kv"])
        for bad in (dict(after, offset_ns=99), dict(after, peak=after["peak"]-1),
                    dict(after, peak=0), dict(after, active=True), dict(after, active=after["peak"]+1)):
            with self.assertRaises(ValueError):
                R["excursion"](before, bad)

    def test_exact_and_larger_are_unresolved(self):
        for n in R["INDEX"]:
            for i in R["SITES"]:
                for margin in (0, 1):
                    gate, a, t = trial(n, i)
                    x = gate.reserve(shift(a, margin))
                    y = gate.pickup(shift(t, margin))
                    for out in (x, y):
                        self.assertEqual(out["status"], "unresolved")
                        self.assertEqual(out["kv_required_bytes"], a.admission["required_bytes"])
                        self.assertEqual(out["allowance_bytes"], RESIDUAL+margin)
                        self.assertFalse(out["dispatch_allowed"] or out["fallback_allowed"])
                    with self.assertRaises(ValueError):
                        gate.pickup(t)

    def test_same_total_cannot_cover_shortfall_at_either_point(self):
        for n in R["INDEX"]:
            for i in R["SITES"]:
                for delta in (-1, 1-RESIDUAL):
                    gate, a, t = trial(n, i)
                    with self.assertRaisesRegex(ValueError, "foreground shortfall"):
                        gate.reserve(shift(a, delta))
                    with self.assertRaises(ValueError):
                        gate.reserve(a)
                    gate, a, t = trial(n, i)
                    gate.reserve(a)
                    with self.assertRaisesRegex(ValueError, "foreground shortfall"):
                        gate.pickup(shift(t, delta))
                    with self.assertRaises(ValueError):
                        gate.pickup(t)

    def test_lease_and_owner(self):
        for field in fields(L):
            key = field.name
            gate, a, t = trial()
            gate.reserve(a)
            with self.assertRaises(ValueError):
                gate.pickup(replace(t, lease=replace(L, **{key:getattr(L, key)+1})))
        for changes in (dict(now_ns=1000), dict(now_ns=500), dict(authorized=False),
                        dict(authorized=1), dict(request=11), dict(slot=0), dict(owner=7),
                        dict(prompt_sha256="0"*64), dict(profile="other")):
            gate, a, t = trial()
            gate.reserve(a)
            with self.assertRaises(ValueError):
                gate.pickup(replace(t, **changes))
            with self.assertRaises(ValueError):
                gate.pickup(t)
        for changes in (dict(now_ns=499), dict(now_ns=1000), dict(slot=False), dict(owner=8),
                        dict(authorized=False), dict(lease=replace(L, device=True))):
            gate, a, _ = trial()
            with self.assertRaises(ValueError):
                gate.reserve(replace(a, **changes))

    def test_only_one_attempt(self):
        for action in ("early", "cancel", "duplicate"):
            gate, a, t = trial()
            if action == "early":
                with self.assertRaises(ValueError):
                    gate.pickup(t)
            else:
                gate.reserve(a)
                if action == "cancel":
                    gate.cancel()
                else:
                    with self.assertRaises(ValueError):
                        gate.reserve(a)
            with self.assertRaises(ValueError):
                gate.pickup(t)

    def test_no_role_or_backing_swap(self):
        _, _, t = trial()
        charges = t.charges
        for wrong in (charges[:-1], charges[:-1]+(charges[0],), charges[:-1]+(("route", 31, RESIDUAL),),
                      charges[:-1]+(("route", 99, RESIDUAL),), charges[:-1]+(("route", 35, True),),
                      charges[:-1]+(("route", 35, 1 << 64),), charges[:-1]+(("route", 35, (1 << 64)-1),),
                      charges[:2]+(("ticket_kv", 33, KV-1),)+charges[3:], shift(t, 1).charges):
            gate, a, _ = trial()
            gate.reserve(a)
            with self.assertRaises(ValueError):
                gate.pickup(replace(t, charges=wrong))

    def test_no_replacement_or_reuse(self):
        for k in ("shared_rows", "held_private_bytes", "in_flight_bytes", "required_bytes",
                  "chat_reserve_bytes", "tail_bytes", "held_prefix_bytes"):
            gate, a, t = trial()
            gate.reserve(a)
            corrupted = deepcopy(t.admission)
            corrupted[k] += 1
            with self.assertRaises(ValueError):
                gate.pickup(replace(t, admission=corrupted))
        gate, a, _ = trial()
        with self.assertRaises(ValueError):
            gate.reserve(replace(a, admission=record(32704, 9)["row"]["admissions"][3]))


if __name__ == "__main__":
    unittest.main()
