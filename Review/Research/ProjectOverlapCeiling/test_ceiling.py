"""Portable offline replay and adversarial examples. No native or model dependencies."""
from itertools import combinations, product
import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
C = runpy.run_path(str(HERE / "ceiling.py"))


def brute(a, b):
    """Check the tiny case by direct enumeration, with no dominance pruning."""
    chains = [list(a), list(b)]
    n = len(a) + len(b)
    best = sum(a.values()) + sum(b.values())
    for slots in combinations(range(n), len(a)):
        done = {}
        used = {True: 0, False: 0}
        queues = [c[:] for c in chains]
        for i in range(n):
            branch = int(i not in slots)
            stage = queues[branch].pop(0)
            if (branch, stage) == (1, 2) and (0, 4) not in done:
                break
            lane = stage in {1, 4, 5, 7, 9}
            start = max([used[lane]] + [t for (job, s), t in done.items()
                        if job == branch or (job, s, branch, stage) == (0, 4, 1, 2)])
            done[branch, stage] = used[lane] = start + (a, b)[branch][stage]
        else:
            best = min(best, max(used.values()))
    return best


class Checks(unittest.TestCase):
    def test_against_enumeration(self):
        for d in product((1, 7), repeat=6):
            a = dict(zip((0, 4, 6), d[:3]))
            b = dict(zip((1, 2, 4), d[3:]))
            ns, path = C["optimum"](a, b)
            self.assertEqual(ns, brute(a, b))
            self.assertEqual(ns, C["verify"](a, b, path))

    def test_unknown_duration_and_dependency(self):
        for a, b in (({4: 0}, {2: 1}), ({4: 3}, {1: 2}), ({0: 2}, {2: 3})):
            with self.assertRaises(ValueError):
                C["optimum"](a, b)

    def test_malformed_witnesses(self):
        a, b = {4: 5, 5: 4}, {2: 1, 4: 2}
        valid = [(0,4,0,5), (0,5,5,9), (1,2,5,6), (1,4,9,11)]
        self.assertEqual(C["verify"](a, b, valid), 11)
        for index, replacement, why in (
                (2, (1,2,4,5), "cache crossover"), (3, (1,4,8,10), "lane overlap"),
                (0, (0,4,1,5), "transaction order"), (3, valid[0], "event")):
            bad = valid[:]
            bad[index] = replacement
            with self.assertRaisesRegex(ValueError, why):
                C["verify"](a, b, bad)
        with self.assertRaisesRegex(ValueError, "count"):
            C["verify"](a, b, valid[:-1])

    def test_overlaps_charged_once(self):
        # Two simultaneous matrices and one auxiliary are a single interval.
        union, free, serial_matrix, total = C["ledger"]({(1, 6, 7): 9, (0, 2): 3, (4,): 5})
        self.assertEqual((union, free, serial_matrix, total), (17, 3, 23, 38))
        self.assertLess(union - serial_matrix, 0)

    def test_pinned_rows(self):
        f = C["sources"]()
        key = f["TRACE"].format(8192)
        with self.assertRaisesRegex(ValueError, "changed record"):
            f["read"](key, b"{}")
        rows = f["read"](key)["rows"]
        for bad in (rows[:-1], rows+[rows[0]], rows[1:], rows[:2]+[rows[1]]+rows[2:]):
            with self.assertRaisesRegex(ValueError, "stage/shape/order|extra"):
                C["parse"](8192, bad)
        next(r for r in rows if r[2] == 3)[4] += 1
        with self.assertRaisesRegex(ValueError, "expansion"):
            C["parse"](8192, rows)

    def test_bytes_and_tail(self):
        # Final singleton and cache pitch padding never enter the dense history.
        before, after, carry, moved = C["bytes_at"](32704, 15, 3)
        self.assertEqual(after - carry, 32703*4096)
        self.assertEqual(before - carry, 2043*4096)
        self.assertEqual(moved, 30660*1152 + 2043*4096 + 32703*4096)
        self.assertEqual(C["bytes_at"](8192, 3, 8)[3], 2047*17408*2*3)

    def test_replay(self):
        r = C["report"]()
        self.assertEqual(json.dumps(r, sort_keys=True, indent=2),
                         (HERE / "report.json").read_text().rstrip())
        self.assertFalse(r["grants_launch"] or r["joint_3pct"])
        rows = r["lengths"]
        self.assertLess(rows["32704"]["paired_model"]["free_aux_with_matrix_union_fixed_pct"], 3)
        for row in rows.values():
            m, s = row["paired_model"], row["commands_ns"]
            self.assertEqual(m["concurrent_ns"]-s["already_overlapping"], m["net_ns"])
            self.assertLess(m["fixed_order_saved_pct"], 3)
            self.assertLess(m["saved_pct_by_schedule_slowdown_pct"]["1"], 3)


if __name__ == "__main__":
    unittest.main()
