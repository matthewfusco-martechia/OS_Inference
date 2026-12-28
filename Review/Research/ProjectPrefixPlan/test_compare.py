"""Standard-library tests against the frozen ProjectLengthMix evidence."""
from pathlib import Path
import runpy
import sys
import unittest

HERE = Path(__file__).resolve().parent
api = runpy.run_path(str(HERE / "compare.py"))
plan, hit, cost, width = [api[key] for key in ("plan", "hit", "cost", "width")]
variants = ("fixed", "balanced_private")


class Plans(unittest.TestCase):
    def test_canonical_lists_and_same_width_intervals(self):
        for base, cap, w in [(8192, 6144, 2048), (32704, 30660, 2044)]:
            for kind in api["PROFILES"]:
                for delta in (0, 1):
                    p = plan(base + delta, cap, kind)
                    self.assertEqual(p.pieces, (w,) * (cap // w) + (w - 1 + delta,))
                    self.assertEqual(p.published, cap)
            for n in range(cap + 1, 131072 - 64 + 1):
                if width(n - 1) == w:
                    old = plan(n, cap)
                    for kind in variants:
                        self.assertEqual(plan(n, cap, kind).pieces, old.pieces)

    def test_coverage_and_barrier(self):
        for cap in (6144, 30660):
            for kind in variants:
                first = plan(cap + 1, cap, kind)
                self.assertEqual(sum(first.pieces), cap)
                for extra in range(1, 4099):
                    p = plan(cap + extra, cap, kind)
                    self.assertEqual(p.pieces[:len(first.pieces)], first.pieces)
                    self.assertEqual(sum(p.pieces) + 1, cap + extra)
                    self.assertTrue(all(0 < piece <= 2048 for piece in p.pieces))
                    self.assertEqual(hit(first, p, cap, cap), cap)

    def test_no_crossing_or_mixing(self):
        for kind in variants:
            a = plan(32704, 30660, kind)
            b = plan(32768, 30660, kind)
            for changed, expected in [(0, 0), (2043, 0), (2044, 2044), (14308, 14308),
                                      (16351, 14308), (16352, 16352), (30659, 28616),
                                      (30660, 30660), (32704, 30660)]:
                self.assertEqual(hit(a, b, changed, 32704), expected)
                self.assertEqual(hit(a, b, 32704, changed), expected)
            self.assertEqual(hit(a, b, 32704, 30660, same_scope=False), 0)
            self.assertEqual(hit(a, plan(32704, 30660), 30660, 30660), 0)
            self.assertEqual(hit(a, plan(32704, 6144, kind), 6144, 6144), 0)
        self.assertEqual(hit(plan(32704, 30660), plan(32706, 30660), 30660, 30660), 0)

    def test_overflow_chunks(self):
        for n, cap, w, private in [(8199, 6144, 2048, (1027, 1027)),
                                    (32711, 30660, 2044, (1025, 1025))]:
            prefix = (w,) * (cap // w)
            self.assertEqual(plan(n, cap, "fixed").pieces, prefix + (w, 6))
            self.assertEqual(plan(n, cap, "balanced_private").pieces, prefix + private)
        self.assertEqual(plan(32707, 30660, "balanced_private").pieces[-1], 2046)
        self.assertEqual(plan(32707, 30660, "fixed").pieces[-1], 2)

    def test_buffer_charges(self):
        mib = 1 << 20
        for kind in variants:
            ticket = cost(plan(30696, 30660, kind), plan(30738, 30660, kind))
            self.assertEqual(ticket.private, 78)
            self.assertEqual(ticket.public_again, 0)
            self.assertEqual(ticket.forwards, 2)
            self.assertEqual([b / mib for b in (ticket.seed, ticket.pair, ticket.replace, ticket.retained)],
                             [1575, 1530, 1552.5, 1417.5])
            notes = cost(plan(32704, 30660, kind), plan(32705, 30660, kind))
            self.assertEqual(notes.pair / mib, 1710)
            self.assertEqual(notes.replace / mib, 1822.5)
        miss = cost(plan(32704, 30660), plan(32768, 30660))
        self.assertEqual(miss.pair / mib, 3060)

    def test_current_position_count(self):
        def starts(p):
            current = 0
            for length in p.pieces:
                yield from [current] * length
                current += length
        for n in (6177, 8192, 8193, 8199, 8209):
            old = plan(n, 6144)
            for kind in variants:
                p = plan(n, 6144, kind)
                count = sum(x != y for x, y in zip(starts(p), starts(old)))
                self.assertEqual(api["changed_positions"](old, p), count)

    def test_invalid(self):
        for n, cap, profile in [(8192, 6143, "fixed"), (8192, True, "balanced"),
                                (6144, 6144, "balanced_private"), (8192, 6144, "other"),
                                (131009, 30660, "fixed"), (8192.0, 6144, "balanced")]:
            with self.assertRaises(ValueError):
                plan(n, cap, profile)
        with self.assertRaises(ValueError):
            api["compare"](RAW + b" ")

    def test_reference(self):
        report = api["compare"](RAW)
        self.assertEqual(report["comparisons"], 1090)
        self.assertEqual(api["encode"](report), (HERE / "reference.json").read_bytes())
        layouts = report["layouts"]
        self.assertEqual([x["policies"]["balanced"]["matches"] for x in layouts], [16, 20, 74, 78])
        for kind in variants:
            for layout in layouts:
                data = layout["policies"][kind]
                for key in ("matches", "full_matches", "admissions", "replacements"):
                    self.assertEqual(data[key], 240)
                self.assertEqual(data["common_b_private_ids"],
                                 layout["policies"]["balanced"]["common_b_private_ids"])
            self.assertEqual(sum(x["policies"][kind]["changed_lists"] for x in layouts), 114)
        self.assertEqual(sum(x["policies"]["fixed"]["below_32"] for x in layouts), 12)
        self.assertEqual(sum(x["policies"]["balanced_private"]["below_32"] for x in layouts), 0)


if __name__ == "__main__":
    RAW = Path(sys.argv.pop(1)).read_bytes()
    unittest.main()
