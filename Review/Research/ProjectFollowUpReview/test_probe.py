"""Only archived JSON, generated source strings and synthetic host timings."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest


P = runpy.run_path(str(Path(__file__).with_name("probe.py")))
S = P["S"]


def fixture():
    _, ref, host = P["archives"]()
    plan = P["plan"]("b" * 64, host)
    rows = []
    for index, arm in enumerate(P["ORDER"]):
        row = deepcopy(ref)
        row.pop("peak_rss_bytes")
        if arm == "phase":
            for i, turn in enumerate([row, row["warm"]]):
                n = round(turn["ttft_s"] * 1e9)
                times = dict(zip(S.MARKS, range(1, len(S.MARKS) + 1)))
                times.update(predicted=n-40, cache=n-20, buffers=n-10, native_return=n+10**9)
                turn["phase"] = dict(zip(S.GEOMETRY, P["GEOMETRY"][i]), elapsed_ns=times)
                turn["memory"] = dict.fromkeys(S.MEMORY, 100 + i)
        base = (1 + index) * 50 * 10**9
        def boundary(n):
            return dict(swapouts_pages=9, unix_ns=n, monotonic_ns=n, power="AC Power")
        rows.append(dict(index=index, arm=arm, pin="p", binary=plan["binaries"][arm],
                         stable=True, start=boundary(base), end=boundary(base + 32 * 10**9),
                         ac_observations=5, result=row))
    return rows, plan, "p", ref


class TestProbe(unittest.TestCase):
    def test_archive(self):
        summary, ref, _ = P["archives"]()
        self.assertEqual([x["original_gate"] for x in summary.values()], [True, True, False])
        self.assertAlmostEqual(summary["aligned"]["visible_ms"], 424.070541)
        self.assertEqual(ref["warm"]["prompt_tokens"] - ref["warm"]["reused_tokens"], 26)
        self.assertEqual(ref["kv_allocated_bytes"], 17664 * 40 * 8 * 128 * 4)

    def test_source(self):
        kit = S.ROOT / "Apps/BaselineBench/Sources"
        if not (kit / "OscillaSessionKit/PromptReader.swift").exists():
            self.skipTest("source checkout optional for replay")
        data = {k: (kit / k).read_bytes() for k in S.SOURCE}
        if {k: P["sha256"](v).hexdigest() for k, v in data.items()} != S.SOURCE:
            kit = S.BENCH / "Sources"
            data = {k: (kit / k).read_bytes() for k in S.SOURCE}
        rendered = S.render(data)
        reader = rendered["PromptReader.swift"]
        for key in S.MARKS[1:]:
            self.assertEqual(reader.count(("probe." + key + " = ").encode()), 1)
        for call in (b"eval(", b"asyncEval(", b"osc_generate(", b"argMax("):
            self.assertEqual(reader.count(call), data["OscillaSessionKit/PromptReader.swift"].count(call))
        self.assertIn(b'OS_FOLLOW_PHASE', rendered["Command.swift"])
        data["oscilla/Command.swift"] += b"\n"
        with self.assertRaises(ValueError):
            S.render(data)

    def test_localization_only(self):
        report = P["review"](*fixture())
        self.assertFalse(report["original_aligned_pass"])
        a, b, c = report["observations"]
        self.assertNotIn("warm_ms", b)
        self.assertEqual(a["warm_ms"], c["warm_ms"])
        parts = a["warm_ms"]
        self.assertAlmostEqual(sum(parts.values()) - parts["native_return"], a["visible_ms"])
        self.assertEqual(a["post_turn_delta"]["faults"], 1)

    def test_reject_drift(self):
        for path, replacement in [
            (("result", "warm", "token_ids"), [15222]),
            (("result", "warm", "reused_tokens"), 16384),
            (("result", "warm", "continuation_ids"), []),
            (("result", "warm", "kv_bits"), 4),
            (("result", "warm", "phase", "remaining_rows"), 1),
            (("result", "warm", "phase", "capacity_before"), 17408),
            (("result", "warm", "phase", "elapsed_ns", "buffers"), 425000000),
            (("result", "phase", "elapsed_ns", "native_return"), 22926900000),
            (("result", "warm", "memory", "pageins"), 1),
            (("arm",), "stock"), (("index",), 2), (("pin",), "q"),
            (("stable",), False), (("end", "power"), "Battery Power"),
            (("binary",), S.STOCK_PIN), (("end", "swapouts_pages"), 10),
        ]:
            with self.subTest(path=path):
                rows, *args = fixture()
                target = rows[0]
                for name in path[:-1]:
                    target = target[name]
                target[path[-1]] = replacement
                with self.assertRaises(ValueError):
                    P["review"](rows, *args)

    def test_no_stock_phases_or_retry(self):
        rows, *args = fixture()
        for bad in (rows[:2], rows + rows[:1], rows[::-1]):
            with self.assertRaises(ValueError):
                P["review"](bad, *args)
        rows[1]["result"] = rows[0]["result"]
        with self.assertRaises(ValueError):
            P["review"](rows, *args)


if __name__ == "__main__":
    unittest.main()
