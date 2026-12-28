"""CPU fixtures for profile order, time domains, memory and pinned replay."""
import copy
from pathlib import Path
import runpy
import unittest


v = runpy.run_path(str(Path(__file__).with_name("project_gpu_verify.py")))
_, controls = v["v"]["archive"]()


def fixture(n):
    row = controls[str(n), "dictionary"].copy()
    body = []
    for i, prefix in enumerate(v["expected"](n, row["cache_allocated_bytes"])):
        body.append(prefix+[100*i+10,100*i+20,100*i,100*i+80,20,3,24,1])
    data = dict(n=n, initial_active=12, peak_active=22, window_ns=100*len(body),
                max_pending=6, counter_sets=1, stage_sampling=True, dispatch_sampling=False,
                traffic_counter_names=0, rows=body)
    return data, row


class ProfileTest(unittest.TestCase):
    def test_intervals(self):
        covered = v["intervals"]([(5,30), (0,10), (3,5), (40,50)])
        self.assertEqual(covered, dict(covered_s=40e-9, gaps_s=10e-9, largest_gap_ms=1e-5, span_s=50e-9))

    def test_layout(self):
        for n, count, chunks, end in ((8192, 1521, 4, 2047), (32704, 5577, 16, 2043)):
            data, row = fixture(n)
            self.assertEqual(data["rows"][-1][:5], [chunks-1,38,9,end,10240*end])
            summary = v["trace_summary"](data, row, row)
            self.assertEqual(summary["matched_predictions"], 64)
            self.assertEqual(summary["commands"], count)
            self.assertEqual(summary["gpu"]["covered_s"], count*80/1e9)
            self.assertEqual(summary["stages"]["expansion"]["count"], (chunks-1)*39)
            self.assertEqual(summary["stages"]["gateUp"]["logical_output_bytes"],
                             39*(n-1)*17408*(4 if n == 8192 else 2))
            self.assertEqual("activation" in summary["stages"], n == 8192)
            self.assertAlmostEqual(sum(s["command_share_pct"] for s in summary["stages"].values()), 100)

    def test_invalid(self):
        base, row = fixture(8192)
        for edit in [
            lambda d: d.update(n=32704),
            lambda d: d.update(peak_active=1),
            lambda d: d.update(counter_sets=True),
            lambda d: d.update(extra=1),
            lambda d: d["rows"].pop(),
            lambda d: d["rows"][0].__setitem__(2, 1),
            lambda d: d["rows"][0].__setitem__(4, 1),
            lambda d: d["rows"][0].__setitem__(7, 1),
            lambda d: d["rows"][0].__setitem__(8, 0),
            lambda d: d["rows"][1].__setitem__(12, 101),
            lambda d: d["rows"][-1].__setitem__(3, 2048),
        ]:
            data = copy.deepcopy(base)
            edit(data)
            with self.assertRaises(ValueError):
                v["trace_summary"](data, row, row)


if __name__ == "__main__":
    unittest.main()
