"""Checks against the frozen warm receipts, without the native runtime."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

M = runpy.run_path(str(Path(__file__).with_name("audit.py")))


class Audit(unittest.TestCase):
    def test_partial_counters_cannot_certify_scratch(self):
        for n, public, gaps in ((8192, 6144, 1), (32704, 30720, 6)):
            info = M["review"](n)
            self.assertEqual(info["adapter_status"], "OSC_METRIC_MISSING")
            self.assertIsNone(info["bounds"])
            self.assertEqual(set(info["combined"]), {"00", "01", "10", "11"})
            self.assertEqual(info["warm"]["alone"]["active_change_bytes"], 512 * 46080)
            loaded = [info["warm"][k] for k in ("deadline", "decode")]
            self.assertEqual(sum(r["processes"] for r in loaded), 12)
            self.assertEqual(sum(r["no_sample_during_chat"] for r in loaded), gaps)
            for r in loaded:
                self.assertEqual(r["retained_prefix_bytes"], public * 46080)
                self.assertEqual(r["retained_total_bytes"], (public + 5632) * 46080)
                self.assertEqual(r["active_change_bytes"], 5632 * 46080)
                self.assertGreater(r["sampled_peak_bytes"], r["rss_high_water_bytes"])

    def test_memory_clock_and_state_drift(self):
        label, stamp = M["WARM"][32704]
        data = M["BANK"] / label / "data"
        read = M["BASE"]["read"]
        registry = read(data, "registry.json", stamp)
        plan = read(data, "plan.json", registry["pin"])
        run = read(data, "verified.json", registry["report_sha256"])["runs"][2]
        row = read(data, "02.json", registry["files"]["02.json"])
        M["observe"](row, plan, run, 2)
        for path in (
            ("marker", "after", "active_mlx_bytes"),
            ("marker", "before", "cache_mlx_bytes"),
            ("trace", "sampled_peak_bytes"),
            ("events", 0, "chat", "admission", "held"),
            ("events", 0, "agent_a", "admission", "candidate"),
            ("events", 0, "agent_b", "active_tokens"),
        ):
            with self.subTest(path=path):
                obj = bad = deepcopy(row)
                for k in path[:-1]:
                    obj = obj[k]
                obj[path[-1]] += 1
                with self.assertRaises(ValueError):
                    M["observe"](bad, plan, run, 2)
        with self.assertRaises(ValueError):
            M["observe"](dict(row, ack_ns=row["marker"]["after"]["at_ns"]-1), plan, run, 2)


if __name__ == "__main__":
    unittest.main()
