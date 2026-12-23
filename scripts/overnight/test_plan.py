"""Exercise scheduler and rejection rules on tiny synthetic fixtures. No model or network."""
from pathlib import Path
import importlib.util
import tempfile
import unittest
from unittest.mock import patch


source = Path(__file__).with_name("run_night.py")
if not source.is_file():
    source = Path(__file__).with_name("campaign.py")
spec = importlib.util.spec_from_file_location("night", source)
night = importlib.util.module_from_spec(spec)
spec.loader.exec_module(night)


class PlanTest(unittest.TestCase):
    def test_protocol(self):
        fake_time = [0]
        errors = []
        def simulated(s):
            fake_time[0] += 220
            mode = s["mode"]
            count = 256 if s["phase"] == "holdout" else 64
            seconds = {"history": 7.0, "original": 12.0, "panels": 5.0}.get(mode, 9.0)
            speed = 14.0 if s["decoder"] == "dual" else 10.0
            peak = {"original": 9.0, "columns": 9.5, "compact": 11.0}.get(mode, 14.0)
            state = "active"
            ids = [2] * count
            if mode == "panels":
                state = "deliberate mismatch"
            if mode == "vector":
                ids[-1] += 1
            if mode == "dualvec":
                errors.append(mode)
                raise RuntimeError("Injected worker failure")
            return dict(prompt_sha256="a", token_ids=ids, cache_sha256=state, answer="2", expected=["2"],
                        correct_positions=1, exact_answer=True, prediction_count=count, active_bytes=1,
                        cache_allocated_bytes=1, mlx_revision="pin", binary_sha256="x", ttft_s=seconds,
                        engine_seconds=seconds+(count-1)/speed, decode_tps=speed, peak_gib=peak, late_gib=9)
        def time_read():
            return float(fake_time[0] + 100000)
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(night, "OUT", Path(tmp)), patch.object(night, "sha", lambda path:"x"), \
             patch.object(night, "run_child", simulated), \
             patch.object(night.time, "time", time_read), patch.object(night.time, "monotonic", time_read), \
             patch.object(night.subprocess, "run", return_value=None), patch("builtins.print"):
            run = night.Campaign(150000, "test")
            run.run()
            self.assertEqual(run.final, "complete")
            self.assertGreaterEqual(fake_time[0], night.TARGET_S)
            for n in (night.SHORT, night.LONG):
                rejected = night.rejected(run.rows, n)
                self.assertEqual(rejected, {"panels", "vector", "dualvec"})
                self.assertEqual(run.choices[str(n)], dict(prefill="history", decoder="dual", lean="columns"))
                saved = night.measures(run.rows, "holdout", n)
                self.assertEqual(set(saved), {"grouped", "combined", "columns"})
                self.assertEqual(saved["combined"]["matches"], saved["combined"]["pairs"]*256)
                self.assertTrue(all(r["phase"]=="audit" for r in run.rows if r["mode"] in rejected))
            self.assertEqual(len(errors), 2)
            reloaded = night.Campaign(150000, "test")
            self.assertEqual(reloaded.rows, run.rows)
            self.assertEqual(len(run.rows), len(reloaded.done))
            self.assertTrue((Path(tmp)/"report.md").exists())


if __name__ == "__main__":
    unittest.main()
