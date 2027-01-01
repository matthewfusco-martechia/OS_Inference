"""Claim boundaries and mutation checks on the recorded aggregate."""
from pathlib import Path
import json
import runpy
import unittest

HERE = Path(__file__).resolve().parent
CHECK = runpy.run_path(str(HERE / "replay.py"))


class TestObservation(unittest.TestCase):
    def sample(self):
        return json.loads((HERE / "observed.json").read_bytes())

    def test_observed(self):
        self.assertEqual(CHECK["replay"](), "exchange_fixture_only")

    def test_missing_fields(self):
        for k in self.sample():
            example = self.sample()
            del example[k]
            self.assertRaises(ValueError, CHECK["validate"], example)

    def test_receipts(self):
        for k in ("supervisor_exit", "compiler_exit", "worker_exit", "wrapper_exit", "replay_exit",
                  "compiler_output_bytes", "worker_stderr_bytes", "swap_in_delta", "swap_out_delta"):
            for value in (1, False):
                case = self.sample()
                case[k] = value
                self.assertRaises(ValueError, CHECK["validate"], case)

    def test_eligibility(self):
        for k in self.sample()["claim"]:
            example = self.sample()
            example["claim"][k] = True
            self.assertRaises(ValueError, CHECK["validate"], example)

    def test_admission(self):
        for k, v in (("admission_gpu_pct", [0, 16]), ("admission_idle_pct", [64, 99]),
                     ("minimum_free_pct", 31), ("guard_checks", 8)):
            example = self.sample()
            example[k] = v
            self.assertRaises(ValueError, CHECK["validate"], example)

    def test_content(self):
        for k in self.sample()["observed"]:
            example = self.sample()
            example["observed"][k] = "0" * 64
            self.assertRaises(ValueError, CHECK["validate"], example)

    def test_time_or_process_conflict(self):
        for k, sub, val in (("events_ns", "deadline", 1), ("events_ns", "handoff", 1),
                            ("status", "group_live", True), ("status", "cancelled", True),
                            ("status", "reaped", -15), ("status", "diagnostic_eof", False)):
            example = self.sample()
            example[k][sub] = val
            self.assertRaises(ValueError, CHECK["validate"], example)


if __name__ == "__main__":
    unittest.main()
