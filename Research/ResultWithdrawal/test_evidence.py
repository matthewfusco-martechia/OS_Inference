"""Replay both published aggregates with the same synthetic schedules."""
import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent


class Evidence(unittest.TestCase):
    def test_pipe_capture(self):
        actual = list(runpy.run_path(str(HERE / "owner.py"))["demo"]())
        self.assertEqual(json.dumps(actual, indent=2) + "\n", (HERE / "pipe.json").read_text())
        violations = [r for r in actual if r["visible_after_ack"]]
        self.assertEqual(len(violations), 4)
        for r in violations:
            self.assertEqual(r["accepted"], 0)
            self.assertEqual(r["queued_at_ack"], 1)
            self.assertLess(r["events"].index("acknowledged"), r["events"].index("discarded"))

    def test_dispositions(self):
        actual = runpy.run_path(str(HERE / "handshake.py"))["evidence"]()
        self.assertEqual(json.dumps(actual, indent=2, sort_keys=True) + "\n", (HERE / "drain.json").read_text())
        for name, row in actual["schedules"].items():
            if not row["acknowledged"]:
                continue
            self.assertIsNone(row["hold"])
            self.assertEqual(row["queued"] + row["receiver_buffer"], 0)
            self.assertEqual(row["emitted"], row["discarded"] + row["used"])
            for action in ("effective", "used", "discarded", "dequeued"):
                if action in row["events"]:
                    self.assertLess(row["events"].index(action), row["events"].index("acknowledged"))
            self.assertEqual(row.get("untracked_copy_visible_after_ack", 0), int(name == "copy"))


if __name__ == "__main__":
    unittest.main()
