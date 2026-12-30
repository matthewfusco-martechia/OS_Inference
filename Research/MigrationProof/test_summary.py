"""Compare the aggregate migration evidence to the existing public fresh reference."""
import hashlib
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
CONTROL = HERE.parents[1]/"Review/docs/prefill/project-cycle/evidence/v9-8192/8192-controls/results.jsonl"
CONTROL_SHA = "7ed9b644691e302bae4ba3e61a4691bd64532b81e4f617813b9b40e054531cf3"


class Migration(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((HERE/"summary.json").read_bytes())
        raw = CONTROL.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), CONTROL_SHA)
        self.control = json.loads(raw.splitlines()[0])
        self.fresh, self.restore = self.report["rows"]

    def test_both_streams(self):
        ids = self.control["ids"]
        self.assertEqual(len(ids), 64)
        digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        for row in self.report["rows"]:
            self.assertEqual(row["ids_sha256"], digest)
            self.assertEqual(row["id_count"], len(ids))
            self.assertEqual(row["processed"], 8192)
            self.assertEqual(row["reused"], 0)

    def test_active_state(self):
        for row in self.report["rows"]:
            self.assertEqual(row["cache_sha256"], self.control["cache_sha256"])
            self.assertEqual(row["cache_bytes"], (8192 + 63) * 46080)
            self.assertEqual(row["cache_bytes"], self.control["cache_bytes"])
        self.assertEqual(self.fresh["allocated_bytes"], 9728 * 46080)
        self.assertEqual(self.restore["allocated_bytes"], 8704 * 46080)

    def test_route(self):
        self.assertEqual((self.fresh["route"], self.fresh["reason"]), ("fresh", ""))
        self.assertEqual((self.restore["route"], self.restore["reason"]),
                         ("fallback", "archive unavailable or rejected"))

    def test_observation(self):
        self.assertEqual([r["missed_exit"] for r in self.report["rows"]], [1, 0])
        self.assertEqual([r["samples"] for r in self.report["rows"]], [12, 15])
        for row in self.report["rows"]:
            self.assertEqual(row["swap_delta"], 0)
            self.assertLess(0, row["sampled_peak_bytes"])
            self.assertLess(row["sampled_peak_bytes"], 12 << 30)

    def test_unlaunched(self):
        self.assertEqual(self.report["attention"], dict(phase="load", launched=False,
                         exit_code=None, outer_exit=1, reason="swap", output_bytes=0,
                         samples=0, spent=True))
        self.assertIs(self.report["release"], False)
        self.assertIs(self.report["latency"], False)


if __name__ == "__main__":
    unittest.main()
