import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

module = runpy.run_path(str(Path(__file__).with_name("pressure.py")))
load, analyze = module["load"], module["analyze"]


class Pressure(unittest.TestCase):
    def setUp(self):
        self.foot, self.tight = load()

    def reject(self, reason):
        with self.assertRaisesRegex(ValueError, reason):
            analyze(self.foot, self.tight)

    def test_replay(self):
        rows = analyze(self.foot, self.tight)
        self.assertEqual([r["correct_fields"] for r in rows], [8, 7, 0, 4])
        self.assertEqual([r["current"]["conditional_ceiling"] for r in rows],
                         [1886110752 - 1880229544, 1905640480 - 1888601768,
                          3404366880 - 3207006584, 3395863752 - 3197273336])
        self.assertEqual([r["tight_minus_stock"]["allocated_bytes"] for r in rows],
                         [-47185920] * 4)
        self.assertEqual(rows[0]["tight_minus_stock"]["lifetime_rss"], 3211264)

    def test_digest(self):
        with patch.object(Path, "read_bytes", return_value=b"{}"):
            with self.assertRaisesRegex(ValueError, "digest"):
                load()

    def test_partial(self):
        self.foot["rows"].pop()
        self.reject("incomplete")

    def test_duplicate_arm(self):
        self.tight["rows"][1]["tight_request"] = 0
        self.reject("pair")

    def test_wrong_capacity(self):
        self.tight["rows"][1]["pitch"] += 512
        self.reject("capacity")

    def test_mismatched_state(self):
        self.tight["rows"][1]["active_sha256"] = "0" * 64
        self.reject("active_sha256")

    def test_late_peak(self):
        self.foot["rows"][0]["memory"]["phase_counters"]["scope_exit"]["footprint_peak"] += 1
        self.reject("footprint peak")

    def test_interval(self):
        self.foot["rows"][0]["memory"]["intervals"]["multirow"]["mlx_above_endpoints"] += 1
        self.reject("MLX interval")

    def test_later_tie_eliminates_headroom(self):
        phase = self.foot["rows"][0]["memory"]["phase_counters"]["serialized"]
        phase["footprint"] = phase["footprint_peak"]
        self.assertEqual(analyze(self.foot, self.tight)[0]["original"]["conditional_ceiling"], 0)


if __name__ == "__main__":
    unittest.main()
