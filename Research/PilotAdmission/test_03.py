import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_03 import analyze, record


class TestRefusal(unittest.TestCase):
    def test_admission_pass_does_not_qualify_run(self):
        self.assertEqual(analyze(record()), {
            "decision": "hold", "sampled_bytes": 9786000320, "longest_gap_ns": 1042430000,
            "additional_swap_in_bytes": 65536, "verified_answers": 0, "latency_eligible": False,
        })

    def test_refuse_invalid_measurements(self):
        for index, value in ((0, 0), (0, 1500001), (3, 0), (4, 0), (4, 2**45), (2, 12 * 2**30)):
            r = record()
            r["observations"][0][index] = value
            with self.assertRaises(ValueError):
                analyze(r)
        r = record()
        r["observations"].pop(1)
        with self.assertRaises(ValueError):
            analyze(r)

    def test_reject_claims_and_crossed_swap_counters(self):
        for patch in (dict(system_pages={"in": 0, "out": 4}), dict(system_pages={"in": 0, "out": 0}),
                      dict(outer=True), dict(exit=0), dict(event=True), dict(fallback="passed")):
            with self.assertRaises(ValueError):
                analyze(dict(record(), **patch))


if __name__ == "__main__":
    unittest.main()
