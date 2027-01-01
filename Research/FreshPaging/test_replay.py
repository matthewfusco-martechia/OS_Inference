import copy
import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).parent
R = runpy.run_path(str(HERE / "replay.py"))
BLOB = (HERE / "observed.json").read_bytes()


class Paging(unittest.TestCase):
    def setUp(self):
        self.row = json.loads(BLOB)

    def reject(self, **items):
        with self.assertRaises(ValueError):
            R["inspect"](dict(self.row, **items))

    def test_hold_only(self):
        result = R["replay"](BLOB)
        self.assertEqual(result["decision"], "hold_fresh_paging")
        self.assertEqual(result["observed_high_bytes"], 10_166_076_376)
        self.assertEqual(result["wired_page_range"], [217756, 217970])
        self.assertEqual(result["final_observation_to_cleanup_ns"], 768643416)
        self.assertFalse(any(result[x] for x in
                             ("timed", "memory_qualified", "can_continue", "fallback_launch", "verified")))

    def test_digest(self):
        for raw in (BLOB[:-1], BLOB + b"\n", BLOB.replace(b"217970", b"217969")):
            with self.assertRaises(ValueError):
                R["replay"](raw)

    def test_no_splicing(self):
        for key in R["MISSING"]:
            self.reject(**{key: 1})
        for key in ("fallback", "interval_started"):
            self.reject(**{key: True})
        self.reject(accepted=1)
        self.reject(accepted=False)
        self.reject(extra=True)

    def test_closure(self):
        for key in ("child", "wrapper", "supervisor"):
            self.reject(**{key: 0})
        self.reject(reviewer=1)
        self.reject(position=1)
        self.reject(reason="gpu")
        self.reject(markers=[0, 1, 2, 3, 4, 5])
        self.reject(markers=[False, 1, 2, 3])

    def test_paging(self):
        for pair in ([0, 36], [0, 0], [36, 1], [36, False], [-1, 0]):
            self.reject(swap_delta=pair)

    def test_admission(self):
        self.reject(cpu_idle=[[65, 64]] * 5)
        self.reject(gpu=[0, 0, 0, 0, 16])
        self.reject(window_free_pct=[33, 31])
        self.reject(wired_pages=self.row["wired_pages"][:-1])

    def test_coverage(self):
        rows = self.row["samples"]
        self.reject(samples=rows[1:])
        self.reject(samples=rows[::-1])
        self.reject(cleanup_end_ns=rows[-1][1] + 1_500_000_001)
        self.reject(cleanup_end_ns=rows[-1][1])

    def test_each_counter(self):
        for column, val in [(0, 0), (1, 1_500_000_001), (2, 1), (3, 12 << 30),
                            (4, -1), (5, 12 << 30), (6, 1)]:
            samples = copy.deepcopy(self.row["samples"])
            samples[0][column] = val
            self.reject(samples=samples)

    def test_higher_wired_estimate(self):
        samples = self.row["samples"]
        samples[3][3] = 11 << 30
        self.assertEqual(R["inspect"](self.row)["observed_high_bytes"], 11 << 30)

    def test_under_limit_still_on_hold(self):
        row = self.row
        row["samples"][0][4] = row["samples"][0][2]
        self.assertFalse(R["inspect"](row)["memory_qualified"])


if __name__ == "__main__":
    unittest.main()
