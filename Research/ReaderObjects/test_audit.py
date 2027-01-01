import copy
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).parent
MODULE = runpy.run_path(str(ROOT / "audit.py"))
RAW = (ROOT / "observed.json").read_bytes()
DATA = MODULE["read"](RAW)
review = MODULE["review"]


class CheckObjects(unittest.TestCase):
    def test_observed(self):
        self.assertEqual(review(DATA), dict(pairs=6, bytes_per_batch=164144,
                                          model_eligible=False, inference_measured=False))

    def test_pin(self):
        with self.assertRaises(ValueError):
            MODULE["read"](RAW + b" ")

    def test_missing_or_crossed(self):
        rows = DATA["units"]
        for other in (rows[:-1], rows[6:] + rows[:6], rows + rows[-1:]):
            with self.assertRaises(ValueError):
                review(dict(DATA, units=other))

    def test_each_comparison(self):
        for i in range(12):
            for field, value in ((8, False), (9, False), (2, False), (3, 50),
                                 (5, 1), (7, 0), (6, 0)):
                data = copy.deepcopy(DATA)
                data["units"][i][field] = value
                with self.assertRaises(ValueError):
                    review(data)

    def test_changed_size(self):
        data = copy.deepcopy(DATA)
        data["units"][9][4] += 1
        with self.assertRaises(ValueError):
            review(data)

    def test_resource_closure(self):
        for key, bad in (("swap_change", [1, 0]), ("guard_samples", 28),
                         ("total_ns", 60_000_000_000), ("gpu", [90, 0, 0]),
                         ("exits", [0, 1, 0]), ("wired_range", [205000, 207000]),
                         ("final_load", []), ("first_summary", "no errors")):
            with self.assertRaises(ValueError):
                review(dict(DATA, **{key: bad}))

    def test_scope(self):
        for key in ("link", "launched", "model", "timing", "promote", "other"):
            with self.assertRaises(ValueError):
                review(dict(DATA, **{key: True}))
