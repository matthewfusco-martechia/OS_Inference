from pathlib import Path
import runpy
import unittest

api = runpy.run_path(str(Path(__file__).with_name("check.py")))
observe = api["observe"]


def counter(n, wired=0):
    return dict(dirty_bytes=n, swapped_or_compressed_bytes=0, clean_bytes=0,
                reclaimable_bytes=0, wired_bytes=wired, resident_bytes=n)


def sample(n=100):
    return dict(seconds=.2, rows={"TOTAL": counter(n, 40), "mapped file": counter(10, 30)})


class Footprint(unittest.TestCase):
    def test_total_only_reproduces_original_rejection(self):
        # Same field presence as the observed rejection. All numbers are synthetic.
        row = dict(seconds=.2, rows={"TOTAL": counter(100)})
        with self.assertRaisesRegex(ValueError, "missing or unexpected memory counters"):
            api["estimate"](row)
        with self.assertRaisesRegex(ValueError, "^missing mapped file$") as err:
            observe(row, lambda _: self.fail("incomplete sample reached estimator"))
        self.assertIs(type(err.exception), ValueError)
        self.assertEqual(set(row["rows"]), {"TOTAL"})

    def test_adjustment(self):
        self.assertEqual(observe(sample(), lambda _: 120), 120)

    def test_disagreement(self):
        for n in [100, 120., True]:
            with self.assertRaisesRegex(ValueError, "disagree"):
                observe(sample(), lambda _: n)

    def test_bad_count(self):
        row = sample()
        row["rows"]["mapped file"] = counter(101)
        with self.assertRaisesRegex(ValueError, "invalid memory counters"):
            observe(row, lambda _: 100)

    def test_limit_includes_adjustment(self):
        cap = 12 << 30
        with self.assertRaisesRegex(ValueError, "memory limit"):
            observe(sample(cap-20), lambda _: cap)
        self.assertEqual(observe(sample(cap-21), lambda _: cap-1), cap-1)

    def test_missing_total(self):
        row = sample()
        del row["rows"]["TOTAL"]
        with self.assertRaisesRegex(ValueError, "missing total"):
            observe(row, lambda _: 1)

    def test_clock(self):
        for t in [True, -1, float("nan"), float("inf"), 121]:
            with self.assertRaisesRegex(ValueError, "sample time"):
                observe(dict(sample(), seconds=t), lambda _: 120)

    def test_unexpected_counter(self):
        s = sample()
        s["rows"]["unexpected"] = counter(1)
        with self.assertRaisesRegex(ValueError, "invalid memory counters"):
            observe(s, lambda _: 120)


if __name__ == "__main__":
    unittest.main()
