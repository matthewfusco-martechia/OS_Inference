from pathlib import Path
import runpy
import unittest

r = runpy.run_path(str(Path(__file__).with_name("replay.py")))


class RejectionTests(unittest.TestCase):
    def reject(self, **changes):
        d = r["load"]()
        d.update(changes)
        with self.assertRaises(ValueError):
            r["summary"](d)

    def test_replay(self):
        outcome = r["summary"](r["load"]())
        self.assertEqual(outcome["maximum_observed_bytes"], 10202399872)
        self.assertEqual(outcome["miss_to_reap_us"], 806)
        self.assertFalse(outcome["timing_eligible"])
        self.assertEqual(outcome["verified_answers"], 0)

    def test_no_rescore(self):
        for field, value in (("decision", "pass"), ("event", True), ("fallback", "passed"),
                             ("child_exit", False), ("supervisor_exit", 0), ("wrapper_exit", 0)):
            with self.subTest(field=field):
                self.reject(**{field: value})

    def test_missing_sample(self):
        self.reject(missed_us=[])
        self.reject(missed_us=[100])
        self.reject(attempted=12)
        self.reject(reaped_us=12_000_000)
        self.reject(samples=r["load"]()["samples"][:-1])

    def test_bad_estimate(self):
        for column, value in ((1, 0), (2, 0), (3, 1 << 50), (4, 1 << 50), (5, 0)):
            rows = r["load"]()["samples"]
            rows[-1][column] = value
            self.reject(samples=rows)
        self.reject(observed_peak_bytes=1)

    def test_spacing(self):
        rows = r["load"]()["samples"]
        rows[0][0] = 1_500_001
        self.reject(samples=rows)

    def test_order(self):
        self.reject(phases=[0, 1, 2, 3, 13, 12])
        self.reject(swap_delta=[4, 0])
        self.reject(ac=False)
        self.reject(poststamp_load=[[65, 64], 0])
        self.reject(idle_gpu=[[[99, 99], 16]] * 4)

    def test_distinct_builds(self):
        setup = r["load"]()["compiler"]
        self.reject(compiler=dict(setup, first_supervisor=0))
        self.reject(compiler=dict(setup, same_program_bytes=False))


if __name__ == "__main__":
    unittest.main()
