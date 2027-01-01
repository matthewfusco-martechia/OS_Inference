from pathlib import Path
import runpy
import unittest

C = runpy.run_path(str(Path(__file__).with_name("check_04.py")))
analyze, record = C["analyze"], C["record"]


class Startup(unittest.TestCase):
    def test_aggregate(self):
        self.assertEqual(analyze(record()), dict(
            decision="hold", comparison="partial", sampled_bytes_04=10075767888,
            sampled_bytes_03=9786000320, max_gap_ns=1058256000,
            nonmapped_change_04_vs_01=367149248, nonmapped_change_04_vs_03=361103504,
            combined_counter_max=9764864, swap_in_bytes_per_attempt=65536,
            owner_known=False, verified_answers=0, latency_eligible=False))

    def test_refuse_claims(self):
        for change in (dict(exit=0), dict(outer=True), dict(wrapper=0), dict(event=True),
                       dict(guard="memory"), dict(fallback="verified"), dict(elapsed_ns=1),
                       dict(system_pages={"in": 0, "out": 4}), dict(same_executable_as_03=False),
                       dict(admission_delta={"in": False, "out": 0})):
            with self.assertRaises(ValueError):
                analyze(dict(record(), **change))

    def test_admission(self):
        for key, field in (("prelaunch", "gpu_busy"), ("post_sweep", "elapsed_ns"),
                           ("post_sweep", "observations")):
            data = record()
            data[key][field] += 1
            with self.assertRaises(ValueError):
                analyze(data)

    def test_counter_and_sample_errors(self):
        for i, col, value in ((1, 0, 0), (1, 0, 2950000), (1, 5, 0),
                              (2, 3, True), (2, 4, 0), (2, 2, 12 << 30)):
            data = record()
            data["observations"][i][col] = value
            with self.assertRaises(ValueError):
                analyze(data)
        data = record()
        data["observations"].pop()
        with self.assertRaises(ValueError):
            analyze(data)

    def test_historical_sample_is_not_a_matched_control(self):
        for k in (0, 4):
            data = record()
            data["historical_third_observation"][k] //= 2
            with self.assertRaises(ValueError):
                analyze(data)


if __name__ == "__main__":
    unittest.main()
