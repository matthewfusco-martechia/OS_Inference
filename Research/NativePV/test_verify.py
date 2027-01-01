from copy import deepcopy
from pathlib import Path
import runpy
import unittest

v = runpy.run_path(str(Path(__file__).with_name("verify.py")))
row = v["recorded"]()


class Capture(unittest.TestCase):
    def test_scope(self):
        outcome = v["verify"](row)
        self.assertFalse(outcome["timing"] or outcome["service"] or outcome["physical_reexecution"])
        self.assertEqual(outcome["exact"], row["decision"] == "pass_fragment_only")

    def test_ledger(self):
        for path, value in [
                (("guards", "peak_sampled_bytes"), 0), (("exits", "wrapper"), False),
                (("source", "metal"), row["source"]["metal_base"]), (("scope", "model"), True),
                (("counts", "pv"), -1), (("build", "commands"), 2)]:
            bad = deepcopy(row)
            bad[path[0]][path[1]] = value
            with self.assertRaises(ValueError):
                v["verify"](bad)

    def test_guards(self):
        for key, value in [("idle_pct", [[64, 99]] * 4), ("gpu_pct", [0, 0, 16, 0]),
                           ("swapouts_delta", 1), ("swapins_delta", 1), ("process_bytes", [12 << 30]),
                           ("sample_offset_s", [1.75, 1.8, 1.95])]:
            bad = deepcopy(row)
            bad["guards"][key] = value
            with self.assertRaises(ValueError):
                v["F"]["validate_guards"](bad)
        for name in row["exits"]:
            bad = deepcopy(row)
            bad["exits"][name] = 1
            with self.assertRaises(ValueError):
                v["F"]["validate_guards"](bad)

    def test_each_range(self):
        expected = v["F"]["inputs"]()[1][1]
        for idx, field in [(0, "qk"), (65536, "pv"), (98304, "pv"),
                           (524288, "bf16"), (524544, "poison")]:
            payload = bytearray(expected)
            payload[idx] ^= 1
            primary = v["F"]["A"]["score"](bytes(payload))
            independent = v["F"]["B"]["score"](bytes(payload))
            self.assertEqual(primary["different"], independent["counts"])
            self.assertEqual(primary["first"]["stage"], field)
            self.assertEqual(primary["different"][field], 1)

    def test_preserve_first_failures(self):
        previous = v["F"]["recorded"]()
        self.assertEqual(previous["control"]["counts"]["pv"], 63429)
        self.assertEqual(previous["correction"]["counts"]["pv"], 64500)
        self.assertFalse(previous["prior_stop"]["child"])


if __name__ == "__main__":
    unittest.main()
