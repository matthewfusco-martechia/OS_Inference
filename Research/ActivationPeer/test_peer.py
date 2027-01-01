"""Synthetic arithmetic examples and public observation tamper checks."""
from pathlib import Path
import runpy
import unittest


D = Path(__file__).resolve().parent
A = runpy.run_path(str(D / "audit.py"))
stages = runpy.run_path(str(D.parent / "ActivationControl/rounding.py"))["stages"]


class Activation(unittest.TestCase):
    def test_masked(self):
        _, earlier, zero_previous = stages(0x3E4E, 0, "FFF")
        _, corrected, zero_current = stages(0x3E4E, 0, "BBB")
        self.assertEqual(zero_current, zero_previous)
        self.assertNotEqual(earlier, corrected)
        self.assertEqual(stages(0x3E4E, 0x3F80, "BBB")[2], corrected)
        self.assertEqual(stages(0x3E4E, 0xBF06, "BBB")[2], 0xBD6C)
        self.assertEqual(stages(0x3E4E, 0xBF06, "FFF")[2], 0xBD6E)

    def test_identity(self):
        for gate in (0, 0x8000, 0xBF80, 0x3F80, 0x4120, 0xC120):
            _, value, product = stages(gate, 0x3F80, "BBB")
            self.assertEqual(value, product)
        self.assertEqual(stages(0x8000, 0x3F80, "BBB")[2], 0x8000)

    def test_grid(self):
        d = A["sizes"]()
        self.assertEqual(d["groups_per_dispatch"], 34816)
        self.assertEqual(d["dispatches"] * d["groups_per_dispatch"] * 128 * 8, 285212672)
        self.assertEqual(d["guarded_bytes"], 2746682624)
        self.assertEqual(d["extra_bytes"], 142607360)
        for k in ("nodes", "rows", "width", "lanes", "elements", "guard"):
            with self.assertRaises(ValueError):
                A["sizes"](**{k: 1})


class Observations(unittest.TestCase):
    def setUp(self):
        self.data, self.prior, self.down = A["evidence"]()
        self.r = self.data["observer"]

    def check(self):
        return A["audit"](self.data, self.prior, self.down)

    def reject(self):
        with self.assertRaises(ValueError):
            self.check()

    def test_stop_stays_unscored(self):
        for k, value in (("arithmetic", True), ("wrapper", 0), ("child", 0), ("supervisor", 0),
                         ("refusal_s", 19.9), ("acceptance_exit", 0), ("output_bytes", 1)):
            self.setUp()
            self.data["stopped"][k] = value
            self.reject()

    def test_no_age_extension(self):
        self.data["sample_age_ns"][-1] = 20_000_000_000
        self.reject()

    def test_cpu_scope(self):
        self.data["source_counts"]["words_per_audit"] -= 1
        self.reject()

    def test_replay(self):
        result = self.check()
        self.assertEqual(result["silu_words"], result["product_words"])
        self.assertEqual(result["silu_words"], 142606336)
        self.assertFalse(result["promotion"])

    def test_replayed_previous_program(self):
        self.r["binary"] = self.prior["native"]["binary"]
        self.reject()

    def test_mixed_library(self):
        self.r["libraries"][-1] = self.r["libraries"][1]
        self.reject()

    def test_missing_scratch(self):
        self.data["coverage"]["extra_bytes"] = 0
        self.reject()

    def test_misbound_role(self):
        self.down["build"]["cast_sha256"] = self.r["libraries"][0]
        self.reject()

    def test_no_direct_comparison(self):
        self.data["direct_bytes_equal"] = False
        self.reject()

    def test_changed_inputs(self):
        self.r["inputs"].reverse()
        self.reject()

    def test_replaced_output(self):
        self.r["wire"] = "7" * 64
        self.reject()

    def test_bad_reap(self):
        self.r["exits"]["reap"] = 1
        self.reject()

    def test_bad_swap(self):
        self.r["swap_delta"][0] = 1
        self.reject()

    def test_overclaim(self):
        self.data["claims"]["internal_register_capture"] = True
        self.reject()


if __name__ == "__main__":
    unittest.main()
