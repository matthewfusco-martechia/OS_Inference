"""Small offline checks for the numerical witness, time model and source pins."""
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

D = runpy.run_path(str(Path(__file__).resolve().with_name("attention.py")))


class Attention(unittest.TestCase):
    def test_split(self):
        self.assertEqual(D["split_example"](), dict(ordered_bf16="2d80", split_bf16="0000"))

    def test_matrices(self):
        r = D["report"]()
        # Count each live query's entire causal history, including itself.
        self.assertEqual(r["ops"], sum(range(2045, 32704))*40*39*4*128)
        self.assertEqual(r["scaled_elements"], 128*r["row_updates"])
        self.assertEqual(r["padded_ops"], 4*32*r["scaled_elements"])
        self.assertEqual(r["resident_calls"], 15*39)
        self.assertTrue(26 < r["resident_useful_tops"] < r["projection_useful_tops"] < 31)
        self.assertEqual(r["max_bypass_muls"], 3206164316160)
        self.assertAlmostEqual(r["iid_bypass_pct"], 85.41256207817442)

    def test_budget(self):
        r = D["report"]()
        for key, result in r["transferred_scenarios"].items():
            cost = r["resident_command_s"][key]*r["ac_current_s"]/r["dictionary_profile_s"]
            self.assertAlmostEqual(result["resident_s"], cost)
            g = result["goals"]
            self.assertAlmostEqual(g["30"]["goal_s"], r["ac_current_s"]-cost+cost/g["30"]["required_multiplier"])
            self.assertGreater(g["30"]["required_useful_tops"], max(r["hot_chain_tops"].values()))
            self.assertLess(g["60"]["allowed_resident_s"], 0)
            self.assertIsNone(g["60"]["required_multiplier"])
            self.assertLess(result["helper_gap_s"], g["30"]["gap_s"])

    def test_pin(self):
        with patch.dict(D["PINS"], {D["AC"]: "0"*64}):
            with self.assertRaisesRegex(ValueError, "prior evidence changed"):
                D["report"]()


if __name__ == "__main__":
    unittest.main()
