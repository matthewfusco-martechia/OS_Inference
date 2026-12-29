"""Dependency-free tests. No generated files or private inputs."""
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
m = runpy.run_path(str(HERE/"order.py"))


class VectorOrder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = m["replay"]()

    def test_sealed_result(self):
        saved = (HERE/"report.json").read_bytes()
        self.assertEqual(m["sha256"](saved).hexdigest(),
                         "21749de858e735c940a5cce9843814953a6011c00c3c9bde3908c83d6c472dde")
        self.assertEqual(self.report,json.loads(saved))
        self.assertEqual(self.report["ordered_widths_matching_both"],[])
        self.assertFalse(self.report["eligible_for_release"])

    def test_matches_independent_serial_rounding(self):
        # Separately regenerated using JS Float32Array, Math.imul and Math.fround.
        for name,pin,counts in [
            ("qk128","2d3601d0f40d7da79658767ce91f7d5caeea6a768cca2a17d93209c5559b88e6",
             [(3109,1),(3346,1),(3352,1),(3327,1)]),
            ("proj5120","83de60769de7c4e9a3cc9f54fdb3d89b2f04964bbc168ce469d723705c200f65",
             [(8123,10),(8161,10),(8138,9),(8139,9)])]:
            result = self.report["shapes"][name]
            self.assertIsNone(result["nax_bf16_comparison"])
            self.assertIsNone(result["nax_difference_counts"])
            self.assertEqual(result["policies"]["1"]["fp32_sha256"],pin)
            for width,expected in zip(m["WIDTHS"],[(0,0)]+counts):
                op = result["policies"][str(width)]
                self.assertEqual(op["min_fp32_differences_vs_nax"],1)
                for key,count in zip(("fp32","bf16"),expected):
                    item = op["vs_simulated_serial"][key]
                    self.assertEqual(item["different"],count)
                    self.assertEqual(item["first"] is None,count==0)

    def test_cancellation_and_cast(self):
        # Serial addition loses 1 when adding the third product. In the
        # two-wide tree the third and fourth products cancel first.
        sums = list(m["reduce32"]([1.,0.,2.**24,-2.**24]+[0.]*28,1))
        self.assertEqual(sums,[0]+[0x3f800000]*4)
        self.assertEqual(m["bf16"](0x3f808000),0x3f80)
        self.assertEqual(m["bf16"](0x3f818000),0x3f82)
        self.assertEqual(m["bf16"](0x80000000),0x8000)
        with self.assertRaises(ValueError):
            m["bf16"](0x7fc00000)
        with self.assertRaises(ValueError):
            m["simulate"](32,127,True)

    def test_budget(self):
        cases = self.report["ac_sensitivity"]
        for n,ops,extra in [("8192",237826253783040,(4.71,35.00)),
                            ("32704",1269667216097280,(5.89,35.55))]:
            case = cases[n]["combined"]
            self.assertEqual(case["useful_ops"],ops)
            for pct,actual in zip(("30","60"),extra):
                estimates = case["targets"][pct]["estimates"]
                self.assertLess(estimates[0]["new_resource_tops"],estimates[1]["new_resource_tops"])
                self.assertAlmostEqual(estimates[1]["new_resource_tops"],actual,2)
                for entry in estimates:
                    self.assertAlmostEqual(entry["required_tops"]-entry["effective_tops"],
                                           entry["new_resource_tops"],delta=2.e-5)

    def test_missing_or_corrupt_evidence(self):
        for leaf in m["PINS"]:
            with patch.object(Path,"read_bytes",return_value=b"{}"), self.assertRaises(ValueError):
                m["pinned"](leaf)
        bad = dict(m["inputs"]()["qk128"],dyadic="0"*64)
        with self.assertRaises(ValueError):
            m["evaluate"]("qk128",bad)


if __name__=="__main__":
    unittest.main()
