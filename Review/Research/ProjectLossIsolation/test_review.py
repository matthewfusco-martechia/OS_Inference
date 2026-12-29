"""Synthetic mutations and pinned, completed public controls only."""
from copy import deepcopy
from pathlib import Path
import json
import runpy
import unittest
from unittest.mock import patch

S = runpy.run_path(str(Path(__file__).with_name("review.py")))
BANK = S["A"]["BANK"]


class Counterexamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = S["published"](BANK)

    def test_witnesses(self):
        r = S["analyze"](self.data)
        self.assertEqual(r["g64_first_digit"]["previous_differences"],[])
        self.assertEqual(r["g64_first_digit"]["equal_suffix_to_limit"],51)
        for field,x,y in (("k32_birch",9,27),("k32_boundary",35,20)):
            self.assertEqual(r[field]["equal_immediate_history"],x)
            self.assertEqual(r[field]["trailing_equal_prompt_ids"],y)
        self.assertTrue(r["k32_birch"]["same_completed_set"])
        self.assertFalse(r["k32_boundary"]["same_completed_set"])
        self.assertEqual(r["assisted_only"]["equal_immediate_history"],36)
        self.assertFalse(r["changes_scores"])

    def test_budget_bound(self):
        r = S["analyze"](self.data)
        for k,b in r["budget"].items():
            if k.startswith("g64"):
                self.assertEqual((b["first_blocks_eight_plus_stop"],b["first_blocks_eight"]),(22,23))
                self.assertIsNone(b["stop"])
            else:
                self.assertIsNone(b["first_blocks_eight"])
                self.assertEqual(b["minimum_preserving_visible_prefix"],55)
        # A grammar-only test. All 8 arbitrary numbers fit with a 9-ID preamble,
        # but a tenth preamble ID excludes the last digit.
        digits = S["bare"](["Elm"]*8)
        self.assertIsNone(S["bound"]([39]*9+digits)["first_blocks_eight"])
        self.assertEqual(S["bound"]([39]*10+digits[:-1])["first_blocks_eight"],9)
        with self.assertRaises(ValueError):
            S["bound"]([15,220]+[39]*62)

    def test_post_stop_never_reenters(self):
        x = self.data["order-01"][2][1]["token_ids"]
        y = x[:49]+[22]*15
        self.assertEqual(S["bound"](x),S["bound"](y))
        with self.assertRaises(ValueError):
            S["compare"](x,y,49)
        with self.assertRaises(ValueError):
            S["compare"](y,y,48)

    def test_wrong_earlier_digit_changes_the_question(self):
        plan,_,rows,_ = deepcopy(self.data["order-01"])
        rows[5]["token_ids"][19] += 1
        with self.assertRaisesRegex(ValueError,"prior field"):
            S["contrast"](plan,rows,1,5,42,6)

    def test_crossed_order_and_raw_control_drift(self):
        for key,i,j in (("order-01",1,60),("order-01",2,48),("schema-01",5,49),("k32-02",12,27)):
            data = deepcopy(self.data)
            data[key][2][i]["token_ids"][j] += 1
            with self.subTest(key=key,i=i,j=j),self.assertRaises(ValueError):
                S["analyze"](data)
        data = deepcopy(self.data)
        data["schema-01"][0]["jobs"][5]["prompt_file_sha256"] = S["A"]["PROMPTS"]["sham"]
        with self.assertRaises(ValueError):
            S["analyze"](data)

    def test_require_completed_catalog_binding(self):
        catalog = BANK.parent/"catalog.json"
        read = Path.read_bytes
        for k,v in (("stopped",True),("registration","0"*64),("stamp","1"*64)):
            z = json.loads(read(catalog))
            z["studies"]["order-01"][k] = v
            with patch.object(Path,"read_bytes",lambda path:json.dumps(z).encode() if path==catalog else read(path)):
                with self.assertRaisesRegex(ValueError,"registration"):
                    S["published"](BANK)


if __name__=="__main__":
    unittest.main()
