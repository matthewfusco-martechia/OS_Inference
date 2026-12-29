"""In-memory replay and adversarial joins. Never opens a model or writes a fixture."""
from copy import deepcopy
from argparse import ArgumentParser
from pathlib import Path
import runpy
import unittest

L = runpy.run_path(str(Path(__file__).with_name("latency.py")))
completion = L["completion"]


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = L["inputs"]()
        cls.report = L["analyze"](*cls.bundle)

    def test_denominators(self):
        self.assertEqual(self.report["dictionary_audit_pairs"], 2)
        for n, groups in self.report["lengths"].items():
            for arm, group in groups.items():
                short = n == "8192"
                self.assertEqual([group[k] for k in ("requests","correct","wrong","truncated")],
                                 [4,2,2,0] if short else [4,0,2,2])
                self.assertEqual(group["fields_correct"], 30 if short else 8)
                self.assertEqual(group["fields_total"], 32)
                self.assertIsNone(group["mean_correct_stop_s"])
                self.assertEqual(group["mean_ttft_s"], self.bundle[1]["lengths"][n]["mean_s"][arm])
                for r in group["records"]:
                    expected = (56 if short else 57) if r["name"].startswith("dictionary") else (
                        56 if short else None)
                    self.assertEqual(r["stop_ordinal"], expected)
                    self.assertIsNone(r["stop_s"])
                    self.assertIsNone(r["fallback_count"])
                    self.assertEqual(r["correct_stop_bounds_s"] is None, r["outcome"] != "correct")
                if not short:
                    self.assertIsNone(group["mean_correct_stop_bounds_s"])

    def test_full_span_only(self):
        g = self.report["lengths"]["8192"]["current"]
        self.assertEqual(g["samples"], 33)
        self.assertAlmostEqual(g["mean_forced64_s"], 10.48126006225, places=9)
        # Two dictionary successes. Stops at 56, but 8 more dispatched IDs.
        lo, hi = g["mean_correct_stop_bounds_s"]
        self.assertAlmostEqual(lo, (8.212762583 + 8.4334615)/2, places=9)
        self.assertAlmostEqual(hi, (10.403948041 + 10.761415375)/2, places=9)
        old = self.report["lengths"]["8192"]["original"]
        self.assertLess(old["mean_correct_stop_bounds_s"][0], hi)

    def test_failures_and_boundaries(self):
        ids = [15, 16, 151645, 17, 151643]
        wrong = completion(ids, False, first_id_s=1, last_id_s=4)
        self.assertEqual((wrong["outcome"], wrong["stop_ordinal"]), ("wrong", 3))
        self.assertIsNone(wrong["correct_stop_bounds_s"])
        # An exact prefix at the budget limit still lacks an observed stop.
        cap = completion(ids[:2], True, first_id_s=1, last_id_s=2)
        self.assertEqual(cap["outcome"], "truncated")
        self.assertIsNone(cap["correct_stop_bounds_s"])
        self.assertIsNone(completion(ids, True, first_id_s=1)["correct_stop_bounds_s"])
        self.assertEqual(completion(ids, True, first_id_s=1, last_id_s=4)["correct_stop_bounds_s"], [1,4])
        self.assertEqual(completion(ids, True, first_id_s=1, stop_s=3, last_id_s=4)
                         ["correct_stop_bounds_s"], [3,3])
        self.assertEqual(completion([15,151643], True, first_id_s=1, last_id_s=2)["stop_s"], 2)
        for opts in (dict(first_id_s=None), dict(first_id_s=float("nan")),
                     dict(first_id_s=1, first_text_s=3, stop_s=2), dict(first_id_s=1, last_id_s=.9)):
            self.assertRaises(ValueError, completion, ids, True, **opts)
        self.assertRaises(ValueError, completion, ids[:2], True, first_id_s=1, stop_s=2)

    def test_fields_do_not_imply_a_correct_reply(self):
        _, _, rows, _, score = self.bundle
        r = rows["dictionary-original-8192-1"]["row"]
        ids = [25] + r["token_ids"][:-1]  # Extra punctuation before all eight codes.
        grade = score(L["SimpleNamespace"](decode=L["numeric_text"]), ids, r["seed"])
        self.assertEqual(grade["correct_positions"], 8)
        self.assertFalse(grade["exact_answer"])
        self.assertEqual(completion(ids, grade["exact_answer"], first_id_s=1)["outcome"], "wrong")

    def test_reject_bad_joins_and_observations(self):
        plan, reference, data, v, score = self.bundle
        for bad in ("missing","prompt","stream","score","exact","reused","sample","route",
                    "cache","clock","rate","ttft","identity","power","swaps"):
            rows = deepcopy(data)
            key = "dictionary-current-8192-1"
            entry = rows[key]
            r = entry["row"]
            if bad == "missing": del rows[key]
            if bad == "prompt": r["prompt_sha256"] = "0"*64
            if bad == "stream":
                r["token_ids"][-1] = 1  # After EOS. Quality alone cannot catch this.
                r["tokens_sha256"] = v["helpers"]["digest"](r["token_ids"])
            if bad == "score": r["correct_positions"] = 7
            if bad == "exact": r["exact_answer"] = False
            if bad == "reused": r["reused_tokens"] = 1
            if bad == "sample": entry["samples"].clear()
            if bad == "route": r["marker"] = []
            if bad == "cache": rows["audit-current-8192-0"]["row"]["cache_sha256"] = "0"*64
            if bad == "clock": del r["decode_tps"]
            if bad == "rate": r["decode_tps"] = round(r["decode_tps"], 2)
            if bad == "ttft": r["ttft_s"] -= .1
            if bad == "identity": rows[key] = rows["dictionary-original-8192-1"]
            if bad == "power": entry["clock"]["start_power"] = "Battery Power"
            if bad == "swaps": r["swapouts_pages"] = 1
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                L["analyze"](plan, reference, rows, v, score)


if __name__ == "__main__":
    cli=ArgumentParser()
    cli.add_argument("--tokenizer",type=Path)
    args,rest=cli.parse_known_args()
    if args.tokenizer:
        class TokenizerParity(unittest.TestCase):
            def test_all_requests_with_registered_tokenizer(self):
                from tokenizers import Tokenizer
                inputs=L["inputs"]()
                raw=L["pinned"](args.tokenizer,inputs[0]["checkpoint"]["inputs_sha256"]["tokenizer.json"])
                decode=Tokenizer.from_str(raw.decode()).decode
                self.assertEqual(L["analyze"](*inputs,decode=decode),L["analyze"](*inputs))
    unittest.main(argv=[__file__,*rest])
