"""Public controls and in-memory mutation checks. Optional sealed supplements."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
A = runpy.run_path(str(HERE/"review.py"))
M,H = A["M"],A["H"]
PUBLIC = {k:A["load"](k) for k in A["INDEX"]}
CASES = M["controls"]()


class Contrasts(unittest.TestCase):
    def test_existing_controls_and_missing_sides(self):
        d = A["dictionary"](PUBLIC,CASES[A["D"]]["gold"])
        self.assertFalse(d["all_four_cells"])
        self.assertNotIn("value",d["outcomes"])
        self.assertEqual(d["single_operand_edges"]["values_when_keys_bf16"]["first"],42)
        s = A["sham"](PUBLIC,CASES["sham"]["gold"],CASES["archive_logbook"]["arms"]["k32"][0])
        self.assertIsNone(s["query_vs_older"])
        self.assertEqual((s["sampled_changed_for_42"],s["changed_cut_planes"]),(5827,216))

    def test_earliest_error_and_first_unique_code(self):
        key = PUBLIC["hsk-01"][1][2]
        d = A["outcome"](key,CASES[A["D"]]["gold"])
        self.assertEqual((d["first_error"],d["first_unique_code_index"],d["observed"]),(0,1,"Elm"))
        self.assertEqual(d["possible_from_first_digit"],["Birch","Elm"])
        sham = PUBLIC["older-01"][1][2]
        s = A["outcome"](sham,CASES["sham"]["gold"])
        self.assertEqual([s["first_error"],s["first_unique_code_index"],s["stop"]],[42,43,48])
        v = deepcopy(sham)
        v["token_ids"][45] = 151645
        with self.assertRaises(ValueError):
            A["outcome"](v,CASES["sham"]["gold"])

    def test_terminal_emission_is_not_consumed(self):
        row,_,last = PUBLIC["tailv-01"][1]
        earlier = PUBLIC["older-01"][1][2]
        self.assertEqual(A["difference"](row,last),
                         dict(first=63,total=1,common_feedback=63,equal_through_stop=True,
                              changed_prefill=0,changed_final=234))
        self.assertEqual(A["difference"](row,earlier)["common_feedback"],62)
        bad = deepcopy(last)
        bad["token_ids"][48] = 151643
        self.assertFalse(A["difference"](row,bad)["equal_through_stop"])

    def test_input_and_state_tamper(self):
        r = PUBLIC["early-02"][1][0]
        with self.assertRaises(ValueError):
            A["difference"](r,PUBLIC["hsk-01"][1][0])
        broken = deepcopy(r)
        broken["active_kv"]["final"]["planes"][7] = "b"*64
        with self.assertRaises(ValueError):
            A["difference"](r,broken)
        for change in ("registered_cli","parent_evidence"):
            d = deepcopy(PUBLIC)
            d["hsk-01"][0][change] = None
            with self.assertRaises(ValueError):
                A["join"](d,CASES)

    def test_bad_operand_or_fixed_cut(self):
        key = deepcopy(PUBLIC["hsk-01"][1][2])
        m = key["layer_history"]
        m["seam"]["selected_k"] = m["seam"]["rounded_k"]
        with self.assertRaises(ValueError):
            H["verify"](key,A["D"],"key")
        r = deepcopy(PUBLIC["older-01"][1][2])
        r["older_keys"]["cut"]["active_tokens"] += 1
        with self.assertRaises(ValueError):
            A["K"]["verify"](r,"bf16")

    def test_complete_inventory_even_when_optional(self):
        raw = {f:(A["BANK"]/"hsk-01/data"/f).read_bytes() for f in A["FILES"]}
        self.assertEqual(A["authenticate"]("hsk-01",raw),PUBLIC["hsk-01"][2])
        for name in A["EXTRA"]:
            with self.assertRaises(ValueError):
                A["authenticate"](name,raw)
        for change in ("01.trace.json","02.result.json"):
            malformed = dict(raw)
            malformed[change] += b" "
            with self.assertRaises(ValueError):
                A["authenticate"]("hsk-01",malformed)
        del raw["02.attempt.json"]
        with self.assertRaises(ValueError):
            A["authenticate"]("hsk-01",raw)

    def test_replay(self):
        report = A["review"](VALUE,QUERY)
        self.assertFalse(report["release_qualified"] or report["eligible_for_unseen"] or report["timing_eligible"])
        self.assertEqual(report["triplets"]+len(report["pending"]),7)
        s,d = report["sham"],report["dictionary"]
        self.assertEqual(s["control_only_decisions"][0]["target_rank"],3)
        self.assertIsNone(s["intervention_logit_contrast"])
        if "q-query-01" not in report["pending"]:
            self.assertEqual(s["query_vs_older"],dict(first=None,total=0,common_feedback=63,
                equal_through_stop=True,changed_prefill=234,changed_final=234))
            self.assertEqual(s["query_output_layers_changed"],40)
            self.assertEqual([k for k,v in s["same_original_forced_suffix"].items() if v],
                             ["older_keys","final_query"])
        if "hsv-01" not in report["pending"]:
            self.assertTrue(d["all_four_cells"])
            self.assertEqual(d["single_operand_edges"]["keys_when_values_bf16"]["first"],0)
            self.assertEqual(d["single_operand_edges"]["values_when_keys_rounded"]["total"],0)
            self.assertEqual(d["changed_word_visits"]["value"],[0,9520457348])


VALUE = QUERY = None
if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--value",type=Path)
    parser.add_argument("--query",type=Path)
    args,left = parser.parse_known_args()
    VALUE,QUERY = args.value,args.query
    unittest.main(argv=["test_review"]+left)
