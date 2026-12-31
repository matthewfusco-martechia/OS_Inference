"""In-memory negative checks. No temporary files or model dependencies."""
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

S = runpy.run_path(str(Path(__file__).with_name("score.py")))


class Replay(unittest.TestCase):
    def setUp(self):
        self.report, self.full, self.excluded = S["load"]()

    def replay(self):
        return S["score"](self.report, self.full, self.excluded)

    def reject(self, reason):
        with self.assertRaisesRegex(ValueError, reason):
            self.replay()

    def test_reference(self):
        self.assertEqual(self.replay(), dict(
            documents=4, completed_pairs=16, exact={"g64": 12, "k32": 15},
            lost=0, recovered=3, repeated_streams=24, repeated_ids=1536,
            extra_scored_pairs=0, excluded_index=24, unattempted=7,
            early_elm_positions={"g64": "RRRRRR", "k32": "RTTTTT"}))

    def test_archive_drift(self):
        read = S["read"]
        for name, reason in (("verified.json", "report drift"), ("12.result.json", "archive drift")):
            def altered(path):
                return read(path) + (b" " if path.name == name else b"")
            with patch.dict(S["load"].__globals__, read=altered):
                with self.assertRaisesRegex(ValueError, reason):
                    S["load"]()

    def test_missing_or_extra_archive_entry(self):
        folder = S["ROOT"]/"excluded/diag-k32-01"
        names = list(folder.iterdir())
        for items in (names[1:], names + [folder/"25.result.json"]):
            with patch.object(Path, "iterdir", return_value=iter(items)):
                with self.assertRaisesRegex(ValueError, "archive membership"):
                    S["bundle"](folder, 25, S["INTERRUPTED"])

    def test_reordered_equal_answers(self):
        rows = self.report["rows"]
        rows[9], rows[10] = rows[10], rows[9]
        self.reject("pair alignment")

    def test_swapped_profiles(self):
        rows = self.report["rows"]
        rows[8], rows[9] = rows[9], rows[8]
        self.reject("row alignment")

    def test_plan_change(self):
        self.excluded["plan.json"]["jobs"][12]["n"] -= 1
        self.reject("scope")

    def test_wrong_command(self):
        self.excluded["12.trace.json"]["command"] = self.excluded["10.trace.json"]["command"]
        self.reject("alignment")

    def test_wrong_role(self):
        self.full["12.result.json"]["kv_group_size"] = 64
        self.reject("role or reuse")

    def test_reuse(self):
        self.excluded["12.result.json"]["reused_tokens"] = 1
        self.reject("role or reuse")

    def test_partial(self):
        self.report["rows"].pop()
        self.reject("scope")

    def test_inflated_denominator(self):
        self.report["totals"]["k32"]["prompts"] += 12
        self.reject("denominator")

    def test_inflated_credit(self):
        self.report["totals"]["k32"]["correct"] = 16
        self.reject("score")

    def test_exclusion_retained(self):
        self.excluded["24.trace.json"]["samples"].pop()
        self.reject("exclusion drift")

    def test_changed_tail(self):
        ids = self.excluded["12.result.json"]["token_ids"]
        before = S["visible"](ids)
        ids[-1] += 1
        self.assertEqual(S["visible"](ids), before)
        self.reject("changed repeat")

    def test_joint_drift(self):
        for data in (self.full, self.excluded):
            data["12.result.json"]["token_ids"][0] = 16
        self.reject("prediction digest")

    def test_truncated_stream(self):
        self.excluded["12.result.json"]["token_ids"].pop()
        self.reject("changed repeat")

    def test_first_stop(self):
        for stop in (151643, 151645):
            ids = [16, stop, 15, 16, 17, 18, 19, 20, 151645] + [0]*55
            self.assertEqual(S["visible"](ids), ("1", stop))
        with self.assertRaisesRegex(ValueError, "missing stop"):
            S["visible"]([15]*64)

    def test_unmatched_and_shared(self):
        self.assertEqual(S["classify"]("123456", "113466", "122466"), "BRTB-B")
        with self.assertRaisesRegex(ValueError, "digit count"):
            S["classify"]("1234567", "113466", "122466")


if __name__ == "__main__":
    unittest.main()
