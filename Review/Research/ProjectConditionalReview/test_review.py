"""Ground the tests in the published anchors. All follow-up choices below are synthetic."""
from pathlib import Path
import runpy
import shutil
import tempfile
import unittest

r = runpy.run_path(str(Path(__file__).with_name("review.py")))


class HistoryReview(unittest.TestCase):
    def setUp(self):
        base, parent = r["anchors"]()
        self.anchor = base["archive_logbook", "k32"]
        common = dict(processes=8, complete=True, partial=False, failures=[], pairs=[{} for _ in range(4)],
                      release_qualified=False)
        self.matched = dict(common, prior=dict(parent, rows_replayed=18), conditional_only=True, rows=[])
        for (case, arm), row in sorted(base.items(), key=lambda kv: kv[1]["index"] ^ 1):
            target, cut = row["target"], row["required"]
            choices = row["ids"][:cut] + (target + [151645])[cut:]
            self.matched["rows"].append(dict(index=len(self.matched["rows"]), case=case, arm=arm,
                prior_index=row["index"], history_sha256=r["stamp"](target, True), prompt_sha256=row["prompt"],
                supplied_count=len(target), prior_ids_required=cut, proposals=choices, failures=[]))
        self.choices = self.matched["rows"][3]["proposals"]
        a = self.anchor
        self.on = a["target"] + [151645] + [20] * 8
        self.schema = dict(common, prior=dict(parent, rows_replayed=[8, 9, 12, 13]), rows=[dict(failures=[]) for _ in range(8)],
                           unassisted_scores_changed=False, eligible_for_unseen=False, pairs=[{} for _ in range(4)])
        identity = r["stamp"](a["ids"])
        for idx in (4, 5):
            on = idx == 5
            self.schema["rows"][idx].update(index=idx, case="archive_logbook", group="k32",
                mode="on" if on else "shadow", input_sha256=a["prompt"],
                prior=dict(index=12, prior_ids=identity, result=a["raw_digest"]),
                event=dict(raw_id=151645, selected_id=220 if on else 151645, eligible=True, replaced=on),
                unassisted=dict(ids_sha256=identity, correct=7),
                observed=dict(ids_sha256=r["stamp"](self.on) if on else identity, exact=on))
        self.schema["pairs"][2] = dict(case="archive_logbook", group="k32", verified=True, intervened=True,
                                       recovered_last_field=True, exact_gain=True,
                                       unassisted_correct=7, structured_correct=8)

    def audit(self):
        return r["review"](matched=self.matched, schema=self.schema, schema_on_ids=self.on)

    def test_raw_subset(self):
        summary = r["review"]()
        self.assertFalse(summary["matched_checked"])
        self.assertIsNone(summary["continuation"])
        self.assertEqual({k: sum(y["decisions"] for y in x.values()) for k, x in summary["partition"].items()},
                         dict(neither_changed=12, only_g64_changed=149, both_changed=7))

    def test_cross_study(self):
        outcome = self.audit()
        self.assertFalse(outcome["changes_unassisted_score"])
        self.assertEqual(outcome["continuation"], dict(compared=7, first_wrong=None, terminal_compared=True))

    def test_schema_cannot_substitute_a_redacted_identity(self):
        self.assertNotEqual(self.anchor["digest"], self.anchor["raw_digest"])
        for digest in (self.anchor["digest"], "0" * 64):
            self.schema["rows"][5]["prior"]["result"] = digest
            with self.assertRaisesRegex(ValueError, "wrong schema registration"):
                self.audit()

    def test_changed_attempt_trace_and_export_each_refused(self):
        for suffix in ("attempt", "trace", "result"):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as tmp:
                path = shutil.copytree(r["ROOT"], Path(tmp) / "copy")
                p = path / "data" / f"12.{suffix}.json"
                p.write_bytes(p.read_bytes() + b" ")
                with self.assertRaisesRegex(ValueError, "changed 12"):
                    r["anchors"](path)

    def test_after_stop_drift_not_caught_by_unassisted_anchor(self):
        self.choices[50] = 15 if self.on[50] != 15 else 16
        # A later teacher-forced miss alone is legitimate conditional evidence.
        self.assertTrue(r["review"](matched=self.matched)["matched_checked"])
        with self.assertRaisesRegex(ValueError, "different proposal at 50"):
            self.audit()

    def test_shared_history_ends_after_first_wrong_digit(self):
        self.choices[51] = self.on[51] = 151643
        self.choices[52] = 0
        out = r["continuation"](self.anchor, self.choices, self.on)
        self.assertEqual(out, dict(compared=3, first_wrong=51, terminal_compared=False))
        self.choices[51] = 151645
        with self.assertRaisesRegex(ValueError, "different proposal at 51"):
            r["continuation"](self.anchor, self.choices, self.on)

    def test_stop_alias_is_still_drift(self):
        self.choices[55] = 151643
        with self.assertRaisesRegex(ValueError, "different proposal at 55"):
            self.audit()

    def test_post_terminal_choices_not_compared(self):
        self.on[56:] = [0] * 8
        self.schema["rows"][5]["observed"]["ids_sha256"] = r["stamp"](self.on)
        self.assertTrue(self.audit()["continuation"]["terminal_compared"])

    def test_cannot_correct_the_earlier_error_itself(self):
        self.choices[48] = 220
        with self.assertRaisesRegex(ValueError, "unassisted choice"):
            self.audit()

    def test_unlinked_data_rejected(self):
        self.schema["prior"]["evidence"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "different prior"):
            self.audit()

    def test_rejected_schema_pair(self):
        self.schema["pairs"][2]["verified"] = False
        with self.assertRaisesRegex(ValueError, "unverified"):
            self.audit()

    def test_preserve_seven_without_assistance(self):
        self.schema["rows"][4]["unassisted"]["correct"] = 8
        with self.assertRaisesRegex(ValueError, "changed free"):
            self.audit()

    def test_wrong_boundary_or_replayed_stream(self):
        self.schema["rows"][5]["event"]["raw_id"] = 151643
        with self.assertRaisesRegex(ValueError, "wrong stop"):
            self.audit()
        self.schema["rows"][5]["event"]["raw_id"] = 151645
        self.on[63] = 0
        with self.assertRaisesRegex(ValueError, "changed free"):
            self.audit()


if __name__ == "__main__":
    unittest.main()
