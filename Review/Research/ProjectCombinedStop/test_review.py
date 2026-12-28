"""Exercise the excluded prefix in a disposable directory. Never read private stderr."""
from argparse import ArgumentParser
import json
from pathlib import Path
import runpy
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE / "review.py"))


class StoppedScreen(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(scratch.cleanup)
        self.box = Path(scratch.name)
        for name in R["NAMES"]:
            (self.box / name).write_bytes(R["read"](SOURCE, name))

    def review(self, pin=R["PLAN"]):
        return R["review"](self.box, pin, TOKENIZER)

    def test_exact_prefix(self):
        actual = self.review()
        self.assertEqual((actual["verified"], actual["planned"], actual["never_started"]), (35, 42, 6))
        self.assertEqual((actual["controls"], actual["loaded"]), (10, 25))
        self.assertEqual((actual["predictions"], actual["states"]), (1993, 85))
        self.assertEqual((actual["matched_predictions"], actual["matched_active_caches"]), (1575, 75))
        self.assertEqual((actual["exact_answers"], actual["exact_loaded_chats"]), (85, 25))
        self.assertEqual(actual["max_required_kv_bytes"], 990904320)
        self.assertEqual(actual["max_sampled_resident_bytes"], 11766695688)
        self.assertEqual(actual["between_process_swapouts"],
                         [dict(before_index=27, pages=16910), dict(before_index=34, pages=31602)])
        for key in ("complete", "eligible", "p95_established", "release_qualified"):
            self.assertIs(actual[key], False)
        for key in ("deferred", "missing_visible", "foreign_outputs", "missed_polls",
                    "sampled_resident_violations", "completed_swapouts_pages"):
            self.assertEqual(actual[key], 0)
        self.assertFalse({"completed", "scored", "files", "timings", "summary"} & actual.keys())
        json.dumps(actual, allow_nan=False)

    def test_wrong_pin_or_plan(self):
        with self.assertRaisesRegex(ValueError, "registration"):
            self.review("0"*64)
        path = self.box / "plan.json"
        plan = json.loads(path.read_bytes())
        plan["commands"] = plan["commands"][:35]
        path.write_bytes(R["encode"](plan))
        with self.assertRaisesRegex(ValueError, "changed input"):
            self.review()

    def test_forged_finish_or_marker(self):
        for name in ("35.json", "35.stderr", "36.started", "registry.json"):
            with self.subTest(name=name):
                path = self.box / name
                path.write_bytes(b"{}\n")
                with self.assertRaisesRegex(ValueError, "sanitized"):
                    self.review()
                path.unlink()
        (self.box / "35.started").write_text("0"*64+"\n")
        with self.assertRaisesRegex(ValueError, "marker"):
            self.review()
        (self.box / "35.started").unlink()
        with self.assertRaisesRegex(ValueError, "sanitized"):
            self.review()

    def test_silent_change_or_selective_removal(self):
        # Even a consistent edit to the two wall-clock stamps must not
        # replace the observed record with another plausible observation.
        path = self.box / "13.json"
        event = json.loads(path.read_bytes())
        event["started_ns"] += 1
        event["ended_ns"] += 1
        path.write_bytes(R["encode"](event))
        with self.assertRaisesRegex(ValueError, "completed observations"):
            self.review()
        path.unlink()
        with self.assertRaisesRegex(ValueError, "sanitized"):
            self.review()

    def test_link_not_evidence(self):
        path = self.box / "35.started"
        path.unlink()
        path.symlink_to(self.box / "34.started")
        with self.assertRaisesRegex(ValueError, "unsafe"):
            self.review()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args, remaining = parser.parse_known_args()
    SOURCE, TOKENIZER = args.source, args.tokenizer
    unittest.main(argv=["test_review.py", *remaining])
