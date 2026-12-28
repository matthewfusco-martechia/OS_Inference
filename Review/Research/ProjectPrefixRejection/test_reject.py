"""CPU-only tests against either the stopped capture or the redacted archive."""
from argparse import ArgumentParser
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch


M = runpy.run_path(str(Path(__file__).resolve().with_name("reject.py")))
PIN, RECEIPT = M["ARCHIVE"]["plan.json"], M["EVIDENCE"]


class Rejection(unittest.TestCase):
    def test_exact_rejection(self):
        out = M["verify"](FILES, PIN, RECEIPT, ARGS.tokenizer)
        self.assertEqual((out["original_pin"], out["evidence_sha256"]), (M["PIN"], RECEIPT))
        self.assertEqual([out[k] for k in ("attempted", "scheduled", "accepted", "audits", "timed")],
                         [1, 18, 0, 0, 0])
        self.assertEqual(out["failures"], [M["FAILURE"]])
        self.assertFalse(any(out[k] for k in ("complete", "advance", "release_qualified")))
        self.assertEqual((out["predictions"], out["active_tokens"]), (30, 32733))
        score = out["scores"]["agent_b"]
        self.assertTrue(score["stopped"] and score["visible"] and sum(score["correct"].values()) == 4)
        self.assertFalse(score["exact"])
        self.assertIn("ACTIVE", out["issue"])
        for data in [*FILES.values(), M["encode"](out)]:
            for field in (b'"ids":', b'"expected":', b'"suffixes":', b'"controls":',
                          b'"prompt":', b'/Users/', b'/home/', b'/private/'):
                self.assertNotIn(field, data)

    def test_pins_and_inventory(self):
        def rejects(files, pin=PIN, evidence=RECEIPT):
            with self.assertRaises(ValueError):
                M["verify"](files, pin, evidence, ARGS.tokenizer)
        rejects(FILES, M["PIN"])
        rejects(FILES, evidence="0" * 64)
        rejects(dict(FILES, extra=b"{}"))
        for name in FILES:
            rejects({k: v for k, v in FILES.items() if k != name})
            rejects({**FILES, name: FILES[name] + b" "})
        item = json.loads(FILES["00.result.json"])
        item["capture"]["events"][0]["reused"] = 30660
        altered = {**FILES, "00.result.json": M["encode"](item)}
        # An attacker may recompute both external digests.
        forged = M["digest"](M["encode"]({k: M["digest"](v) for k, v in altered.items()}))
        rejects(altered, evidence=forged)

    def test_mandatory_partial(self):
        argv = ["reject.py", "replay", "unused", "--pin", PIN, "--evidence", RECEIPT,
                "--tokenizer", str(ARGS.tokenizer)]
        with patch.object(sys, "argv", argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as err:
            M["main"]()
        self.assertEqual(err.exception.code, 2)

    def test_source_or_archive(self):
        if ARGS.raw:
            raw = M["read"](ARGS.raw, M["ORIGINAL"])
            for name in raw:
                with self.assertRaises(ValueError):
                    M["redact"]({**raw, name: raw[name] + b"\n"}, M["PIN"])
            with self.assertRaises(ValueError):
                M["redact"](raw, PIN)
            with self.assertRaises(ValueError):
                M["redact"]({**raw, "01.started": raw["00.started"]}, M["PIN"])
        else:
            argv = ["reject.py", "replay", str(ARGS.archive), "--pin", PIN, "--evidence", RECEIPT,
                    "--tokenizer", str(ARGS.tokenizer), "--partial"]
            with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as capture:
                M["main"]()
            self.assertEqual(json.loads(capture.getvalue())["failures"], [M["FAILURE"]])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--raw", type=Path)
    group.add_argument("--archive", type=Path)
    ARGS = parser.parse_args()
    FILES = (M["redact"](M["read"](ARGS.raw, M["ORIGINAL"]), M["PIN"]) if ARGS.raw
             else M["read"](ARGS.archive, M["ARCHIVE"]))
    unittest.main(argv=["test_reject.py", "-v"])
