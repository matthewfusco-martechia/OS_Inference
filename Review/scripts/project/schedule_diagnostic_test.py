"""Replay of the separate, pre-existing 32K scheduling archive. No weights or inference."""
import argparse
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
work = runpy.run_path(str(HERE / "workload.py"))
diagnostic = runpy.run_path(str(HERE / "schedule_diagnostic.py"))


def setUpModule():
    global tok
    tok = work["tokenizer"](TOKENIZER)


class SchedulingArchive(unittest.TestCase):
    def test_frozen_archive(self):
        result = diagnostic["replay"](tok)
        saved = json.loads((work["FROZEN"].parent/"scheduling.json").read_bytes())
        self.assertEqual(result, saved)
        long = result["lengths"]["32704"]["documents"]
        self.assertEqual([d["benchmark_correct"] for d in long.values()], [0, 4])
        self.assertEqual(long["dictionary"]["diagnostic"]["counts"]["correct"], 6)
        self.assertEqual(long["logbook"]["diagnostic"]["counts"]["unfinished_prefix"], 1)

    def test_changed_saved_controls(self):
        # Intercept one read at a time, leaving all saved evidence untouched.
        root = diagnostic["study"]["ROOT"]
        read = Path.read_bytes
        for item in ("SHA256SUMS", "m5/32704/dictionary-current-32704.json"):
            def altered(path):
                return read(path) + (b" " if path == root/item else b"")
            with self.subTest(item=item), patch.object(Path, "read_bytes", altered), self.assertRaises(ValueError):
                diagnostic["replay"](tok)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True, type=Path)
    TOKENIZER = parser.parse_args().tokenizer
    unittest.main(argv=[__file__])
