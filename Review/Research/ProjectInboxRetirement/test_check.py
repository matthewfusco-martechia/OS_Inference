"""Pure Python checks of source identity, extraction and fail-closed staging."""
from pathlib import Path
import re
import runpy
import sys
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE / "check.py"))
REPO = HERE.parents[2] / "project-sender-device"
STAGED = "94a258555255ae1ebb5d57ec928303978e31aee677b73b2fe9d3e7da0e95f182"


class Staging(unittest.TestCase):
    def test_deterministic_no_execution(self):
        with patch("subprocess.run", side_effect=AssertionError("unexpected launch")):
            s = M["render"](REPO)
            self.assertEqual(s, M["render"](REPO))
            self.assertEqual(M["digest"](s.encode()), STAGED)
            self.assertNotIn("// INJECT", s)
            self.assertNotIn("import MLX", s)
            self.assertEqual(s.count(M["RESULT"]), 1)

    def test_each_prior_source_is_pinned(self):
        original = Path.read_bytes
        paths = [REPO / path for path in M["PINS"]]
        paths += [M["BASE"] / name for name in ("check.py", "Release.swift")]
        for path in paths:
            def modified(p):
                return original(p) + (b"\n" if p == path else b"")
            with self.subTest(file=path), patch.object(Path, "read_bytes", modified):
                with self.assertRaisesRegex(ValueError, "unexpected source"):
                    M["render"](REPO)

    def test_only_three_guarded_inbox_insertions(self):
        plain = (REPO / next(iter(M["PINS"]))).read_text()
        patched = M["add_ledger"](plain)
        stripped, count = re.subn("    #if OS_PROJECT_INBOX_RETIREMENT\n[^\n]+\n    #endif\n",
                                  "", patched)
        self.assertEqual(count, 3)
        self.assertEqual(stripped, plain)
        self.assertLess(patched.index("mutation()"), patched.index("published[job.slot]"))
        self.assertLess(patched.index("published[job.slot]"), patched.index("finish(job, .served)"))

    def test_ambiguous_or_missing_success_path(self):
        inbox = (REPO / next(iter(M["PINS"]))).read_text()
        for k in (0, 2):
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, "ambiguous"):
                M["add_ledger"](inbox.replace("            mutation()\n", "            mutation()\n" * k))

    def test_locks_and_no_fallible_work_after_retirement(self):
        s = M["render"](REPO)
        turn = s.split("    func rotate(scope:", 1)[1].split("return fresh", 1)[0]
        steps = ["claimLane(scope)", "defer { lane.unlock() }", "ticket.epoch === backgroundEpoch",
                 "inbox.successor", "approveRelease(", "approveCarry(", "requireActive(",
                 "try inbox.retire(ticket.proofs)", "liveInbox = fresh", "branches[0] = nil",
                 "branches[1] = nil", "project = nil"]
        offsets = [turn.index(x) for x in steps]
        self.assertEqual(offsets, sorted(offsets))
        self.assertNotIn("try ", turn.split("try inbox.retire(ticket.proofs)", 1)[1])
        self.assertNotIn("liveInbox = nil", turn)
        self.assertNotIn("branches[2]", turn)


if __name__ == "__main__":
    if len(sys.argv) == 2 and not sys.argv[1].startswith("-"):
        REPO = Path(sys.argv.pop()).resolve()
    unittest.main()
