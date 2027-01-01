"""Restart and fault injection on temporary, synthetic records only."""
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
C = runpy.run_path(str(HERE / "commit.py"))
F = runpy.run_path(str(HERE / "test_receiver.py"))
sample, journal, sha = F["fixture"], C["J"]["Journal"], C["sha"]
BUILD = sha(b"synthetic natural build")
ORIGIN = C["origin"](sample(0), BUILD)


def closed(n):
    return C["history"](sample(n), BUILD, ORIGIN)


def step(handle, i, before=None, after=None, marker=None, nonce=None):
    data = sample(i + 1)
    return C["rehearse"](handle, sample(i) if before is None else before,
                         data if after is None else after, build=BUILD,
                         expected_marker=data["packets"][i][1] if marker is None else marker,
                         challenge=data["files"][f"{i:02}.challenge"] if nonce is None else nonce)


class Tests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name).resolve() / "journal"
        self.handle = journal.create(self.path, ORIGIN)
        self.addCleanup(self.handle.close)

    def stopped(self, n=0):
        self.assertTrue((self.path / "stopped").is_file())
        self.assertRaises(ValueError, journal, self.path, ORIGIN, closed(n))

    def test_exclusive(self):
        self.assertRaises(FileExistsError, journal.create, self.path, ORIGIN)
        self.assertRaises(BlockingIOError, journal, self.path, ORIGIN, ())
        self.assertEqual(self.handle.read(), ())

    def test_21_reopens(self):
        self.handle.close()
        for i in range(21):
            with journal(self.path, ORIGIN, closed(i)) as handle:
                status = step(handle, i)
                self.assertEqual(status, dict(observations=i + 1, launch_allowed=False, credit=False))
        with journal(self.path, ORIGIN, closed(21)) as handle:
            self.assertEqual(len(handle.read()), 42)
        self.assertEqual(len(tuple(self.path.iterdir())), 43)

    def test_full_rejects_another(self):
        for i in range(21):
            step(self.handle, i)
        self.assertRaises(ValueError, step, self.handle, 0, before=sample(21))
        self.stopped(21)

    def test_foreign_build(self):
        self.handle.close()
        other = C["origin"](sample(0), sha(b"different"))
        self.assertRaises(ValueError, journal, self.path, other, ())

    def test_forced_binding(self):
        record = sample(0)
        record["refs"][20][63] += 1
        self.assertRaisesRegex(ValueError, "identity", step, self.handle, 0, before=record)
        self.assertFalse((self.path / "00").exists())
        self.stopped()

    def test_forced_gap(self):
        record = sample(0)
        record["refs"].pop()
        self.assertRaises(ValueError, step, self.handle, 0, before=record)
        self.stopped()

    def test_dirty_zero(self):
        before = sample(0)
        before["files"]["00.delivery"] = b"orphan"
        self.assertRaises(ValueError, step, self.handle, 0, before=before)
        self.stopped()

    def test_stale_tail(self):
        step(self.handle, 0)
        prior = sample(1)
        prior["receiver_tail"] = prior["build"]
        self.assertRaises(ValueError, step, self.handle, 1, before=prior)
        self.stopped(1)

    def test_reused_nonce(self):
        step(self.handle, 0)
        self.assertRaisesRegex(ValueError, "reused", step, self.handle, 1, nonce=bytes([1]) * 32)
        self.stopped(1)

    def test_foreign_marker(self):
        other = sample(2)["packets"][1][1]
        self.assertRaisesRegex(ValueError, "next identity", step, self.handle, 0, marker=other)
        self.assertFalse((self.path / "00").exists())
        self.stopped()

    def test_challenge_mismatch(self):
        self.assertRaisesRegex(ValueError, "crossed delivery", step, self.handle, 0, nonce=b"x" * 32)
        self.assertTrue((self.path / "00").exists())
        self.assertFalse((self.path / "01").exists())
        self.stopped()

    def test_bad_delivery(self):
        record = sample(1)
        record["files"]["00.frame"] = b""
        self.assertRaises(ValueError, step, self.handle, 0, after=record)
        self.assertFalse((self.path / "01").exists())
        self.stopped()

    def test_incomplete_seal(self):
        with patch.object(self.handle, "append_once", side_effect=lambda p, x: sha(x)):
            self.assertRaisesRegex(ValueError, "unconfirmed", step, self.handle, 0)
        self.stopped()

    def test_lost_ack(self):
        real = self.handle.append_once
        def lost(prior, entry):
            result = real(prior, entry)
            return None if prior else result
        with patch.object(self.handle, "append_once", side_effect=lost):
            self.assertRaisesRegex(ValueError, "unclosed", step, self.handle, 0)
        self.stopped(1)

    def test_missing_suffix(self):
        step(self.handle, 0)
        self.handle.close()
        self.assertRaises(ValueError, journal, self.path, ORIGIN, ())
        (self.path / "01").unlink()
        self.assertRaises(ValueError, journal, self.path, ORIGIN, closed(1))

    def test_partial_write(self):
        with (self.path / "00").open("xb") as f:
            f.write(b"{")
        self.assertRaises(ValueError, step, self.handle, 0)
        self.stopped()

    def test_substitution(self):
        step(self.handle, 0)
        self.handle.close()
        (self.path / "01").unlink()
        (self.path / "01").symlink_to(self.path / "00")
        self.assertRaises(OSError, journal, self.path, ORIGIN, closed(1))

    def test_hard_stop(self):
        self.handle.close()
        # This subprocess exits between a synced reservation and its delivery.
        result = subprocess.run([sys.executable, "-I", "-B", "-S", str(HERE / "test_commit.py"), "interrupt"],
                                cwd=self.path, env={}, timeout=6, stdin=subprocess.DEVNULL)
        self.assertEqual(result.returncode, 17)
        self.assertTrue((self.path / "00").exists())
        self.assertRaises(ValueError, journal, self.path, ORIGIN, ())
        self.assertRaises(ValueError, journal, self.path, ORIGIN, closed(1))
        self.assertRaises(ValueError, journal, self.path, ORIGIN, closed(1)[:1])


if __name__ == "__main__":
    if sys.argv[1:] == ["interrupt"]:
        # Marker prevents this fixture mode running outside the dedicated temporary directory.
        root = Path.cwd()
        if root.name != "journal" or {p.name for p in root.iterdir()} != {"origin"}:
            raise ValueError("fixture")
        h = journal(root, ORIGIN, ())
        h.append_once((), closed(1)[0])
        os._exit(17)
    else:
        unittest.main()
