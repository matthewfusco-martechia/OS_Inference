"""Fake clocks, fake swap counters and an intercepted exec. No host probes."""
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch


HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE / "step.py"))


class Replaced(Exception):
    pass


class Preflight(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.folder = root / "test"
        self.folder.mkdir()
        self.log = root / "test.preflight.jsonl"
        self.lock, self.study = root / "lock", root / "collector"
        for f in (self.lock, self.study, self.folder/"plan.json"):
            f.write_bytes(b"fixture")
        self.pin = sha256(b"fixture").hexdigest()
        self.args = [str(self.folder), self.pin, "0", "bin", "fixtures"]
        self.ns = 0
        self.response = "42.\n"
        self.owners = f"{os.getppid()}\n"
        self.exec = Mock(side_effect=Replaced)
        def fake_command(cmd, **kwargs):
            if cmd[0] == "/usr/sbin/lsof":
                return self.owners
            self.assertEqual(cmd, ["/usr/bin/vm_stat"])
            return "Swapins:   3.\nSwapouts:   " + self.response
        fake_time = SimpleNamespace(sleep=self.advance, monotonic_ns=lambda: self.ns,
                                    time_ns=lambda: self.ns+10**18)
        environ = dict(OS_CORE_QUEUE="1", OS_LOCAL_M5_QUEUE="1", LOCK=str(self.lock),
                       TOKENIZER="tokenizer", OSCILLA_MODEL_DIR="model", PYTHON="venv/bin/python")
        for context in (
            patch.dict(os.environ, environ, clear=True),
            patch.object(os, "execv", self.exec),
            patch.dict(M["main"].__globals__, dict(
                ROOT=Path.cwd(), SLOT=self.folder, LOCK=self.lock, STUDY=self.study,
                LOCK_PIN=self.pin, PLAN=self.pin, STUDY_PIN=self.pin,
                time=fake_time, subprocess=SimpleNamespace(check_output=fake_command))),
        ):
            context.start()
            self.addCleanup(context.stop)

    def advance(self, s):
        self.ns += s*10**9

    def prior(self, value):
        self.args[2] = "1"
        (self.folder/"00.started").write_text(self.pin+"\n")
        (self.folder/"00.stderr").touch()
        row = dict(pin=self.pin, index=0, swap_before=value, swap_after=value)
        (self.folder/"00.json").write_text(json.dumps(row, sort_keys=True, separators=(",", ":"))+"\n")

    def run_step(self):
        return M["main"](self.args)

    def test_first_and_unchanged(self):
        with self.assertRaises(Replaced):
            self.run_step()
        self.assertEqual(self.ns, 3_000_000_000)
        self.assertFalse(self.log.exists())
        self.assertEqual(os.environ["OS_REQUIRE_POWER"], "1")
        self.exec.assert_called_once_with("/bin/bash", [
            "/bin/bash", str(self.lock), "held", "venv/bin/python", "-I", "-B", str(self.study),
            "run", str(self.folder), "--pin", self.pin, "--index", "0", "--binary", "bin",
            "--fixtures", "fixtures", "--model", "model", "--tokenizer", "tokenizer"])
        self.prior(42)
        with self.assertRaises(Replaced):
            self.run_step()
        self.assertEqual(self.ns, 6_000_000_000)
        self.assertFalse(self.log.exists())

    def test_interprocess_increase(self):
        self.prior(41)
        with self.assertRaises(Replaced):
            self.run_step()
        self.assertEqual(self.ns, 12_000_000_000)
        self.assertEqual(json.loads(self.log.read_bytes()), [1, 41, 42, 42, self.ns, 0])

    def test_movement_requeues_before_marker_and_appends(self):
        for sample in ([42, 43, 43], [43, 43, 43, 43, 46]):
            with patch.dict(M["main"].__globals__, {"swaps": Mock(side_effect=sample)}):
                self.assertEqual(self.run_step(), 97)
        self.exec.assert_not_called()
        self.assertEqual([json.loads(x) for x in self.log.read_text().splitlines()],
                         [[0, -1, 42, 43, 10**9, 97], [0, -1, 43, 46, 3*10**9, 97]])
        self.assertEqual([x.name for x in self.folder.iterdir()], ["plan.json"])

    def test_started_during_wait_is_hard_error(self):
        def advance(s):
            self.advance(s)
            (self.folder/"00.started").write_text(self.pin+"\n")
            self.response = "43.\n"
        with patch.object(M["main"].__globals__["time"], "sleep", advance):
            with self.assertRaisesRegex(ValueError, "unstarted"):
                self.run_step()
        self.exec.assert_not_called()
        self.assertFalse(self.log.exists())

    def test_hard_errors(self):
        for args in ([str(self.folder), self.pin, "42", "b", "f"],
                     [str(self.folder), self.pin, "00", "b", "f"],
                     [str(self.folder), self.pin, "1", "b", "f"],
                     [str(self.folder), "bad", "0", "b", "f"]):
            with self.assertRaises(ValueError):
                M["main"](args)
        self.owners = ""
        with self.assertRaisesRegex(ValueError, "exclusive"):
            self.run_step()
        self.owners = f"{os.getppid()}\n"
        self.response = "1.\nSwapouts: 2.\n"
        with self.assertRaisesRegex(ValueError, "invalid system"):
            self.run_step()
        self.prior(49)
        self.response = "48.\n"
        with self.assertRaisesRegex(ValueError, "reset"):
            self.run_step()
        self.study.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed lock"):
            self.run_step()
        self.exec.assert_not_called()
        self.assertFalse(self.log.exists())


if __name__ == "__main__":
    unittest.main()
