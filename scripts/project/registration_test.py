"""Synthetic, offline registration tests. No model files or hardware are used."""
from hashlib import sha256
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


tool = Path(__file__).with_name("registration.py")
api = runpy.run_path(str(tool))
probe = sha256(b"synthetic probe").hexdigest()
checkpoint = "19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754"


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        base = tempfile.TemporaryDirectory()
        self.addCleanup(base.cleanup)
        self.folder = Path(base.name)
        self.sidecar = self.folder / "metadata.json"

    def write(self, data):
        raw = api["encode"](data)
        self.sidecar.write_bytes(raw)
        return sha256(raw).hexdigest()

    def test_replay_and_phase_binding(self):
        info = api["registration"](probe)
        self.assertEqual(info["checkpoint_sha256"], checkpoint)
        pin = self.write(info)
        plans = []
        for n, phase in [(8192, "controls"), (32704, "chat-forward")]:
            folder = self.folder / f"{n}-{phase}"
            folder.mkdir()
            plan = dict(size=n, phase=phase, binary_sha256=probe, driver_sha256=info["driver_sha256"],
                        model=api["PROFILE"], manifest_sha256=info["manifest_sha256"],
                        platform=api["classic"]["HOST"], schedule=api["PHASES"][phase],
                        cache_policy="warm files, new process for each command")
            (folder / "plan.json").write_bytes(api["encode"](plan))
            plans.append(folder)
        result = api["replay"](self.sidecar, pin, plans)
        self.assertFalse(result["checked_live_inputs"])
        self.assertEqual(set(result["checked_plan_sha256"]), {p.name for p in plans})
        with self.assertRaises(ValueError):
            api["replay"](self.sidecar, pin, plans * 2)
        for edit in (dict(binary_sha256="a"*64), dict(model=api["INPUTS"]), dict(schedule=[])):
            (folder / "plan.json").write_bytes(api["encode"]({**plan, **edit}))
            with self.assertRaises(ValueError):
                api["replay"](self.sidecar, pin, plans)

    def test_validate_registration_even_with_a_new_pin(self):
        for field in [*api["EXTRA"], "order", "checkpoint_sha256", "execution", "unregistered"]:
            data = api["parse"](api["encode"](api["registration"](probe)))
            if field in api["EXTRA"]:
                data["inputs_sha256"][field] = "a"*64
            elif field == "order":
                data[field].reverse()
            else:
                data[field] = "a"*64
            with self.assertRaises(ValueError):
                api["replay"](self.sidecar, self.write(data))

    def test_live_reread(self):
        # Exercise descriptor hashing with only tiny, synthetic inputs.
        sample = {k: sha256(k.encode()).hexdigest() for k in api["ORDER"]}
        binary = self.folder / "probe"
        binary.write_bytes(b"synthetic probe")
        for name in sample:
            (self.folder / name).write_bytes(name.encode())
        with patch.dict(api["INPUTS"], sample):
            pin = api["register"](self.sidecar, self.folder, binary)
            live = dict(binary=binary, model=self.folder)
            self.assertTrue(api["replay"](self.sidecar, pin, **live)["checked_live_inputs"])
            with self.assertRaises(FileExistsError):
                api["register"](self.sidecar, self.folder, binary)
            for item in [binary] + [self.folder / k for k in sample]:
                original = item.read_bytes()
                item.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    api["replay"](self.sidecar, pin, **live)
                item.write_bytes(original)
            self.assertNotIn(str(self.folder).encode(), self.sidecar.read_bytes())

    def test_private_errors_and_pin(self):
        self.write(api["registration"](probe))
        for path in [self.sidecar, self.folder / "not-present"]:
            result = subprocess.run([sys.executable, "-I", "-B", "-S", str(tool), "replay",
                                     str(path), "--pin", "0"*64], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Registration failed", result.stderr)
            self.assertNotIn(str(self.folder), result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
