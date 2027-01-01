"""Only synthetic fragments and a known-answer byte vector. No Swift execution."""
from hashlib import sha256
from pathlib import Path
import runpy
import unittest

M = runpy.run_path(str(Path(__file__).resolve().with_name("binding.py")))
O, CLI, EV = M["O"], M["CLI"], M["EXAMPLE"]
OLD = sha256(b"synthetic alternate").hexdigest()


def fragments():
    files = {f"placeholder-{i}": b"inert" for i in range(7)}
    files[CLI] = M["GUARD"] + b', env["OS_FIT_TRANSFER"]\n'
    for key, before, _ in O["_changes"]():
        files[key] = files.get(key, b"") + before.encode() + b"\n"
    return files


def role(files, evidence=EV):
    return files, dict(evidence=evidence, source=O["inventory"](files))


class Tests(unittest.TestCase):
    def setUp(self):
        self.src = fragments()
        self.observer = O["_apply"](self.src)
        self.out = M["_finish"](self.src, self.observer, EV)
        self.good = role(self.out)

    def test_reverse_and_order(self):
        self.assertEqual(M["undo"](self.out, EV), fragments())
        self.assertEqual(self.src, fragments())
        self.assertEqual([k for k in self.out if self.out[k] != self.observer[k]], [CLI])
        raw = self.out[CLI]
        for part in (M["gate"](EV), b"func fixtureOnly()", b"func frame(", b"try frame(",
                     b"try fixtureOnly()", M["HOLD"], b"try retainPrivateEnd(",
                     b"try FileHandle.standardOutput.write"):
            self.assertEqual(raw.count(part), 1)
            raw = raw.split(part)[1]

    def test_known_answer(self):
        raw = b"FITEND01" + bytes([90])*32 + sha256(b"{}\n").digest() + bytes(326*4)
        self.assertEqual(len(raw), 1376)
        self.assertIn(sha256(raw).hexdigest().encode(), M["FIXTURE"])
        self.assertNotIn(sha256(raw[:40] + sha256(b"{}").digest() + raw[72:]).hexdigest().encode(),
                         M["FIXTURE"])

    def test_endian(self):
        import struct
        template = M["FIXTURE"]
        function = template[template.index(b"            func frame("):template.index(b"                let synthetic")]
        self.assertEqual(M["SWIFT"].count(function), 2)
        header = b"FITEND01" + bytes(range(32)) + sha256(b'{"test":1}\n').digest()
        words = [0x01020304 + n * 65539 for n in range(326)]
        correct = header + struct.pack("<326I", *words)
        self.assertEqual(len(correct), 1376)
        self.assertIn(sha256(correct).hexdigest().encode(), M["SWIFT"])
        self.assertNotIn(sha256(header + struct.pack(">326I", *words)).hexdigest().encode(),
                         M["SWIFT"])
        self.assertNotIn(sha256(correct).hexdigest().encode(), template)

    def test_equal(self):
        result = M["_compare"](self.out, EV, self.good, self.good)
        self.assertEqual(result, dict(self.good[1], checked=12, launch_allowed=False, credit=False))
        self.assertNotEqual(result["source"], M["EXAMPLE_MAP"])

    def test_stale(self):
        old = role(M["_finish"](self.src, self.observer, OLD), OLD)
        self.assertNotEqual(old[1]["source"], self.good[1]["source"])
        for a, b in ((old, self.good), (self.good, old), (old, old)):
            self.assertRaisesRegex(ValueError, "drift", M["_compare"], self.out, EV, a, b)
        self.assertRaises(ValueError, M["undo"], self.out, OLD)

    def test_relabel(self):
        self.assertRaisesRegex(ValueError, "replay drift", M["_compare"], self.out, EV,
                               self.good, role(self.out, OLD))

    def test_evidence_format(self):
        for value in ("0"*64, EV.upper(), EV+"\n", "", False):
            self.assertRaisesRegex(ValueError, "evidence", M["_finish"], self.src, self.observer, value)

    def test_all_rehashed_changes(self):
        for key in self.out:
            damaged = self.out.copy()
            damaged[key] += b"x"
            pair = role(damaged)
            self.assertRaisesRegex(ValueError, "collector drift", M["_compare"], self.out, EV, pair, pair)

    def test_guards(self):
        for token in (M["GUARD"], M["HOLD"]):
            for replacement in (b"", token+token):
                bad = self.observer.copy()
                bad[CLI] = bad[CLI].replace(token, replacement)
                self.assertRaisesRegex(ValueError, "guards", M["_finish"], self.src, bad, EV)

    def test_strict_refusal(self):
        for files in (self.src, self.observer, self.out):
            self.assertRaisesRegex(ValueError, "disabled template drift", M["compare"], files,
                                   expected_evidence=EV, collector=self.good, replay=self.good)
        self.assertRaisesRegex(ValueError, "inventory", M["derive"], {}, EV)


if __name__ == "__main__":
    unittest.main()
