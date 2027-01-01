"""Published state receipts and small synthetic plane tests only."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import runpy
import unittest

S = runpy.run_path(str(Path(__file__).with_name("state.py")))


def synthetic(index):
    group, prompt = S["edits"]()[index]
    k, size = (64, 46080) if group == "g64" else (32, 48640)
    def mark(n):
        planes = [sha256(f"{n}/{i}".encode()).hexdigest() for i in range(240)]
        header = f"oscilla-kv-v1|{S['CHECKPOINT']}|{prompt}|32704|{n}|40|8|4|{k}|64"
        raw = "\n".join([header, "root", *planes, ""]).encode()
        return dict(planes=planes, active_tokens=n, active_bytes=n*size, sha256=sha256(raw).hexdigest())
    pre = mark(32704)
    return dict(schema=1, profile=group, checkpoint=S["CHECKPOINT"], prompt_sha256=prompt,
                pitch=33792, key=k, value=64, prefill=pre, final=mark(32767),
                prefix_after_decode=pre["sha256"])


class State(unittest.TestCase):
    def test_controls(self):
        pairs = S["controls"]()
        self.assertEqual({k: (v["prefill"][:8], v["final"][:8]) for k, v in pairs.items()},
                         {"g64-8192": ("23f53ed1", "43b0c1ab"), "k32-8192": ("2b8b3cf8", "33cc0abc"),
                          "k32-32704": ("b6362b56", "48d4b81b")})

    def test_domain(self):
        for i in range(8, 16):
            a = synthetic(i)
            self.assertEqual(S["elm"](i, a, deepcopy(a))["prefill"], a["prefill"]["sha256"])
            for wrong in (i ^ 1, 7, 16):
                with self.assertRaises(ValueError):
                    S["elm"](wrong, a, a)

    def test_control_cannot_stand_in_for_elm(self):
        raw = S["read"](S["BANK"]/"audit-k32-01/data/01.result.json", S["CONTROLS"][2][3])
        a = json.loads(raw)["active_kv"]
        with self.assertRaises(ValueError):
            S["elm"](12, a, a)

    def test_metadata(self):
        a = synthetic(13)
        for change in (dict(pitch=32768), dict(key=32), dict(prefix_after_decode="0"*64),
                       dict(schema=True), dict(prompt_sha256="1"*64)):
            with self.assertRaises(ValueError):
                S["elm"](13, a, dict(a, **change))

    def test_missing_or_reordered(self):
        a = synthetic(12)
        for key in ("prefill", "final"):
            b = deepcopy(a)
            b[key]["planes"].reverse()
            with self.assertRaisesRegex(ValueError, "state drift"):
                S["elm"](12, a, b)
            b[key]["planes"].pop()
            with self.assertRaisesRegex(ValueError, "planes"):
                S["elm"](12, a, b)

    def test_rehashed_change(self):
        a = synthetic(12)
        b = deepcopy(a)
        b["final"]["planes"].reverse()
        body = S["header"]("k32", a["prompt_sha256"], 32704, 32767)
        body += ("root\n" + "\n".join(b["final"]["planes"]) + "\n").encode()
        b["final"]["sha256"] = sha256(body).hexdigest()
        with self.assertRaisesRegex(ValueError, "pair drift"):
            S["elm"](12, a, b)

    def test_pitch_and_last_head(self):
        for group, width in (("g64", 4), ("k32", 8)):
            n, pitch = 32704, 33792
            data = bytearray(8*pitch*width)
            def plane(rows=n):
                return S["plane"](group, "a"*64, n, rows, 1, data)
            before, final = plane(), plane(n+63)
            data[(7*pitch+n)*width] = 1
            self.assertEqual(plane(), before)
            self.assertNotEqual(plane(n+63), final)
            data[(7*pitch+n)*width-1] = 1
            self.assertNotEqual(plane(), before)
            data.pop()
            with self.assertRaisesRegex(ValueError, "extent"):
                plane()

    def test_source(self):
        for g, wanted in (("k32", ("4934fd7c", "297a5bf3")), ("g64", ("dabeb3c3", "df7ced36"))):
            active, audit = S["hook"](g)
            self.assertEqual(tuple(sha256(b).hexdigest()[:8] for b in (active, audit)), wanted)
            self.assertIn(b"guard false, enabled else", audit)
            self.assertIn(b"capacity == 33792", audit)
            self.assertNotIn(b"input.append(10)", audit)
            self.assertIn(b"v = 64", active)
            for _, prompt in S["edits"]().values():
                self.assertEqual(audit.count(prompt.encode()), 1)


if __name__ == "__main__":
    unittest.main()
