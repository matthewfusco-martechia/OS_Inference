"""Synthetic tests only. The optional Swift adapter uses a 68-row CPU slab."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE / "replay.py"))
L = R["logic"]
PROMPTS = R["PROMPTS"]
P = PROMPTS["agent_a"]


def synthetic(pin):
    def mark(n):
        hashes = [sha256(f"{n}|{i}".encode()).hexdigest() for i in range(240)]
        return L["mark"]("k32", pin, 32704, n, hashes)
    pre = mark(32704)
    return dict(schema=1, profile="k32", key=32, value=64, checkpoint=L["CHECKPOINT"],
                prompt_sha256=pin, pitch=33792, prefill=pre, prefix_after_decode=pre["sha256"],
                final=mark(32767))


def wire(arm, pin, audit=True, **changes):
    count = int(arm == "native")
    body = dict(schema=1, arm=arm, audit=audit, prompt_sha256=pin,
                n=32704, reused=0, limit=64, width=2044, chunks=16, pitch=33792,
                kg=32, vg=64, active=32767, appends=680, projections=count * 3120,
                tails=count * 195, histories=count * 585, history_tails=count * 39,
                fused=count * 624, active_kv=synthetic(pin) if audit else None)
    body.update(changes)
    return b"M5_K32 " + json.dumps(body, separators=(",", ":"), sort_keys=True).encode() + b"\n"


class FastCheck(unittest.TestCase):
    def test_seen_only(self):
        source = (HERE / "FastAudit.swift").read_text()
        registry = runpy.run_path(str(HERE.parent / "ProjectG32Host" / "stage.py"))["PROMPTS"]
        for name, pin in PROMPTS.items():
            self.assertEqual(registry["32704/" + name], pin)
            self.assertEqual(source.count(pin), 1)
        forbidden = registry["32704/held_out_logbook"]
        self.assertNotIn(forbidden, source)
        with self.assertRaises(ValueError):
            R["verify"](synthetic(forbidden), forbidden)

    def test_pairs_and_timing(self):
        for name, pin in PROMPTS.items():
            for audit in (True, False):
                a = wire("reference", pin, audit)
                b = wire("native", pin, audit)
                result = R["replay"](name, a, b, audit)
                self.assertEqual(result["matched_digests"], 480 if audit else 0)
                with self.assertRaises(ValueError):
                    R["replay"](name, b, a, audit)
                with self.assertRaises(ValueError):
                    R["replay"](name, a, b, not audit)

    def test_receipt_binding(self):
        a = wire("reference", P)
        b = wire("native", P)
        bad = [b + b, b[:-1], b"unexpected\n" + b, b.replace(b'"n":', b'"n":32704,"n":')]
        bad += [wire("native", P, **k) for k in (
            dict(active_kv=None), dict(active=32768), dict(reused=2044), dict(appends=679),
            dict(fused=0), dict(kg=64, vg=32), dict(n=32704.0), dict(unknown="extra"))]
        for record in bad:
            with self.assertRaises(ValueError):
                R["replay"]("agent_a", a, record)
        with self.assertRaises(ValueError):
            R["replay"]("agent_b", a, b)
        with self.assertRaises(ValueError):
            R["replay"]("agent_a", wire("reference", P, False),
                        wire("native", P, False, active_kv=synthetic(P)), False)

    def test_layer_difference(self):
        good = synthetic(P)
        for key, rows in (("prefill", 32704), ("final", 32767)):
            for i in [0, 1, 2, 3, 4, 5, 239]:
                other = deepcopy(good)
                hashes = other[key]["planes"]
                hashes[i] = "b" * 64
                other[key] = L["mark"]("k32", P, 32704, rows, hashes)
                other["prefix_after_decode"] = other["prefill"]["sha256"]
                R["verify"](other, P)
                with self.assertRaisesRegex(ValueError, f"{key} changed at layer {i//6} plane "):
                    R["require_pair"](good, other, P)
        for change in (dict(pitch=32768), dict(key=64), dict(prefix_after_decode="b" * 64),
                       dict(final=None), dict(checkpoint="d" * 64)):
            with self.assertRaises(ValueError):
                R["verify"](dict(good, **change), P)

    def test_swift_buffers(self):
        if not SWIFT:
            self.skipTest("use --swift for a CPU Swift interpreter test")
        core = (HERE.parent / "ProjectActiveKV" / "ActiveKV.swift").read_bytes()
        self.assertEqual(sha256(core).hexdigest(),
                         "bb3efb2a30ea031a8942b0f6a7543b95b5ed4a9774dcf4cd67594439c1b0f8d6")
        source = (HERE / "FastAudit.swift").read_bytes()
        imports = b"import MLX\nimport OscillaEngine\n"
        self.assertEqual(source.count(imports), 1)
        program = b"\n".join((core, source.replace(imports, b""), (HERE / "Fixture.swift").read_bytes()))
        with TemporaryDirectory() as cache:
            raw = subprocess.check_output(
                ["swift", "-swift-version", "5", "-module-cache-path", cache, "-"], input=program)
        receipt = json.loads(raw)
        for stage, rows in (("prefill", 3), ("final", 66)):
            def read(i):
                width = L["stride"]("k32", i)
                plane = bytearray().join(bytes([i+h]) * (68*width) for h in range(8))
                if stage == "final" and i == 239:
                    plane[(7*68+66)*4-1] = 9
                    # The Swift fixture separately edits the first padding byte.
                return plane
            self.assertEqual(receipt[stage], L["snapshot"]("k32", P, 3, 68, rows, read))
        self.assertEqual(receipt["prefix_after_decode"], receipt["prefill"]["sha256"])


if __name__ == "__main__":
    args = ArgumentParser(description=__doc__)
    args.add_argument("--swift", action="store_true")
    SWIFT = args.parse_args().swift
    unittest.main(argv=[__file__])
