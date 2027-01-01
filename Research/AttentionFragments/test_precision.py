"""The diagnostic must identify the rejected path without changing the oracle."""
from copy import deepcopy
from pathlib import Path
import runpy
import struct
import unittest

HERE = Path(__file__).resolve().parent
X = runpy.run_path(str(HERE / "aggregate.py"))
A, B, P = (X[k] for k in ("A", "B", "P"))


class Precision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec = X["recorded"]()
        cls.programs, cls.buffers = X["inputs"]()
        cls.narrow = P["predict_truncated"]()

    def test_contract(self):
        outcome = X["validate"](self.rec)
        self.assertFalse(outcome["private_replay"] or outcome["timing"] or outcome["service"])
        self.assertEqual(outcome["control"], "reject_timing")

    def test_narrow(self):
        self.assertEqual(P["infer"](self.narrow), self.rec["diagnosis"])
        self.assertEqual(self.rec["diagnosis"]["trunc11_matches"], 8192)
        self.assertEqual(A["sha"](self.narrow), X["OUTPUT"])
        self.assertNotEqual(self.narrow, self.buffers[1])
        for implementation in (A, B):
            with self.assertRaises(ValueError):
                implementation["require_exact"](self.narrow)
        self.assertFalse(X["compare"](self.rec["control"], self.narrow))

    def test_ideal(self):
        exact = P["infer"](self.buffers[1])
        self.assertEqual(exact["deltas"], {"0": 8192})
        self.assertEqual(exact["trunc11_matches"], 5203)
        self.assertEqual(exact["distinct"], 4231)

    def test_quantization(self):
        for n in range(8193):
            original = n / 8192
            word = struct.unpack("<I", struct.pack("<f", original))[0]
            expected = struct.unpack("<f", struct.pack("<I", word & 0xffffe000))[0]
            self.assertEqual(P["trunc11"](n) / 8192, expected)
        for v in (-1, 8193, 2.0, True):
            with self.assertRaises(ValueError):
                P["trunc11"](v)

    def test_previous_panel(self):
        invalid = bytearray(self.narrow)
        # Columns outside the exact solve still have to agree.
        start = 65536 + 4 * 127
        struct.pack_into("<f", invalid, start, struct.unpack_from("<f", invalid, start)[0] + .25)
        with self.assertRaisesRegex(ValueError, "unused columns"):
            P["infer"](bytes(invalid))
        with self.assertRaisesRegex(ValueError, "singular"):
            P["_inverse"]([[1] * 16] * 128)

    def test_scope(self):
        host, src, strict = self.programs
        self.assertEqual(A["sha"](host), self.rec["source"]["host"])
        self.assertNotEqual(src, strict)
        self.assertEqual(strict.replace(P["AFTER"], P["BEFORE"]), src)
        self.assertEqual(src.count(P["BEFORE"]), 1)
        self.assertEqual(strict.count(P["AFTER"]), 1)
        self.assertEqual(strict.count(b"transpose_b,\n        true,"), 1)
        for bad in (bytearray(src), src + b" ", strict, src.replace(P["BEFORE"], b"")):
            with self.assertRaises(ValueError):
                P["strict"](bad)

    def test_stale_success(self):
        for mode in ("control", "correction"):
            changed = deepcopy(self.rec)
            changed[mode]["decision"] = "pass_fragment_only"
            with self.assertRaisesRegex(ValueError, "aggregate"):
                X["validate"](changed)
            with self.assertRaises(ValueError):
                X["replay"](mode, self.narrow, stimulus=self.buffers[0], binary=b"", metallib=b"")
        with self.assertRaisesRegex(ValueError, "disposition"):
            X["compare"](dict(self.rec["control"], decision="pass_fragment_only"), self.narrow)
        with self.assertRaisesRegex(ValueError, "stream digest"):
            X["compare"](self.rec["correction"], self.narrow)
        for stream in (self.narrow, self.buffers[1]):
            with self.assertRaisesRegex(ValueError, "column structure"):
                X["pattern"](stream)

    def test_load_samples(self):
        for change in (dict(swapins_delta=1), dict(swapouts_delta=1), dict(gpu_pct=[16]*4),
                       dict(build_idle_pct=[[64,98]]*4), dict(process_bytes=[1,12<<30]),
                       dict(sample_offset_s=[.15,2.1]), dict(peak_sampled_bytes=23)):
            row = deepcopy(self.rec["control"])
            row["guards"].update(change)
            with self.assertRaises(ValueError):
                X["validate_guards"](row)
        for key in self.rec["control"]["exits"]:
            row = deepcopy(self.rec["control"])
            row["exits"][key] = 1
            with self.assertRaises(ValueError):
                X["validate_guards"](row)

    def test_record_mutations(self):
        for key in self.rec:
            bad = deepcopy(self.rec)
            del bad[key]
            with self.assertRaises(ValueError):
                X["validate"](bad)
        for name in ("model", "timing", "causal"):
            bad = deepcopy(self.rec)
            bad["scope"][name] = True
            with self.assertRaises(ValueError):
                X["validate"](bad)


if __name__ == "__main__":
    unittest.main()
