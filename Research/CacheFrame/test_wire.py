"""Synthetic known-answer and mutation tests with no subprocess or dependency."""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit

RAW = audit.expected()


class WireTests(unittest.TestCase):
    def reject(self, raw):
        with self.assertRaises(ValueError):
            audit.verify(raw)

    def test_reference(self):
        result = audit.verify(RAW)
        self.assertEqual(result["stdout_bytes"], 2328)
        self.assertEqual(result["frame_sha256"], list(audit.FRAMES))
        self.assertEqual(len(set(result["frame_sha256"])), 3)
        self.assertEqual(result["stdout_sha256"], audit.STDOUT)

    def test_guard_drift(self):
        src = (HERE / "WireFixture.swift").read_bytes()
        audit.check_source(src)
        for old, new in ((b"arm < 3", b"arm < 4"), (b"== 84", b"== 82"),
                         (b"== 32", b"== 33"), (b"== 776", b">= 776")):
            with self.assertRaises(ValueError):
                audit.check_source(src.replace(old, new))

    def test_extent(self):
        for raw in (b"", RAW[:776], RAW[:-1], RAW + b"\n", RAW * 2, bytearray(RAW)):
            self.reject(raw)

    def test_arm_order(self):
        a, b, c = RAW[:776], RAW[776:1552], RAW[1552:]
        for raw in (a + a + c, a + c + b, b + a + c, c + b + a):
            self.reject(raw)

    def test_each_field(self):
        # Mutate each header field, every 64-bit mark word and the trailer.
        for base in (0, 776, 1552):
            for offset in range(0, 776, 8):
                mutated = bytearray(RAW)
                mutated[base + offset] ^= 1
                self.reject(bytes(mutated))

    def test_policy_and_stage(self):
        start = 2 * 776 + 96
        for stage, limit in ((0, audit.ORIGINAL), (2, audit.ORIGINAL), (6, audit.CAP)):
            pos = start + stage * 96 + 24
            self.reject(RAW[:pos] + limit.to_bytes(8, "little") + RAW[pos + 8:])
        self.reject(RAW[:start] + RAW[start+96:start+192] + RAW[start:start+96] + RAW[start+192:])

    def test_endian(self):
        self.reject(RAW[:24] + (4097).to_bytes(8, "big") + RAW[32:])


if __name__ == "__main__":
    unittest.main()
