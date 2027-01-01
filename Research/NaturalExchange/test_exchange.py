"""Synthetic integer ordering examples only. No measurements or process creation."""
from hashlib import sha256
from pathlib import Path
import runpy
import unittest

M = runpy.run_path(str(Path(__file__).with_name("audit.py")))
audit = M["audit"]


class Exchange(unittest.TestCase):
    def setUp(self):
        self.kept, self.out, self.err = M["vectors"]()
        self.t = dict(handoff=0, frame_eof=1, readback=2, before_ack_close=3, stdout_observed=4,
                      stdout_eof=5, deadline=6, direct_exit=7, reap=8, clear=9, closed=10)
        self.meta = dict(times=self.t, direct=0, reaped=0, group_live=False, cancelled=False,
                         closed=True, diagnostic_eof=True)

    def reject(self, **changes):
        self.assertRaises(ValueError, audit, self.kept, self.out, self.err, **(self.meta | changes))

    def test_known_answer(self):
        result = audit(self.kept, self.out, self.err, **self.meta)
        self.assertEqual(self.kept[-40:], b"FITACK01" + sha256(self.kept[:-40]).digest())
        self.assertEqual(result["hashes"]["ack"],
                         "9797e696e92dadc92f65b13d1e3479d1c445f375cb82f31021a933801b86f651")
        self.assertFalse(result["credit"] or result["timing_eligible"] or result["launch_allowed"])

    def test_buffered_exit(self):
        self.t.update(direct_exit=3, reap=3, clear=4)
        audit(self.kept, self.out, self.err, **self.meta)

    def test_every_byte(self):
        for i in range(len(self.kept)):
            raw = self.kept[:i] + bytes([self.kept[i] ^ 1]) + self.kept[i+1:]
            self.assertRaises(ValueError, audit, raw, self.out, self.err, **self.meta)

    def test_crossed_resealed(self):
        for i in (0, 8, 40, 72, 1375):
            changed = bytearray(self.kept[:1376])
            changed[i] ^= 1
            raw = bytes(changed) + b"FITACK01" + sha256(changed).digest()
            self.assertRaises(ValueError, audit, raw, self.out, self.err, **self.meta)

    def test_partial_or_surplus(self):
        for raw in (b"", self.kept[:1376], self.kept[:-1], self.kept+b"x", bytearray(self.kept)):
            self.assertRaises(ValueError, audit, raw, self.out, self.err, **self.meta)

    def test_terminal(self):
        for out, err in ((b"{}", b""), (b"{}\r\n", b""), (self.out*2, b""), (self.out, b"x")):
            self.assertRaises(ValueError, audit, self.kept, out, err, **self.meta)

    def test_missing_or_ambiguous_clock(self):
        for name in self.t:
            self.reject(times={k: v for k, v in self.t.items() if k != name})
            self.reject(times=self.t | {name: False})
        self.reject(times=self.t | {"other": 0})

    def test_reversed(self):
        for path in (M["WIRE"], M["EXIT"]):
            for earlier, later in zip(path, path[1:]):
                self.reject(times=self.t | {earlier: self.t[later]+1})
        self.reject(times=self.t | dict(clear=3, reap=3, direct_exit=3, closed=4))

    def test_expiry(self):
        for update in (dict(deadline=5), dict(deadline=2_000_000_001), dict(closed=5_000_000_001)):
            self.reject(times=self.t | update)

    def test_cleanup(self):
        for field, value in self.meta.items():
            if field == "times":
                continue
            self.reject(**{field: not value if type(value) is bool else 1})
            self.reject(**{field: int(value) if type(value) is bool else False})


if __name__ == "__main__":
    unittest.main()
