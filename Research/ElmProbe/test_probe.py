"""Synthetic values only. No archives are modified or new inputs reconstructed."""
import runpy
import struct
import unittest
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = runpy.run_path(str(HERE/"probe.py"))
O = runpy.run_path(str(HERE/"overlay.py"))
V = P["VOCAB"]


def snapshot(ref, suffix=""):
    def mark(n):
        k = 32 if ref["group"] == "k32" else 64
        width = 40*8*(128 + 2*(256//k + 4))
        planes = [sha256(f"{n}/{i}/{suffix}".encode()).hexdigest() for i in range(240)]
        parts = ["oscilla-kv-v1", ref["checkpoint"], ref["prompt"], "32704", str(n),
                 "40", "8", "4", str(k), "64"]
        data = "\n".join(["|".join(parts), "root", *planes, ""]).encode()
        return dict(active_tokens=n, active_bytes=width*n, planes=planes, sha256=sha256(data).hexdigest())
    pre = mark(32704)
    return dict(schema=1, profile=ref["group"], key=32 if ref["group"] == "k32" else 64, value=64,
                checkpoint=ref["checkpoint"], prompt_sha256=ref["prompt"], pitch=33792,
                prefill=pre, final=mark(32767), prefix_after_decode=pre["sha256"])


def capture(ids):
    a, b = ids[:2]
    mlx = bytearray(V*4)
    struct.pack_into("<f", mlx, 4*a, 3.25)
    page = bytearray(V*2) + bytearray([255])*(311296-V*2)
    struct.pack_into("<H", page, b*2, 0x4020)
    struct.pack_into("<IIiIIII", page, V*2, 32704, 32705, -1, 1, b, a, b)
    return dict(mlx=dict(winner=a, row=bytes(mlx), dtype="fp32"), metal=bytes(page))


def row(study, pos):
    i, mode = P["ORDER"][pos]
    ref = study.refs[i-8]
    return dict(index=i, group=ref["group"], mode=mode, prompt=ref["prompt"], stage=ref["stage"],
                ids=ref["ids"][:], state=snapshot(ref), assisted=False, reuse=0,
                scores=capture(ref["ids"]) if mode == "on" else None)


class Test(unittest.TestCase):
    def setUp(self):
        self.s = P["Study"]()

    def advance(self, count):
        for i in range(count):
            self.s.accept(row(self.s, i))

    def reject(self, r, reason):
        with self.assertRaisesRegex(ValueError, reason):
            self.s.accept(r)
        with self.assertRaisesRegex(ValueError, "closed"):
            self.s.accept(row(self.s, self.s.cursor))

    def test_synthetic(self):
        self.advance(16)
        out = self.s.finish()
        self.assertTrue(out["second_margin_flipped"])
        self.assertEqual(self.s.digits, [(16, 17), (19, 21)])
        self.assertEqual([r["index"] for r in self.s.refs if not r["exact"]], [12, 13])
        self.assertEqual([(r["opening"]["margin"], r["second"]["margin"])
                          for r in out["observations"][4:6]], [(-3.25, 2.5), (-3.25, -2.5)])
        self.assertFalse(out["launch_allowed"] or out["timing_eligible"] or out["additional_credit"])

    def test_no_probe_first(self):
        self.reject(row(self.s, 8), "order")

    def test_missing_control(self):
        self.advance(7)
        self.reject(row(self.s, 8), "order")

    def test_incomplete(self):
        self.advance(8)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.s.finish()

    def test_scope(self):
        for change in (dict(index=16), dict(prompt="a"*64), dict(reuse=1), dict(assisted=True),
                       dict(group="k32"), dict(stage="b"*64)):
            s = P["Study"]()
            with self.assertRaisesRegex(ValueError, "order"):
                s.accept(dict(row(s, 0), **change))

    def test_observed_control(self):
        self.reject(row(self.s, 8) | dict(mode="off"), "observed control")

    def test_forced_tail(self):
        r = row(self.s, 0)
        r["ids"][-1] += 1
        self.reject(r, "prediction drift")

    def test_changed_six_digit_answer(self):
        self.advance(4)
        r = row(self.s, 4)
        r["ids"][0] = 16
        self.reject(r, "prediction drift")

    def test_prefix(self):
        r = row(self.s, 0)
        r["state"]["prefix_after_decode"] = "a"*64
        self.reject(r, "prefix")

    def test_valid_but_different_state(self):
        self.advance(8)
        r = row(self.s, 8)
        r["state"] = snapshot(self.s.refs[0], "changed")
        self.reject(r, "active state drift")

    def test_plane(self):
        r = row(self.s, 0)
        r["state"]["final"]["planes"].pop()
        self.reject(r, "plane list")

    def test_feedback(self):
        self.advance(8)
        r = row(self.s, 8)
        page = bytearray(r["scores"]["metal"])
        page[V*2+20] ^= 1
        r["scores"]["metal"] = bytes(page)
        self.reject(r, "feedback")

    def test_nonfinite_tie_wrong_winner(self):
        for word, error in ((0x7f80, "nonfinite"), (0x4000, "tie"), (0x4080, "winner")):
            raw = bytearray(2*V)
            struct.pack_into("<H", raw, 32, 0x4000)
            struct.pack_into("<H", raw, 1000, word)
            with self.assertRaisesRegex(ValueError, error):
                P["decision"](bytes(raw), "bf16", 16, (16, 17))

    def test_overlay(self):
        files = O["render"]()
        reader, metal = files[O["READER"]], files[O["METAL"]]
        self.assertEqual(sha256(reader).hexdigest(), "34746ba9bc3d571542905bfaf1da0d2c26df7544ed28a89fdb375b043a6843c8")
        self.assertEqual(sha256(metal).hexdigest(), "bc7ee0849645b4ea46d1d632255ded32519181bac64932ca9e1350e7e479ce24")
        self.assertLess(reader.index(b"prediction.item"), reader.index(b"try elmCapture?"))
        self.assertLess(metal.index(b"dispatch(argmax"), metal.index(b"Buffer elmPage = nil"))
        self.assertLess(metal.index(b"[copy endEncoding]"), metal.index(b"commands[s] = cb"))
        with self.assertRaises(ValueError):
            O["once"]("aa", "a", "b")


if __name__ == "__main__":
    unittest.main()
