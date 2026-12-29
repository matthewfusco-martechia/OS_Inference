"""Synthetic CPU checks. No archive, model, prompt, child process or device."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import runpy
import unittest


HERE = Path(__file__).resolve().parent
G = runpy.run_path(str(HERE / "guard.py"))
picture, review = G["picture"], G["review"]


def planes(layout, end, change=None):
    # Only six distinct blocks. Object reuse here emulates an input byte
    # stream and makes no claims about physical pointer disjointness.
    widths = (64, 4, 4, 64, 4, 4) if layout == "g64" else (64, 8, 8, 64, 4, 4)
    data = []
    for index, width in enumerate(widths):
        data.append(b"".join(bytes((1 + 8 * index + head,)) * (end * width)
                             + bytes((512 - end) * width) for head in range(8)))
    data *= 40
    if change:
        p, h, r = change
        at = (h * 512 + r + 1) * widths[p % 6] - 1
        block = bytearray(data[p])
        block[at] ^= 1
        data[p] = bytes(block)
    return data


def cursor(lane):
    # Hand enumeration independent of the modelled while-loop.
    chat = lane == "chat"
    base, local = (160, 160) if chat else (32704, 2044)
    trace = [(lane, "emit", 1), (lane, "submit", base, local)]
    for i in range(1, 7):
        trace += [(lane, "submit", base + i, local + i), (lane, "wait", i - 1),
                  (lane, "stop" if chat and i == 6 else "emit", i + 1)]
    trace += [(lane, "drain", 6)] if chat else [(lane, "wait", 6), (lane, "emit", 8)]
    return tuple(trace + [(lane, "returned")])


CHAT = cursor("chat")
EVENTS = cursor("creator") + (("chat", "evaluated"),) + CHAT + (
    ("chat", "committed"), ("creator", "cancel"),
    ("creator", "checkpoint_rejected"), ("creator", "abort_once"))


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs = {}
        for layout in ("g64", "k32"):
            before = picture(layout, planes(layout, 160))
            after = picture(layout, planes(layout, 167))
            captures = (("evaluated", before),) + tuple(
                (phase, after) for phase in ("drained", "committed", "creator_aborted",
                                            "before_reconcile", "before_detach"))
            cls.refs[layout] = (layout, CHAT, after, EVENTS, captures)

    def test_both_profiles_and_accounting(self):
        for layout, row in (("g64", 46080), ("k32", 48640)):
            result = review(*self.refs[layout])
            self.assertEqual(result["active_bytes"], row * 166)
            self.assertEqual(result["ahead_bytes"], row)
            self.assertEqual(result["untouched_bytes"], row * 345)
            self.assertEqual(result["chat_charge"], 512 * row)
            self.assertEqual(result["pending_bytes"], 33792 * row)
            self.assertEqual(result["grant_bytes"], 0)
            self.assertFalse(result["live_authority"] or result["release_qualified"])

    def test_synthetic_padding_rule_misses_real_cursor(self):
        # Compare the synthetic 166-row fill with 167 possible native writes.
        for layout, (_, _, after, _, _) in self.refs.items():
            synthetic = picture(layout, planes(layout, 166))
            self.assertEqual(synthetic.active, after.active)
            self.assertEqual(synthetic.ahead, sha256(bytes(46080 if layout == "g64" else 48640)).digest())
            self.assertNotEqual(synthetic.ahead, after.ahead)

    def test_invisible_corruption_at_all_retention_boundaries(self):
        for layout, args in self.refs.items():
            corrupted = picture(layout, planes(layout, 167, (239, 7, 166)))
            self.assertEqual(corrupted.active, args[2].active)
            self.assertNotEqual(corrupted.ahead, args[2].ahead)
            captures = args[-1]
            for i in range(1, len(captures)):
                changed = captures[:i] + ((captures[i][0], corrupted),) + captures[i + 1:]
                with self.assertRaisesRegex(ValueError, "content"):
                    review(*args[:-1], changed)

    def test_prompt_and_padding(self):
        args = self.refs["k32"]
        for row in (159, 160, 166):
            wrong = picture("k32", planes("k32", 160, (1, 0, row)))
            with self.assertRaises(ValueError):
                review(*args[:-1], (("evaluated", wrong),) + args[-1][1:])
        for row in (167, 511):
            with self.assertRaisesRegex(ValueError, "cursor"):
                picture("k32", planes("k32", 167, (1, 7, row)))
        for row in (160, 165):
            changed = picture("k32", planes("k32", 167, (1, 7, row)))
            self.assertNotEqual(changed.active, args[2].active)
            with self.assertRaises(ValueError):
                review(*args[:-1], args[-1][:-1] + (("before_detach", changed),))

    def test_extent_and_profile(self):
        data = planes("g64", 167)
        for bad in (data[1:], data + data[:1], data[:-1] + [data[-1][:-1]]):
            with self.assertRaises(ValueError):
                picture("g64", bad)
        with self.assertRaises(ValueError):
            picture("k32", data)
        args = self.refs["k32"]
        for bad in (self.refs["g64"][2], replace(args[2], ahead=b"")):
            with self.assertRaises(ValueError):
                review("k32", CHAT, bad, EVENTS, args[-1])

    def test_missing_every_event_and_capture(self):
        args = self.refs["g64"]
        for idx in (1, 3, 4):
            for i in range(len(args[idx])):
                replaced = list(args)
                replaced[idx] = args[idx][:i] + args[idx][i + 1:]
                with self.assertRaises(ValueError):
                    review(*replaced)

    def test_extra_writes_stop_resume_and_wrong_abort(self):
        args = self.refs["g64"]
        for extra in (("creator", "submit", 32711, 2051), ("chat", "emit", 8),
                      ("creator", "resume"), ("creator", "abort_once")):
            with self.assertRaises(ValueError):
                review(*args[:3], EVENTS + (extra,), args[-1])
        for old, new in ((("creator", "emit", 1), ("creator", "emit", True)),
                         (("chat", "submit", 166, 166), ("chat", "submit", 166, 165)),
                         (("chat", "stop", 7), ("chat", "emit", 7)),
                         (("creator", "cancel"), ("chat", "cancel"))):
            altered = tuple(new if e == old else e for e in EVENTS)
            with self.assertRaises(ValueError):
                review(*args[:3], altered, args[-1])
        with self.assertRaises(ValueError):
            review(*args[:-1], args[-1][:-1] + args[-1][-2:-1])

    def test_reviewed_source_pins(self):
        root = HERE.parents[1]
        pins = {
            "Sources/OscillaEngine/Engine.cpp":
                "7fc895344fa73ede29fbc12bd0570adbbff376c45f1448c5b47bf3ef3425a2fe",
            "Sources/OscillaEngine/Metal/MetalBackend.mm":
                "3bf0380565cc7fbc3533cfbe2a94907ac35d127f25fad51cb91ace23c1dd5794",
            "Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift":
                "e86b7750198e8a548bb27a936e2731cab45788a74b876578aabe10014e7d4345",
            "Research/ProjectSession/StopContract.swift":
                "74d1d3483e13882e31c2fb944d1722e21663ff741a323a7acef0baffcb6aca72",
            "Review/Research/ProjectSharedKeys/stage.py":
                "5e42a80996409007bb910dc275fc6fe23817df9026a6da34ea6d2285585aec26",
            "Review/Research/ProjectPrivateWitness/Private.swift.in":
                "9d2c053b975562e1c4ebdead2728a6b6376067012d04ae6da34506eb8cd802d0",
        }
        for name, pin in pins.items():
            self.assertEqual(sha256((root / name).read_bytes()).hexdigest(), pin, name)


if __name__ == "__main__":
    unittest.main()
