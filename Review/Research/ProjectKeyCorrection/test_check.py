"""CPU-only boundary and refusal cases, using artificial words."""
from pathlib import Path
import runpy
import unittest


K = runpy.run_path(str(Path(__file__).resolve().with_name("check.py")))
bf, stock, choose, apply, replay, locate = (K[k] for k in
    ("bf", "stock", "choose", "apply", "replay", "location"))


class KeyCorrection(unittest.TestCase):
    def setUp(self):
        self.words = K["P"]["fixture"](7)
        _, self.fields, self.old = stock(self.words)
        self.word = choose(self.words, self.old[0])

    def test_original_nibbles_and_rounding(self):
        self.assertEqual(self.fields, ((1906427110, 134950239, 3589741084, 1314947250), 15957, 49184))
        self.assertEqual([v[1] for v in self.old], [0.412109375, 0.412109375, 0.40625])
        self.assertEqual(self.word, 0x80083f40)
        self.assertEqual(replay(self.words, self.fields, "off", 0), self.old)
        self.assertEqual(replay(self.words, self.fields, "shadow", self.word), self.old)
        result = replay(self.words, self.fields, "correct", self.word)
        for expected, actual in zip(self.old, result):
            self.assertEqual(actual[:8] + actual[9:], expected[:8] + expected[9:])
            self.assertEqual(actual[8], 0.75)
        self.assertEqual(bf(1 + 2**-8), 0x3f80)
        self.assertEqual(bf(1 + 3 * 2**-8), 0x3f82)

    def test_tie_and_zero(self):
        words = list(map(bf, [0.375] * 30 + [0., 1.]))
        _, fields, old = stock(words)
        value = choose(words, old[0])
        self.assertEqual(value, 0x80000000 | words[0])
        with self.assertRaises(ValueError):
            replay(words, fields, "correct", value | 1 << 16)
        for v in (0, 3, -5):
            w = [bf(v)] * 32
            _, f, x = stock(w)
            self.assertEqual(choose(w, x[0]), 0)
            self.assertEqual(replay(w, f, "correct", 0), x)
        # Channel 31 and an exact BF16 zero must remain representable.
        for v in (0, 0x8000, 0xc080):
            self.assertEqual(K["bits"](apply(self.old, 0x801f0000 | v)[0][31]), v << 16)

    def test_reject_corrupt_or_misrouted(self):
        codes, scale, bias = self.fields
        for bad in (((codes[0] ^ 1,) + codes[1:], scale, bias),
                    (codes, scale ^ 1, bias), (codes, scale, bias ^ 1),
                    (codes, 0x7fc0, bias), (codes, float(scale), bias)):
            with self.assertRaises(ValueError):
                replay(self.words, bad, "correct", self.word)
        for mode, word in (("off", self.word), ("shadow", 0), ("correct", self.word ^ 1),
                           ("correct", self.word ^ (1 << 16)), ("other", self.word)):
            with self.assertRaises(ValueError):
                replay(self.words, self.fields, mode, word)
        for word in (False, -1, 2**32, 1, 0x80200000, 0x80007f80, 0x8000ffff, 0x80000001):
            with self.assertRaises(ValueError):
                apply(self.old, word)
        for bad in (self.words[:-1], self.words * 2, [0x7f80]*32, [0xffff]*32, [True]*32,
                    [1]*32, [65536]*32, [0xff7f, 0x7f7f]*16):
            with self.assertRaises(ValueError):
                stock(bad)

    def test_history_only(self):
        self.assertIsNone(locate("prefill", 0, 0, 0, 0, 0))
        self.assertIsNone(locate("prefill", 2044, 0, 0, 2044, 0))
        self.assertEqual(locate("prefill", 2044, 0, 0, 2043, 2), (2043 * 4 + 2) * 4)
        self.assertIsNone(locate("prefill", 32703, 1, 4, 32703, 1))
        self.assertEqual(locate("decode", 32704, 1, 4, 32703, 1), (8 * 33792 + 32703)*16 + 4)
        self.assertIsNone(locate("decode", 32766, 0, 0, 32704, 0))
        self.assertIsNone(locate("decode", 32766, 0, 0, 32766, 0))
        for args in (("prefill", 2045, 0, 0, 0, 0), ("prefill", 30660, 0, 0, 32703, 0),
                     ("decode", 32767, 0, 0, 0, 0), ("decode", 32704, 0, 0, 32705, 0),
                     ("decode", 32704, 40, 0, 0, 0), ("decode", 32704, 0, 40, 0, 0),
                     ("decode", 32704, 0, 0, -1, 0), ("decode", 32704, 0, 0, 0, 4),
                     ("value", 32704, 0, 0, 0, 0)):
            with self.assertRaises(ValueError):
                locate(*args)

    def test_storage_and_pitch(self):
        b = K["budget"]()
        self.assertEqual(b["selections"], 41861120)
        self.assertEqual(b["candidate_coordinates"], 1339555840)
        self.assertEqual(b["stored_prompt_bytes"], 167444480)
        self.assertEqual(b["pitched_sidecar_bytes"], 165 << 20)
        self.assertEqual(b["inactive_sidecar_bytes"] + b["stored_prompt_bytes"], 165 << 20)
        self.assertEqual(b["total_with_corrected_reserve_bytes"], 1954283520)
        self.assertEqual(b["nominal_headroom_bytes"], 730071040)
        self.assertEqual(b["prefill_bytes_one_read_per_historical_slot"], 1423272960)
        self.assertEqual(b["decode_bytes_one_read_per_historical_slot"], 10549002240)
        self.assertEqual(K["address_probe"](), {"unique_slots": 448, "checked_reads": 6400})
        self.assertEqual(K["offset"](39, 7, 32703, 3) + 4, (165 << 20) - 1088*16)
        with self.assertRaises(ValueError):
            K["offset"](39, 7, 32704, 3)

    def test_cancellation_and_aggregate(self):
        r = K["analyze"]()
        self.assertFalse(r["model_executed"] or r["physical_trial_authorized"] or r["quality_claim"])
        self.assertEqual((r["groups"], r["selected"]), (160, 132))
        self.assertEqual(r["affine_and_extension_sha256"],
                         "1bb3f04646fe26d8a0516ad24eb44f848916e32a41527f11696906f3add2aa3c")
        for path, expected in zip(K["paths"], ((596, 227, 457), (595, 227, 458), (585, 227, 468))):
            trial = r["arithmetic"][path]
            self.assertEqual((trial["dot_better"], trial["dot_equal"], trial["dot_worse"]), expected)
            self.assertEqual(trial["worse_coordinates"], 0)
            self.assertLess(trial["sse_after"], trial["sse_before"])
            rank = r["rank_reversal"][path]
            self.assertEqual(rank["exact"][0], rank["stock"][0])
            self.assertGreater(rank["stock"][0], rank["stock"][1])
            self.assertLess(rank["corrected"][0], rank["corrected"][1])


if __name__ == "__main__":
    unittest.main()
