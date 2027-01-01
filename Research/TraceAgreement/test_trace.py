"""Generated frames exercise the comparator, without a GPU or device data."""

from pathlib import Path
import runpy
import unittest

P = runpy.run_path(str(Path(__file__).with_name("compare.py")))
FILL = P["FILL"]
SLOTS = P["SLOTS"]
compare = P["compare"]


def fake(slot):
    c, r, h, s, k = P["coordinate"](slot)
    if k < 0:
        return (FILL,) * 768
    u = [0] * 768
    u[:8] = [0x61363257, c, r, h, k, int(s > 0), s, h // 5]
    if s < 2:
        u[14] = FILL
    begin = 752 if s == 2 else 624
    u[begin:] = [FILL] * (768 - begin)
    return tuple(u)


def changed(x, k, word):
    return x[:k] + (word,) + x[k + 1:]


class FrameTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = b"".join(P["RECORD"].pack(*fake(i)) for i in range(SLOTS))

    def test_equal(self):
        r = compare(self.frames, self.frames)
        self.assertTrue(r["same"])
        self.assertEqual(r["occupied"], 2816)
        self.assertEqual(r["total_words"], 2359296)
        self.assertEqual(r["active_fields"]["normalized"], 131072)
        self.assertEqual(r["active_fields"]["header"], 43264)
        self.assertEqual(r["active_fields"]["unused"], 0)

    def test_signed_zero(self):
        index = 1537
        k = (768 * index + 407) * 4
        a = bytearray(self.frames)
        a[k + 3] ^= 0x80
        a[4 * (768 * 3071 + 17)] ^= 1
        r = compare(self.frames, bytes(a))
        self.assertFalse(r["same"])
        self.assertEqual(r["first"], [2048, 21, 1, "first_carry", 39])
        self.assertEqual(sum(r["different"].values()), 2)
        self.assertEqual(r["different"]["logits"], 1)

    def test_index_bounds(self):
        for i in (-1, SLOTS, False, 1.0):
            with self.assertRaises(ValueError):
                P["coordinate"](i)
        self.assertEqual(P["coordinate"](3071), (1, 4095, 4, 2, 4064))

    def test_short_or_mutable(self):
        for bad in (self.frames[:-1], self.frames + b"x", memoryview(self.frames)):
            with self.assertRaises(ValueError):
                compare(self.frames, bad)

    def test_stale_tags_on_both_sides(self):
        for i, j in [(1, 2), (1, 193), (1536, 2304), (1, 1537)]:
            with self.assertRaisesRegex(ValueError, "position"):
                P["record"](P["counters"](), i, fake(j), fake(j))

    def test_absent_slab(self):
        with self.assertRaisesRegex(ValueError, "absent"):
            P["record"](P["counters"](), 0, fake(0), changed(fake(0), 0, 0))

    def test_bad_padding(self):
        for i, k in [(1, 14), (1, 624), (2, 752), (1536, 767)]:
            with self.assertRaises(ValueError):
                P["record"](P["counters"](), i, changed(fake(i), k, 0), fake(i))

    def test_nonfinite(self):
        for i, k, word in [(1, 8, FILL), (2, 14, 0x7f800000), (2, 751, 0x7fc00000)]:
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                P["record"](P["counters"](), i, fake(i), changed(fake(i), k, word))

    def test_context_rejection(self):
        with self.assertRaisesRegex(ValueError, "MLX blocks"):
            P["check_outputs"]([b"a", b"b"], self.frames, self.frames)
        with self.assertRaisesRegex(ValueError, "extent"):
            P["check_outputs"]([bytes(P["CONTEXT"])] * 2, self.frames, self.frames)

    def test_field_edges(self):
        i = 2
        for name, end in P["FIELD"][:-1]:
            r = P["counters"]()
            first = P["record"](r, i, fake(i), changed(fake(i), end - 1, 1))
            self.assertEqual(first[3], name)
            self.assertEqual(r["different"][name], 1)
