import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reader import Reader, background_ok, project, seal
from policy import Binding

KEY = Binding("project", 1, "cpu", "ids", "u32", 4)
DOC = tuple(range(13))


def oracle(ids):
    # Uncached scalar calculation via sufficient statistics, independent of ROW.
    n = sum_k = sum_v = sum_kv = 0
    answer = []
    for token in ids:
        k, v = (17*token+n) % 257, (31*token+7*n) % 251
        sum_k += k
        sum_v += v
        sum_kv += k*v
        n += 1
    token = ids[-1]
    for _ in range(8):
        q = token % 13
        token = ((sum_v+q*sum_kv)*257//(n+q*sum_k)) % 251
        answer.append(token)
        k, v = (17*token+n) % 257, (31*token+7*n) % 251
        sum_k += k
        sum_v += v
        sum_kv += k*v
        n += 1
    return tuple(answer)


class ByteReuse(unittest.TestCase):
    def setUp(self):
        self.reader = Reader(256, 32)
        self.pin, self.blob = seal(KEY, DOC, 12)
        self.reader.restore(self.pin, KEY, DOC, 12, self.blob)

    def test_shapes(self):
        for length, width, share in [(8192, 2048, 6144), (32704, 2044, 30660)]:
            key = replace(KEY, width=width)
            prompt = tuple(range(length))
            pin, blob = seal(key, prompt, share)
            reader = Reader(1024**2, 4096)
            reader.restore(pin, key, prompt, share, blob)
            for edit in (0, share-1, share, None):
                doc = prompt if edit is None else prompt[:edit]+(99999,)+prompt[edit+1:]
                control = reader.generate(key, doc, 0, 8)
                expected = share if edit is None else edit//width*width
                positions = []

                def observe(token, pos):
                    positions.append(pos)
                    return project(token, pos)

                with patch("reader.project", observe):
                    actual = reader.generate(key, doc, share, 8)
                self.assertEqual(positions, list(range(expected, length+7)))
                self.assertEqual(actual.reused, expected)
                self.assertEqual(control.reservation-actual.reservation, 8*expected)
                answer = oracle(doc)
                self.assertTrue(background_ok(control, actual, 100, 110, answer))
                wrong = replace(actual, predictions=(0,))
                self.assertFalse(background_ok(wrong, wrong, 100, 100, answer))
                self.assertFalse(background_ok(control, actual, 100, 111, answer))
                self.assertFalse(background_ok(control, actual, 100, None, answer))

    def test_private_cancel_and_retry(self):
        ref = Reader(256, 32).generate(KEY, DOC, 0, 8)
        private = DOC[:-1] + (500,)
        other = Reader(256, 32).generate(KEY, private, 0, 8)
        self.assertNotEqual(ref.predictions, other.predictions)
        observed = []

        def interrupt(token):
            observed.append(token)
            if len(observed) == 4:
                self.assertEqual(self.reader.charged, 160)
                nested = self.reader.generate(KEY, private, 12, 8)
                self.assertTrue(background_ok(other, nested, 100, 100, oracle(private)))
                return False
            return True

        result = self.reader.generate(KEY, DOC, 12, 8, interrupt)
        self.assertTrue(result.cancelled)
        self.assertEqual(result.predictions, ref.predictions[:4])
        self.assertFalse(background_ok(ref, result, 100, 50, oracle(DOC)))
        self.assertEqual(self.reader.charged, 96)
        self.assertIs(self.reader.entries[self.pin], self.blob)
        retry = self.reader.generate(KEY, DOC, 12, 8)
        self.assertTrue(background_ok(ref, retry, 100, 100, oracle(DOC)))

    def test_revocation(self):
        def revoke(_):
            self.reader.revoke(KEY)
            self.assertEqual(self.reader.charged, 160)
            return True

        self.assertTrue(self.reader.generate(KEY, DOC, 12, 8, revoke).cancelled)
        self.assertEqual(self.reader.charged, 0)
        with self.assertRaises(ValueError):
            self.reader.generate(KEY, DOC, 0, 8)

    def test_refusal_and_fallback(self):
        with self.assertRaises(MemoryError):
            self.reader.generate(KEY, DOC, 12, 17)
        self.assertEqual(self.reader.charged, 96)
        other = replace(KEY, scope="private")
        ref = Reader(256, 32).generate(other, DOC, 0, 8)
        fallback = self.reader.generate(other, DOC, 12, 8)
        self.assertEqual(ref, fallback)
        self.assertEqual(self.reader.charged, 0)
        for bad in (self.blob[:-1], bytes(len(self.blob))):
            with self.assertRaises(ValueError):
                self.reader.restore(self.pin, KEY, DOC, 12, bad)
            self.assertEqual(self.reader.generate(KEY, DOC, 12, 8), ref)


if __name__ == "__main__":
    unittest.main()
