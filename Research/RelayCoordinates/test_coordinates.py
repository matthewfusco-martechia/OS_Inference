"""Only pinned public source and synthetic coordinate labels are used."""
from pathlib import Path
import runpy
import sys
import unittest

M = runpy.run_path(str(Path(__file__).with_name('coordinates.py')))
if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('Pass the Research directory before unittest options')
    ROOT = Path(sys.argv.pop(1)).resolve(strict=True)
else:
    ROOT = Path(__file__).resolve().parents[1]


class TestCoordinates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w, cls.maps = M['load'](ROOT)

    def test_summary(self):
        r = M['audit'](ROOT)
        self.assertEqual((r['query_head_rows'], r['sampled_rows'],
                          r['visible_pairs_per_layer'], r['representative_probability_checks']),
                         (1226360, 899, 21306778640, 516096))
        for field in ('hardware_verified', 'timing', 'authorized'):
            self.assertIs(r[field], False)

    def reject(self, fault, why):
        with self.assertRaisesRegex(ValueError, why):
            M['exchange'](self.w, self.maps, 15, 63, 39, 1018, 1022, fault)

    def test_k16_exchange(self):
        self.reject('half', 'probability')

    def test_rescale_row(self):
        self.reject('factor', 'factor')

    def test_stale_bank(self):
        self.reject('stale', 'probability')

    def test_strict_descriptor(self):
        self.reject('strict', 'probability')

    def test_mask_and_tail(self):
        for start, m in self.w['shapes'](32704):
            end = start+m
            def status(q, k):
                return M['label'](q, k, 5, start, end)[-2:]
            self.assertEqual(status(start, start-1), ('history', True))
            self.assertEqual(status(start, start), ('live', True))
            self.assertEqual(status(start, start+1), ('live', False))
            self.assertEqual(status(end-1, end), ('pad', False))
            self.assertEqual(status(end, 0), ('history', False))
            self.assertFalse(self.w['enabled'](32704, start, m, 32768, True))
            self.assertFalse(self.w['enabled'](32704, start, m, 33792))
        for s, m in self.w['shapes'](8192):
            self.assertFalse(self.w['enabled'](8192, s, m, 33792, True))

    def test_identity(self):
        with self.assertRaisesRegex(ValueError, 'coordinate identity'):
            M['decode'](bytes(299520))
        pins = M['PINS']
        key = next(iter(pins))
        old = pins[key]
        try:
            pins[key] = '0'*64
            with self.assertRaisesRegex(ValueError, 'layout.py'):
                M['load'](ROOT)
        finally:
            pins[key] = old

    def test_causal_cut_corruption(self):
        bad = dict(self.w)
        def shifted(s, m, b):
            full, stop = self.w['limits'](s, m, b)
            return full+1, stop
        bad['limits'] = shifted
        with self.assertRaisesRegex(ValueError, 'mask limits'):
            M['geometry'](bad)


if __name__ == '__main__':
    unittest.main()
