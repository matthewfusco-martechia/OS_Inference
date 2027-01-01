from pathlib import Path
import json
import runpy
import unittest

HERE = Path(__file__).resolve().parent
r = runpy.run_path(str(HERE / 'replay.py'))


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = r['wire']()

    def test_exact_wire(self):
        result = r['review'](self.payload)
        self.assertEqual(json.loads(json.dumps(result)), json.loads((HERE / 'expected.json').read_text()))
        self.assertEqual(sum(x['fixed_slot_differences'] for x in result['planes'].values()), 1088)
        self.assertFalse(result['timing'] or result['corrected_gpu_arithmetic_verified'])

    def test_no_other_layout(self):
        for pos in (0, 132, 299519):
            bad = bytearray(self.payload)
            bad[pos] ^= 1
            self.assertRaises(ValueError, r['review'], bytes(bad))
        self.assertRaises(ValueError, r['review'], self.payload[:-1])

    def test_permutation_can_preserve_term_pairs_but_change_routing(self):
        other = r['load']('test_predict')['synthetic']()
        predict = r['load']('predict')
        a, b = [predict['wire_maps'](blob) for blob in (self.payload, other)]
        self.assertNotEqual(a[3], b[3])
        self.assertEqual(predict['terms'](a), predict['terms'](b))
        self.assertRaises(ValueError, r['review'], other)


if __name__ == '__main__':
    unittest.main()
