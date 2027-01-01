from pathlib import Path
import runpy
import unittest

a = runpy.run_path(str(Path(__file__).with_name('audit.py')))


class Audit(unittest.TestCase):
    def test_projection(self):
        report = a['verify'](a['observed']())
        self.assertEqual(report['comparisons'], 10485760)
        self.assertFalse(report['eligible'] or report['speed_measured'])

    def test_terminal_status(self):
        for k in a['observed']()['guard']['exit']:
            row = a['observed']()
            row['guard']['exit'][k] = 1
            self.assertRaises(ValueError, a['verify'], row)

    def test_claims(self):
        for k in a['observed']()['claims']:
            row = a['observed']()
            row['claims'][k] = True
            self.assertRaises(ValueError, a['verify'], row)

    def test_samples(self):
        for k in ['startup', 'final', 'G', 'D', 'exit', 'eof', 'reap']:
            row = a['observed']()
            row['guard']['relative_ns'][k] = 0
            self.assertRaises(ValueError, a['verify'], row)
        row = a['observed']()
        row['guard']['sample_ns'].pop()
        self.assertRaises(ValueError, a['verify'], row)

    def test_unobserved_and_admission(self):
        for area, key in [('arithmetic','unchecked'), ('arithmetic','terminal_fp32'),
                          ('guard','peak_bytes'), ('shape','m'), ('admission','swapins_delta')]:
            row = a['observed']()
            row[area][key] += 1
            self.assertRaises(ValueError, a['verify'], row)

    def test_corruption(self):
        for names in [('x',), ('trace_fp',), ('plain_y', 'ref_y', 'trace_y')]:
            row = a['observed']()
            for name in names:
                row['arithmetic']['digests'][name] = 'f' * 64
            self.assertRaises(ValueError, a['verify'], row)
