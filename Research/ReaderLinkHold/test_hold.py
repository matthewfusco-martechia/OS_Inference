import runpy
import unittest
from pathlib import Path

A = runpy.run_path(str(Path(__file__).with_name('audit.py')))


class LinkHold(unittest.TestCase):
    def test_hold(self):
        self.assertEqual(A['check'](A['record']()), dict(linked=1, unrun=2,
            accepted=0, link_only=True, first_failure='temporary name', startup_eligible=False))

    def test_reject_altered(self):
        for k, changes in {
            'claims': dict(startup=True, timing=True, promotion=True),
            'result': dict(wrapper=0, acceptance=0, empty_scratch=[True]*2+[False],
                          link_exits=[0, 0, 0], diagnostic='', rpath_count=2),
            'survey': dict(swap_delta=[0, 0], gpu_range=[0, 0]),
            'inspection': dict(nonzero_padding_bytes=1, source_version=[42, 16, 1])
        }.items():
            for field, value in changes.items():
                d = A['record']()
                d[k][field] = value
                with self.subTest(field=field), self.assertRaises(ValueError):
                    A['check'](d)
