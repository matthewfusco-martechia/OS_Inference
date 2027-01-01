"""The public replay checks an aggregate. It never executes a reader."""
import copy
from pathlib import Path
import runpy
import unittest


HERE = Path(__file__).resolve().parent
a = runpy.run_path(str(HERE / 'audit.py'))
D = a['read'](HERE / 'observed.json', a['PIN'])


class Test(unittest.TestCase):
    def reject(self, cases):
        for path, bad in cases:
            with self.subTest(path=path, bad=bad):
                data = copy.deepcopy(D)
                obj = data
                for key in path[:-1]:
                    obj = obj[key]
                obj[path[-1]] = bad
                with self.assertRaises(ValueError):
                    a['audit'](data)

    def test_aggregate(self):
        self.assertEqual(a['audit'](D), dict(linked=3, pages=35031, startup=False))

    def test_roles(self):
        self.reject([(('images', 1, 'product'), D['images'][2]['product']),
                     (('images', 0, 'product'), '0'*64),
                     (('images', 0, 'policy_edges'), False),
                     (('images', 1, 'policy_edges'), 0),
                     (('images', 2, 'role'), 'sham')])

    def test_stops(self):
        self.reject([(('images', 1, 'parsed'), 'pass'),
                     (('images', 0, 'parser_stops'), []),
                     (('prior_refusal_retained',), False),
                     (('prior_listing_exit',), 0), (('original_parser_exit',), 0)])

    def test_build(self):
        self.reject([(('link_exits', 1), 1), (('guards',), 0), (('wrapper',), False),
                     (('completed_links', 2), 2), (('empty_scratch_counts', 5), 2),
                     (('logs_sha256', 2), ''), (('closed_ns',), D['ceiling_ns'])])

    def test_host(self):
        self.reject([(('survey', 'steady_ns'), 299_999_999_999), (('ac',), False),
                     (('admission', 2, 1), 16), (('admission', 0, 0, 1), 64),
                     (('swap_change_on_job', 0), 1)])

    def test_extent(self):
        self.reject([(('images', 0, 'text_offset'), 0), (('images', 1, 'pages'), 11676),
                     (('images', 2, 'last_page_bytes'), 4096),
                     (('images', 1, 'declared_extent'), 0),
                     (('images', 2, 'declared_base'), 7752)])

    def test_startup(self):
        self.reject([(('images', 0, 'flagged', 4), True), (('images', 1, 'trust'), True),
                     (('images', 1, 'signature_check_exit'), 1), (('manual_review',), False),
                     (('cache_measurement',), True), (('launch',), True), (('model',), True)])
