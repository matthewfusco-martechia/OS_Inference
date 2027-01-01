"""Check the public summary against the reviewed decisions. No local run receipts needed."""
from hashlib import sha256
from pathlib import Path
import unittest
import json


class Evidence(unittest.TestCase):
    def setUp(self):
        raw = Path(__file__).with_name('observed.json').read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), 'd6ca27873d67b4752de5beb128b4f433bd674f0722c0c6a46a2a552d949b5184')
        self.study = json.loads(raw)

    def test_distinct_attempts(self):
        a, b = self.study['attempts']
        self.assertEqual([a['number'], b['number']], [278, 282])
        self.assertNotEqual(a['source'], b['source'])
        self.assertNotEqual(a['journal'], b['journal'])
        for row in (a, b):
            self.assertEqual(row['compiler_exit'], [0, 0])
            self.assertFalse(row['swift_marker'])
            self.assertEqual(row['replay_exit'], 0)
        self.assertEqual((a['terminal'], a['first_error'], a['decision']),
                         ('stop', 'temporary name', 'hold'))
        self.assertEqual((a['supervisor_exit'], a['wrapper_exit']), (1, 1))
        self.assertEqual((b['terminal'], b['first_error'], b['decision']),
                         ('closed', None, 'pass syntax only'))
        self.assertEqual((b['supervisor_exit'], b['wrapper_exit']), (0, 0))

    def test_scope(self):
        self.assertEqual(sum(self.study['swift_cache'].values()), 113)
        self.assertEqual(self.study['executables'], 0)
        self.assertEqual(self.study['worker_launches'], 0)
        self.assertEqual(self.study['measurements'], [])
