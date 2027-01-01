import json
import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

L = runpy.run_path(str(Path(__file__).resolve().with_name('lifetime.py')))
sample, J = L['sample'], L['C']['J']


class Trial(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory(dir=L['HERE'])
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.journal = self.root / 'journal'
        self.events = []
        (self.root / 'tails').mkdir(mode=0o700)

    def claim(self, i):
        if i:
            self.assertTrue((self.root / 'tails' / str(i-1)).is_file())
        self.events.append('claim')
        data = sample(i+1)
        return data['packets'][i][1], data['files'][f'{i:02}.challenge']

    def measure(self, i, pin):
        self.events.append('measure')
        data = sample(i+1)
        self.assertEqual(json.loads((self.journal / f'{2*i:02}').read_bytes())['payload'], pin)
        self.assertEqual(data['commitments'][i], pin)
        self.assertFalse((self.journal / f'{2*i+1:02}').exists())
        return data['packets'][i][2:]

    def finish(self, i, inner):
        self.events.append('exit')
        data = sample(i+1)
        return data['packets'][i][0], data

    def primary(self, i, observed):
        self.events.append('primary')
        return observed == sample(i+1)

    def acknowledge(self, i, anchor):
        self.events.append('ack')
        self.assertEqual(json.loads(anchor)['tail'],
                         json.loads((self.journal / f'{2*i+1:02}').read_bytes())['payload'])
        fd = os.open(self.root / 'tails', os.O_RDONLY | os.O_DIRECTORY)
        try:
            J['_append'](fd, str(i), anchor)
            return J['_read'](fd, str(i))
        finally:
            os.close(fd)

    def go(self):
        return L['exercise'](self.root, 2, self.claim, self.measure, self.finish, self.primary, self.acknowledge)

    def held(self, reason, entries=1, error=ValueError):
        with self.assertRaisesRegex(error, reason):
            self.go()
        self.assertTrue((self.journal / 'stopped').exists())
        self.assertEqual(len(list(self.journal.glob('[0-9][0-9]'))), entries)
        self.assertLessEqual(self.events.count('claim'), 1)

    def test_success(self):
        self.assertEqual(self.go(), dict(observations=2, launch_allowed=False, credit=False))
        self.assertEqual(self.events, ['claim','measure','exit','primary','ack']*2)
        for i in range(2):
            anchor = json.loads((self.root / 'tails' / str(i)).read_bytes())
            self.assertEqual(anchor['outer'], L['sha'](sample(i+1)['packets'][i][0]))
            self.assertEqual(anchor['previous'], sample(i)['receiver_tail'])

    def test_missing_precommit(self):
        with patch.object(J['Journal'], 'append_once', lambda h,p,r: L['sha'](r)):
            self.held('unconfirmed', 0)
        self.assertEqual(self.events, ['claim'])

    def test_crossed_marker(self):
        self.claim = lambda i: (sample(2)['packets'][1][1], b'z'*32)
        self.held('next identity', 0)
        self.assertFalse(self.events)

    def test_interrupted(self):
        def interrupt(*args):
            raise KeyboardInterrupt('lost exit')
        self.finish = interrupt
        self.held('lost exit', error=KeyboardInterrupt)
        self.assertEqual(self.events, ['claim','measure'])

    def test_crossed_outer(self):
        self.finish = lambda i,inner: (b'wrong', sample(1))
        self.held('crossed exit')

    def test_crossed_stdout(self):
        self.measure = lambda i,pin: (*sample(1)['packets'][0][2:4], b'wrong')
        self.held('crossed exit')

    def test_crossed_challenge(self):
        self.claim = lambda i: (sample(1)['packets'][0][1], b'z'*32)
        self.measure = lambda i,pin: sample(1)['packets'][0][2:]
        self.held('crossed delivery')
        self.assertNotIn('ack', self.events)

    def test_primary_refuses(self):
        self.primary = lambda i,d: False
        self.held('primary refusal')

    def test_actual_end_check(self):
        data = sample(1, extra_row=True)
        self.finish = lambda i,inner: (data['packets'][0][0], data)
        self.primary = lambda i,d: True
        self.held('prefix|cursor|state|rows')

    def test_lost_ack(self):
        self.acknowledge = lambda i,a: None
        self.held('tail ack', 2)

    def test_crossed_ack(self):
        self.acknowledge = lambda i,a: a+b' '
        self.held('tail ack', 2)


if __name__ == '__main__':
    unittest.main()
