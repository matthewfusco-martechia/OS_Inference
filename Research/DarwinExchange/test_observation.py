"""Check the public timing and exit summary against known synthetic bytes."""
from pathlib import Path
import hashlib
import json
import unittest

HERE = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Observation(unittest.TestCase):
    def setUp(self):
        raw = (HERE / 'observed.json').read_bytes()
        self.assertEqual(digest(raw), '8d7e285278b8f0ef2e9ab68fb37aa7464bc3088e60d55cff815a61d00aa98f35')
        self.data = json.loads(raw)

    def test_fixed_bytes(self):
        output = bytes([123, 125, 10])
        frame = b'FITEND01' + b'Z' * 32 + hashlib.sha256(output).digest() + bytes(1304)
        ack = b'FITACK01' + hashlib.sha256(frame).digest()
        self.assertEqual((len(frame), len(ack)), (1376, 40))
        self.assertEqual(self.data['frame_and_ack'], digest(frame + ack))
        self.assertEqual(self.data['stdout'], digest(output))
        self.assertEqual(self.data['source'], digest((HERE / 'Exchange.swift').read_bytes()))

    def test_deadlines(self):
        order = ('handoff registered frame_eof readback armed before_ack_close vnode stdout '
                 'exit_note direct_exit reap clear closed').split()
        times = self.data['offset_ns']
        self.assertEqual(set(order), set(times))
        self.assertEqual(times['handoff'], 0)
        self.assertTrue(all(times[a] <= times[b] for a, b in zip(order, order[1:])))
        self.assertLess(times['closed'], 2_000_000_000)
        self.assertLess(times['closed'] - times['stdout'], 250_000_000)
        self.assertEqual(times['closed'] - times['stdout'], self.data['stdout_to_close_ns'])

    def test_stopped_scope(self):
        r = self.data
        self.assertEqual(r['exits'], [0, 0])
        self.assertEqual([r[k] for k in ('wrapper_exit', 'supervisor_exit', 'replay_exit',
                                         'worker_exit', 'reap')], [0] * 5)
        self.assertTrue(r['ac'] and r['guards_swaps_unchanged'] and r['guards'] == 13)
        for key in ('model', 'comparison_credit', 'group_live'):
            self.assertIs(r[key], False)
