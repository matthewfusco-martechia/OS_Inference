import tempfile
import runpy
from pathlib import Path
import unittest

T = runpy.run_path(str(Path(__file__).resolve().with_name('tail.py')))
restore, fixture = T['restore'], T['fixture']


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=T['HERE'])
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.e = T['Example'](self.root)

    def held(self, reason):
        self.assertRaisesRegex(ValueError, reason, self.e.run)
        self.assertEqual(self.e.calls, [0])
        self.assertTrue((self.root/'journal/stopped').exists())

    def test_restore(self):
        self.assertFalse(self.e.run()['launch_allowed'])
        self.assertEqual([len(p[3].splitlines()) for p in self.e.retained[0]['packets']], [28,30])
        self.assertEqual(restore(self.root, self.e.retained, 2), dict(checked=2,launch_allowed=False,credit=False))

    def test_single(self):
        self.e.run(1)
        self.assertEqual(restore(self.root, self.e.retained, 1)['checked'], 1)

    def test_all_positions(self):
        result = self.e.run(21)
        self.assertEqual(result, dict(observations=21, launch_allowed=False, credit=False))
        self.assertEqual(self.e.calls, list(range(21)))
        self.assertEqual(restore(self.root, self.e.retained, 21)['checked'], 21)
        self.assertEqual(len(list((self.root/'journal').glob('[0-9][0-9]'))), 42)

    def test_alias_primary(self):
        def mutate(i, item):
            item['packets'][0] = ()
            return True
        self.e.primary = mutate
        self.held('primary changed')

    def test_alias_ack(self):
        store = self.e.write
        data, _ = fixture(1)
        self.e.finish = lambda *a: (data['packets'][0][0], data)
        def mutate(i, anchor):
            data['refs'][0][0] += 1
            return store(i, anchor)
        self.e.write = mutate
        self.held('changed during acknowledgement')

    def test_missing_earlier_ack(self):
        store = self.e.write
        def lose(i, anchor):
            if i == 1:
                (self.root/'tails/0').unlink()
            return store(i, anchor)
        self.e.write = lose
        self.assertRaisesRegex(ValueError, 'tail coverage', self.e.run, 3)
        self.assertEqual(self.e.calls, [0,1])

    def test_out_of_scope(self):
        for bad in (True, 22, 0, 1.0):
            self.assertRaisesRegex(ValueError, 'fixture scope', self.e.run, bad)
        self.assertFalse(self.e.calls)

    def test_echo_without_write(self):
        self.e.write = lambda i,a: a
        self.held('tail coverage')

    def test_different_write(self):
        write = self.e.write
        self.e.write = lambda i,a: (write(i,a+b' '),a)[1]
        self.held('tail substitution')

    def test_ack_lost_after_write(self):
        write = self.e.write
        self.e.write = lambda i,a: (write(i,a),None)[1]
        self.held('tail ack')
        self.assertRaises(ValueError, restore, self.root, self.e.retained, 1)

    def test_interrupted(self):
        def lost(i,a):
            raise KeyboardInterrupt()
        self.e.write = lost
        self.assertRaises(KeyboardInterrupt, self.e.run)
        self.assertTrue((self.root/'journal/01').is_file())
        self.assertEqual(self.e.calls,[0])
        self.assertRaisesRegex(ValueError,'tail coverage',restore,self.root,self.e.retained,1)

    def test_missing_tail_after_success(self):
        self.e.run()
        (self.root/'tails/1').unlink()
        self.assertRaisesRegex(ValueError,'tail coverage',restore,self.root,self.e.retained,2)

    def test_wrong_prefix(self):
        self.e.run()
        self.assertRaisesRegex(ValueError,'expected prefix',restore,self.root,fixture(1),2)
        self.assertRaisesRegex(ValueError,'tail coverage',restore,self.root,fixture(1),1)

    def test_crossed_tail(self):
        self.e.run()
        (self.root/'tails/0').write_bytes((self.root/'tails/1').read_bytes())
        self.assertRaisesRegex(ValueError,'tail substitution',restore,self.root,self.e.retained,2)

    def test_bad_event_valid_receiver(self):
        data, loads = fixture(1,True)
        self.assertEqual(len(T['C']['history'](data,T['L']['BUILD'],T['L']['ORIGIN'])),2)
        self.e.measure = lambda i,p: data['packets'][0][2:]
        self.e.finish = lambda i,b: (data['packets'][0][0],data)
        self.held('direct exit')
        self.assertFalse((self.root/'journal/01').exists())

    def test_bad_load(self):
        self.e.run(1)
        self.assertRaisesRegex(ValueError,'window digest',restore,self.root,(self.e.retained[0],(b'x',)),1)

    def test_bad_witness(self):
        self.e.run(1)
        self.e.retained[0]['files']['00.frame'] = b''
        self.assertRaisesRegex(ValueError,'frame binding',restore,self.root,self.e.retained,1)


if __name__ == '__main__':
    unittest.main()
