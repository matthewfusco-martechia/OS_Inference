"""Exercise real receipt logic with public synthetic cache and grading dependencies."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import argparse
import json
import runpy
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root',type=Path,default=ROOT)
    args, remaining = parser.parse_known_args()
    ROOT = args.root.resolve()
R = ROOT/'Research'
check = runpy.run_path(str(HERE/'clock.py'))['check']


def pinned(path,digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError('source drift')
    return raw


suite = R/'FitTransferIntegrity/test_veto.py'
pinned(suite,'d5dca569ab2fbd936b67b8f0ec9aab191c75a364c7ccc469e2b52cbbaf5f8a3a')
pinned(suite.with_name('veto.py'),'4679cc44987e6729a42660bebeb09a5ecf5ca5f12206f40b2d68000044df3eec')
pinned(ROOT/'Review/Research/ProjectGeneratedHistory/review.py',
       'ac0ff5ec0f9e4db11bc3821df2e2938217bbd92b301a182afc4330cd26ffb324')
T = runpy.run_path(str(suite))
V = T['v']
design = json.loads(pinned(R/'FitTransferRetry/registration.json',
                   'f4878be22717e54d2ad35cbaf69ab62bba68a6d2008f25f76b31de43d90bf526'))


def populate(raw):
    n = len(raw['token_ids'])
    raw.update(callback_ns=[1_000_000_000+i*10_000_000 for i in range(n)],
               ttft_s=1,first_text_s=1.001,decode_tps=100)


class Clock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        T['Review'].setUpClass()

    def setUp(self):
        self.panel = T['Review']()
        self.panel.setUp()
        for r in self.panel.rows:
            populate(r['result'])

    def test_registered_lengths(self):
        jobs = design['jobs']
        self.assertEqual(len(set(j['prompt'] for j in jobs)),7)
        self.assertEqual(sum(j['transfer'] for j in jobs),6)
        self.assertEqual(sum(j['fields']*j['transfer'] for j in jobs),32)
        self.assertEqual(self.panel.audit()['checked'],21)
        for i,(j,r) in enumerate(zip(jobs,self.panel.rows,strict=True)):
            self.assertEqual((j['index'],j['name'],j['mode']),(i,*T['X']['SCHEDULE'][i]))
            self.assertEqual(len(r['result']['token_ids']),7*j['fields'])
            self.assertEqual(check(r),dict(checked=True,credit=False,launch_allowed=False))

    def test_resealed_impossible_clocks(self):
        # The pinned prior checks accept a complete synthetic panel containing
        # each changed field. Rehashing the fixture does not repair the clock.
        for i,key,value in [(0,'first_text_s',2.5),(1,'ttft_s',.9),
                            (5,'decode_tps',63/.27),(20,'first_text_s',None)]:
            with self.subTest(i=i,key=key):
                r = self.panel.rows[i]
                r['result'][key] = value
                self.assertEqual(self.panel.audit()['checked'],21)
                self.assertRaises(ValueError,check,r)
                populate(r['result'])

    def test_wrong_sham_remains_a_control(self):
        # Two wrong synthetic fields in the off/shadow bridge. No historical IDs.
        t = self.panel
        t.ctx,t.files,t.forced,t.doc,t.binding = deepcopy((t.ctx,t.files,t.forced,t.doc,t.binding))
        target = t.ctx['anchor']['sham']['target']
        wrong = target[:6]+target[6:][::-1]
        self.assertEqual(sum(a==b for a,b in zip(target,wrong)),6)
        ids = T['tokens'](wrong)
        full = ids+[0]*(64-len(ids))
        t.ctx['anchor']['sham']['ids'] = full
        for i in (0,1):
            t.rows[i]['result']['token_ids'] = ids
            t.forced[i]['token_ids'] = full
            t.files[f'{i:02}.result.json'] = json.dumps(t.forced[i]).encode()
            t.doc['cases'][i]['state']['predictions_sha256'] = T['pin'](full)
        h = T['pin']({k:sha256(b).hexdigest() for k,b in t.files.items()})
        t.doc['evidence'] = t.binding['evidence'] = h
        for r in t.rows:
            r['result']['forced_evidence'] = h
        self.assertEqual(t.audit()['checked'],21)
        self.assertTrue(all(check(r)['checked'] for r in t.rows))
        t.rows[0]['result']['token_ids'] = T['tokens'](target)
        self.assertRaises(ValueError,t.audit)

    def test_missing(self):
        row = self.panel.rows[0]
        del row['result']['decode_tps']
        self.assertEqual(self.panel.audit()['checked'],21)
        self.assertRaisesRegex(ValueError,'missing clock',check,row)

    def test_clock_bounds(self):
        r = self.panel.rows[0]
        for key,value in [('ttft_s',True),('first_text_s',1.011),('first_text_s',.5),
                          ('decode_tps',float('inf')),('decode_tps',float('nan')),
                          ('decode_tps',0),('ttft_s',1.000000002)]:
            r['result'][key] = value
            self.assertRaises(ValueError,check,r)
            populate(r['result'])

    def test_terminal_and_count(self):
        r = self.panel.rows[0]
        for n in (2,28,56,64):
            r['result']['token_ids'] = [15]*(n-1)+[151645]
            populate(r['result'])
            self.assertTrue(check(r)['checked'])
            r['result']['callback_ns'].pop()
            self.assertRaises(ValueError,check,r)
            for end in (151643,15):
                r['result']['token_ids'][-1] = end
                populate(r['result'])
                self.assertRaises(ValueError,check,r)

    def test_leading_space_and_deadline(self):
        r = self.panel.rows[0]
        r['result']['token_ids'][0] = 220
        self.assertRaisesRegex(ValueError,'first digit',check,r)
        r['result']['first_text_s'] = 1.011
        self.assertTrue(check(r)['checked'])
        r['trace']['elapsed_ns'] = r['result']['callback_ns'][-1]-1
        self.assertRaisesRegex(ValueError,'callback range',check,r)


if __name__ == '__main__':
    unittest.main(argv=['test_clock.py',*remaining])
