from pathlib import Path
import runpy
import unittest
import json

HERE = Path(__file__).resolve().parent
m = runpy.run_path(str(HERE/'results.py'))
evaluate = m['evaluate']


def observation(i):
    return dict(layer=i, blocks=24, bytes=148_242_432, input_bytes=58_720_256,
                samples=2, sample_high_bytes=2**30, cpu=[[80,80]]*4, gpu=[0]*4, swap_delta=[0,0],
                statuses=dict(child=0,reap=0,supervisor=0,wrapper=0,review=0,scoring=0),
                input='ab'[i]*64, expected='cd'[i]*64, observed='cd'[i]*64,
                changes=[], decision='exact_boundary')


def divergent():
    return dict(observation(0),observed='f'*64,changes=[dict(chunk=0,field='rq',byte=1,wire_byte=1)],
                decision='hold_divergence')


class Results(unittest.TestCase):
    def test_observations(self):
        rows = json.loads((HERE/'comparison.json').read_bytes())
        out = evaluate(rows)
        self.assertEqual([a['decision'] for a in rows],[t['decision'] for t in out['layers']])
        self.assertEqual(out['comparable_requests'],0)
        self.assertFalse(any(out[k] for k in ('timing','promotion','hidden_verified','standard_qualified')))

    def test_exact_limit(self):
        r = evaluate([observation(0),observation(1)])
        self.assertEqual([x['matched_blocks'] for x in r['layers']],[24,24])
        self.assertFalse(r['timing'])

    def test_order(self):
        self.assertEqual(evaluate([divergent()])['layers'][0]['matched_blocks'],23)
        for rows in ([],[observation(1)],[observation(0)]*2,[divergent(),observation(1)],
                     [observation(0),dict(observation(1),input='a'*64)]):
            self.assertRaises(ValueError,evaluate,rows)

    def test_status(self):
        for k in observation(0)['statuses']:
            for bad in (1,False,None):
                a = observation(0)
                a['statuses'][k] = bad
                self.assertRaises(ValueError,evaluate,[a])

    def test_conflict(self):
        for key,val in [('layer',False),('changes',[]),('decision','exact_boundary'),('gpu',[99]*4),
                        ('sample_high_bytes',12<<30),('swap_delta',[0,4]),('bytes',1),('samples',1),
                        ('timing',True),('observed','c'*64)]:
            self.assertRaises(ValueError,evaluate,[dict(divergent(),**{key:val})])

    def test_extent(self):
        for key,val in [('chunk',True),('field','context'),('wire_byte',2),('byte',-1)]:
            row = divergent()
            row['changes'][0][key] = val
            self.assertRaises(ValueError,evaluate,[row])
        row = divergent()
        row['changes'] *= 2
        self.assertRaises(ValueError,evaluate,[row])

    def test_recount(self):
        observed = json.loads((HERE/'counts.json').read_bytes())
        entries = json.loads((HERE/'comparison.json').read_bytes())[0]
        tensors = observed['contexts']
        self.assertTrue(all(observed[k] is False for k in ('model','timing','correction')))
        self.assertEqual(len(tensors),2)
        self.assertEqual(len(entries['changes']),2)
        for i, (p, ch) in enumerate(zip(tensors, entries['changes'],strict=True)):
            self.assertEqual((ch['chunk'],ch['field'],ch['byte']//2),(i,'context',p['first']))
            self.assertEqual(p['words'],2048*40*128)
            self.assertLessEqual(p['sign_bit_different']+p['one_step_same_sign'],p['unequal'])
            self.assertLessEqual(p['unequal'],p['words'])
        self.assertEqual(sum(t['unequal'] for t in tensors),2_661_555)
        self.assertEqual(len(observed['rows']),4)
        total = observed['aggregate']
        self.assertEqual({k:sum(r[k] for r in observed['rows']) for k in total},total)
        self.assertEqual([r['divergent'] for r in observed['rows']],[0,304,422,483])
        self.assertEqual(total['total'],20480)
        for k in ('stock_cut','control_full'):
            self.assertEqual(total[k],total['total'])
        for k in ('distinct','full_cut','divergent'):
            self.assertEqual(total[k],1209)
        self.assertEqual(total['distinctive'],960)
        self.assertEqual(total['unresolved'],0)
