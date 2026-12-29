"""No materialization or live device paths. Verify the solver against finite exhaustive search."""
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement
from pathlib import Path
import copy
import runpy
import unittest

M = runpy.run_path(str(Path(__file__).resolve().with_name('breakdown.py')))


def clocks(d, q, s):
    return dict(submission=d,queue=q,service=s,intended=d+q+s,submitted=q+s)


def history():
    rows = []
    for i in range(100):
        left = i%2 == 0
        # Deliberately anti-correlate queue and service. The idle and
        # loaded order statistics represent different pairs.
        idle = clocks(0,0,100+i)
        loaded = clocks(3,i,250-2*i)
        rows.append(dict(pair=i,order='alone_first' if left else 'agents_first',
            idle=dict(index=2*i+int(not left),ns=idle),busy=dict(index=2*i+int(left),ns=loaded,value=i)))
    return rows


def event():
    return dict(opened_ns=10_000_000,due_ns=11_000_000,value=1,submit_ns=11_800_000,
                received_ns=11_900_000,chat=dict(begin_ns=13_000_000,visible_ns=15_000_000),
                agent_a=dict(polls=[dict(rows=2044,layer=1,at_ns=11_600_000),
                                    dict(rows=2044,layer=2,at_ns=13_000_000)]))


class Evidence(unittest.TestCase):
    def test_read_only_link_and_visibility(self):
        r = M['audit'](True)
        self.assertFalse(r['admission'])
        for kind,(ref,due,actual,slot,idle,miss,queue) in {
            'prompt':(235877041,294660375,284654875,45,93,66,1932329),
            'generation':(235135417,287178750,287169000,40,0,100,23919749),
        }.items():
            t = r['tails'][kind]
            self.assertEqual(len(t['pairs']),100)
            self.assertFalse(t['release_qualified'] or t['timing_met'])
            self.assertEqual(t['quality']['matched_states'],400)
            self.assertEqual(t['quality']['loaded']['agent_a']['correct'],0)
            self.assertEqual(t['quality']['loaded']['agent_b']['correct'],100)
            self.assertEqual(t['quality']['loaded']['chat']['correct'],100)
            self.assertEqual(t['budget_sensitivity']['scheduled_fixed_sender']['tight_cap_ns'],queue)
            for key,x in [('intended',due),('submitted',actual)]:
                j = t['p95'][key]
                self.assertEqual((j['idle_ns'],j['loaded_ns'],j['loaded_rank_pair'],j['idle_rank_pair']),
                                 (ref,x,slot,idle))
                self.assertEqual(sum(j['loaded_components_ns'].values()),x)
                self.assertEqual(sum(j['loaded_queue_ns'].values()),j['loaded_components_ns']['queue'])
            self.assertEqual(t['p95']['intended']['over_gate'],miss)
        p = r['tails']['prompt']['budget_sensitivity']['prompt']
        self.assertEqual(p['observed_receipt']['least_scheduled_misses_by_extra_positions'],[66,32,9,6,5,4])
        self.assertEqual(p['instant_at_due']['least_scheduled_misses_by_extra_positions'],[50,8,5,4,3,3])
        g = r['tails']['generation']['budget_sensitivity']['generation']
        self.assertEqual(g['zero_after_request_misses'],100)

    def test_pin_mismatch(self):
        with self.assertRaises(ValueError):
            M['H']['read'](Path(__file__).resolve(),'0'*64)

    def test_rank_reconciliation(self):
        rows = history()
        got = M['clocks'](rows,'intended')
        self.assertEqual((got['loaded_rank_pair'],got['idle_rank_pair']),(5,94))
        self.assertEqual((got['loaded_ns'],got['idle_ns']),(248,194))
        self.assertEqual(got['matched_idle_ns'],105)
        self.assertEqual(got['matched_idle_minus_idle_rank_ns'],-89)
        self.assertEqual(sum(got['matched_component_delta_ns'].values())-89,54)
        self.assertNotEqual(M['rank']([p['busy']['ns']['queue'] for p in rows])+
                            M['rank']([p['busy']['ns']['service'] for p in rows])+3,got['loaded_ns'])

    def test_missing_swapped_and_aliased_clock(self):
        x = history()
        for bad in (x[1:],list(reversed(x)),x[0:99]+[x[1]]):
            with self.assertRaises(ValueError):
                M['clocks'](bad,'submitted')
        for name,val in [('index',True),('index',0),('service',250.0),('queue',-1),('submitted',249)]:
            bad = copy.deepcopy(x)
            row = bad[0]['busy']
            (row if name=='index' else row['ns'])[name] = val
            with self.assertRaises(ValueError):
                M['clocks'](bad,'intended')

    def test_one_ns_bound_and_unfixable_rows(self):
        cap = M['cap_test']
        self.assertEqual(cap([90]*94+[99]*6,[20]*100,100)['tight_cap_ns'],1)
        self.assertEqual(cap([90]*95+[101]*5,[20]*100,100)['tight_cap_ns'],10)
        self.assertEqual(cap([100]*100,[1]*100,100)['tight_cap_ns'],0)
        self.assertTrue(cap([101]*6+[10]*94,[0]*100,100)['impossible_at_zero'])
        self.assertTrue(cap([101]*5+[10]*95,[0]*100,100)['already_inside'])
        for q in ([True]*100,[10]*99,[-1]*100):
            with self.assertRaises(ValueError):
                cap([10]*100,q,100)

    def test_phase_solver_exhaustive(self):
        # All multisets of <=4 closed intervals with endpoints on a 4-point grid.
        grid = [F(i,5) for i in range(1,5)]
        intervals = list(combinations_with_replacement(grid,2))
        for n in range(5):
            for group in combinations_with_replacement(intervals,n):
                for k in range(4):
                    direct = min(sum(not any(a<=v<=b for v in choice) for a,b in group)
                                 for choice in combinations(grid,k))
                    self.assertEqual(M['min_uncovered'](group,k),direct)
        for bad in [[(F(0),F(1,2))],[(F(1,2),F(1))],[(.2,.7)],[(F(3,4),F(1,2))]]:
            with self.assertRaises(ValueError):
                M['min_uncovered'](bad,2)

    def test_earlier_receipt_must_reselect_original_boundary(self):
        observed = M['prompt_boundary'](event(),False,3_000_000)
        ideal = M['prompt_boundary'](event(),True,3_000_000)
        self.assertEqual(observed['wait'],4_000_000)
        self.assertEqual(ideal['wait'],2_600_000)
        self.assertTrue(ideal['earlier'])
        self.assertEqual(observed['window'],(F(3,14),F(2,7)))
        self.assertIsNone(ideal['window'])
        self.assertTrue(M['prompt_boundary'](event(),False,2_800_000)['fixed_miss'])

    def test_stale_poll_or_wrong_clocks(self):
        for path,val in [('time',11_900_000),('layer',True),('rows',2048),('time',13_000_000),
                         ('due_ns',11_000_001),('received_ns',13_000_001)]:
            e = event()
            if path in ('time','layer','rows'):
                e['agent_a']['polls'][0]['at_ns' if path=='time' else path] = val
            else:
                e[path] = val
            with self.assertRaises(ValueError):
                M['prompt_boundary'](e,False,3_000_000)
        with self.assertRaises(ValueError):
            M['prompt_falsifier']([event()]*99,3_000_000)


if __name__=='__main__':
    unittest.main()
