"""No process launch, output file, model or device. Fake clocks are not evidence."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import runpy
import unittest


def code(name):
    return SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().with_name(name+'.py'))))


e=code('envelope')
s=code('stage')
a=code('audit')
MS=e.MS
SHARDS=(3<<30,5<<30)


def fake(arm,deadline):
    # Isolated clock algebra only. No private tokens from an actual record.
    busy=bool(deadline)
    intent=(28+deadline)*MS
    begin=intent+12*MS
    first=begin+232*MS
    second=first+(112 if deadline==e.LATE and arm=='trace' else 32)*MS
    callbacks=[first]+[second+30*i*MS for i in range(6)]
    isrequest=int(arm=='request')
    words=[1+isrequest,*SHARDS,21*MS,isrequest*2,isrequest*sum(SHARDS),22*MS,
           first+12_000,first+300_000,first+500_000,first+570_000,
           first+800_000,first+880_000,first+900_000,second-2000,
           45000,30*MS,callbacks[-1]+33*MS,callbacks[-1]+34*MS,1,7,6,isrequest,isrequest]
    receipt=dict(zip(e.NAMES,words,strict=True))
    c=dict(status='served',active_tokens=166,allocated_bytes=23592960,reused=0,
           admission=dict(required=1557135360 if busy else 23592960,limit=2560<<20,reserve=117964800,accepted=1),
           ids=[15]*6+[151645],visible_ns=first+10000,begin_ns=begin,first_callback_ns=first,
           callback_times_ns=callbacks,gate_ns=callbacks[-1]+35*MS,
           return_ns=callbacks[-1]+36*MS,weight_window=receipt)
    return dict(n=32704,value=deadline,owner_denied=True,mode='deadline' if busy else 'alone',
           route='agent_a' if busy else 'alone',disposition='served' if busy else 'direct',
           clock_ns=20*MS,opened_ns=28*MS if busy else None,due_ns=intent if busy else None,
           submit_ns=intent+MS,received_ns=intent+MS+1000,end_ns=c['return_ns']+10*MS,chat=c)


def control(arm,deadline):
    _,data=e.strip(fake(arm,deadline),arm,deadline,SHARDS,MS)
    return dict(data,missed=0,swaps=0,elapsed=data['service']+4_000*MS,
                within_and_between_stable=True,consumption_observed=True,
                footprint=3<<30,rss=2<<30,mlx=9<<30,sampled=11<<30,
                agent_a=data['service']+MS,agent_b=data['service']+2*MS,
                agents_last=data['service'],replayed=True,exact_reference=True,
                control_grades=[False,True,True] if deadline else [True],
                interrupted=bool(deadline))


class Test(unittest.TestCase):
    def test_published(self):
        report=a.audit()
        self.assertFalse(report['qualified'] or report['dispatch'])
        prompt,decode=report['prompt'],report['generation']
        self.assertEqual([t['progress']['incorrect'] for t in (prompt,decode)],[100,100])
        self.assertEqual([t['callback_intervals']['loaded']['gap']['over_80ms'] for t in (prompt,decode)],[41,0])
        self.assertEqual(decode['callback_intervals']['idle']['gap']['over_80ms'],1)
        self.assertEqual(prompt['clocks']['intended']['stop']['loaded']['p95_ns'],560273917)
        self.assertEqual(prompt['clocks']['submitted']['visible']['loaded']['over'],55)
        self.assertEqual([q['over'] for q in prompt['clocks']['intended']['sensitivity_no_credit'].values()],[42,31,3])
        self.assertEqual(decode['clocks']['submitted']['stop']['loaded']['p95_ns'],470754042)
        self.assertEqual(report['earlier8']['age_bins']['fine']['at_least_1200']['over_80ms'],3)
        self.assertIsNone(report['earlier8']['p95'])
        self.assertFalse(report['earlier8']['advance'])

    def test_nearest_rank_and_no_wrong_clock(self):
        self.assertEqual(a.rank([10]*95+[100]*5),10)
        self.assertEqual(a.rank([10]*94+[100]*6),100)
        for xs in ([1]*99,[1]*101,[1]*99+[True],[1]*99+[-1]):
            with self.assertRaises(ValueError):
                a.rank(xs)
        with self.assertRaises(ValueError):
            a.compare([], 'visible')

    def test_source(self):
        base=s.original()
        patched=s.render(base)
        mm=patched[s.METAL].decode()
        self.assertEqual(mm.count('[cb commit]'),1)
        self.assertEqual(mm.count('[set requestResidency]'),1)
        self.assertEqual(mm.count('[set endResidency]'),1)
        self.assertIn('for (Buffer file : files) [set addAllocation:file]',mm)
        self.assertNotIn('addAllocation:cache',mm)
        self.assertLess(mm.index('window.waiting(step)'),mm.index('[cb waitUntilCompleted]'))
        self.assertLess(mm.index('cache.clear();'),mm.index('window.finished(failure.empty())'))
        self.assertIn('if (!valid) { fail(); return; }',mm)
        self.assertIn('~WeightWindow() { drop(); }',mm)
        self.assertIn('defer { if !closed',patched[s.TRIAL].decode())
        self.assertIn('liveInbox === inbox',patched[s.READER].decode())
        self.assertEqual(patched[s.ENGINE].split(b'static bool generate(')[1],
                         base[s.ENGINE].split(b'static bool generate(')[1])
        for key in s.PINS:
            with self.assertRaises(ValueError):
                s.render({**base,key:base[key]+b' '})

    def test_receipt(self):
        for arm,delay in e.schedule():
            evt=fake(arm,delay)
            copy=deepcopy(evt)
            clean,info=e.strip(evt,arm,delay,SHARDS,MS)
            self.assertEqual(copy,evt)
            self.assertNotIn('weight_window',clean['chat'])
            self.assertEqual(sum(info['parts'].values()),info['gap'])
            self.assertEqual(info['stop'],info['stop_submitted']+(MS if delay else 0))

    def test_unsafe_or_failed_attempt(self):
        for name,bad in [('schema',0),('requests',0),('ends',2),('action',1),
             ('shard1',0),('allocations',3),('allocated_size',0),('ready0_ns',MS),
             ('gpu_duration',0),('kernel_duration',999*MS),('wait0_ns',-1),
             ('waited',7),('submitted',6),('begin_ns',True),('drop_ns',1),('extra',1)]:
            evt=fake('request',1240)
            evt['chat']['weight_window'][name]=bad
            with self.subTest(name=name),self.assertRaises(ValueError):
                e.strip(evt,'request',1240,SHARDS,MS)
        for where,key,value in [('chat','status','cancelled'),('chat','active_tokens',167),
              ('chat','reused',1),('chat','visible_ns',0),('event','disposition','deferred'),
              ('event','owner_denied',False),('event','route','agent_b'),('event','opened_ns',99*MS)]:
            evt=fake('trace',638)
            (evt if where=='event' else evt['chat'])[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                e.strip(evt,'trace',638,SHARDS,MS)

    def test_diagnostic_falsifiers(self):
        controls=[control('trace',d) for d in (638,1240,1240,638)]
        self.assertEqual(e.discriminate(controls)['authorized'],False)
        self.assertTrue(e.discriminate(controls)['observable'])
        for mode in ('gpu','bind','small','stale','wrong_order'):
            x=deepcopy(controls)
            if mode=='gpu':
                x[1]['first_gpu']+=55*MS
            elif mode=='bind':
                x[1]['parts']['wait']-=75*MS
                x[1]['parts']['wrap']+=75*MS
            elif mode=='small':
                x[1]['gap']-=60*MS
                x[1]['parts']['wait']-=60*MS
            elif mode=='stale':
                x[2]['age']=1100*MS
            else:
                with self.assertRaises(ValueError):
                    e.discriminate(x[:3])
                continue
            self.assertFalse(e.discriminate(x)['observable'])

    def test_rejection_and_setup_displacement(self):
        rows=[control(*cmd) for cmd in e.schedule()]
        result=e.evaluate(rows)
        self.assertTrue(result['diagnostic_only'])
        self.assertFalse(result['authorized'])
        self.assertIsNone(result['p95'])
        self.assertEqual(result['wrong_a'],8)
        for name in ('rss','sampled','footprint','mlx','agent_a','agent_b','elapsed','agents_last',
                    'scheduled','stop','returned_submitted','service','gap','setup'):
            change=deepcopy(rows)
            change[5][name]+=1 if name in ('sampled','footprint','rss','mlx') else 350*MS
            with self.subTest(name=name):
                self.assertTrue(e.evaluate(change)['holds'])
        for name,bad in [('swaps',1),('missed',1),('replayed',False),('sampled',12<<30),
                         ('within_and_between_stable',False),('consumption_observed',False),
                         ('control_grades',[True]*3),('interrupted',False),('exact_reference',False)]:
            change=deepcopy(rows)
            change[5][name]=bad
            with self.subTest(name=name),self.assertRaises(ValueError):
                e.evaluate(change)
        with self.assertRaises(ValueError):
            e.evaluate(rows[1:])


if __name__=='__main__':
    unittest.main()
