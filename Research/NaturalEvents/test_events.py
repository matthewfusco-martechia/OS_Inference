"""Data-free replay. The primary scorer remains responsible for answers and memory estimates."""

import json
import runpy
import unittest
from pathlib import Path

here = Path(__file__).resolve().parent
s = runpy.run_path(str(here / 'check.py'))
check, sha = s['check'], s['sha']


def encode(rows):
    return b''.join((json.dumps(r)+'\n').encode() for r in rows)


def admit(load,before,after,save):
    save(dict(cpu=load['cpu_idle_pct'],gpu=load['gpu_busy_pct'],before=before,after=after,causes=[]))


class Cases(unittest.TestCase):

    def setUp(self):
        self.data=b'{}\n'
        self.t=sha(b'terminal')
        counts=[2,7]
        before=dict(cpu_idle_pct=[65,70],gpu_busy_pct=15)
        self.trace=dict(before=before,samples=[dict(ns=i*10**9,bytes=100) for i in (1,2)])
        chk=dict(initial=counts,observed=counts)
        rows=[chk]
        for i in range(4):
            admit(before,counts,counts,rows.append)
            rows.append(chk)
        self.raw=encode(rows)
        z=dict(charge=70,free=32)
        m=dict(phase='before_registration_or_launch',gpu_busy_pct=[15]*4,elapsed_ns=8*10**9,
               samples_ns=[2*10**9*i for i in (1,2,3,4)],swaps_unchanged=True,attempt_started=False)
        self.w=dict(start=1,end=9000000000,load='load-02-2.ndjson',load_sha=sha(self.raw),
                    window=m,before=z,after=z,swaps=counts)
        power=[dict(swaps=counts),dict(supply=70)]
        self.log=[dict(swaps=counts),dict(control52=self.w),*power,dict(load=before),*power]
        admit(before,counts,counts,self.log.append)
        self.log.extend([dict(reserve=44),*power])
        for i in (1,2):self.log.extend([*power,dict(footprint=dict(seconds=i,n=100))])
        self.log.extend([dict(point='direct_exit',exit=0,primary=None),
            dict(raw_sha256=sha(self.data),raw_bytes=3,terminated=True),
            dict(point='before_group_check',exit=0,primary=None),dict(exit=0,reaped=True),
            *power,dict(stdout=sha(self.data)),*power,dict(reserve=44),dict(terminal=self.t)])

    def new(self):
        return check(self.log,self.trace,self.data,self.t,load_bytes=self.raw,control_key='control52')

    def difference(self):
        self.assertRaises(ValueError,self.new)

    def test_success(self):
        self.assertTrue(self.new()['checked'])
        self.log[17:17]=self.log[2:4]
        self.assertFalse(self.new()['launch_allowed'])

    def test_missing_window(self):
        del self.log[1]
        self.difference()

    def test_reordered_reap(self):
        self.log[17],self.log[20]=self.log[20],self.log[17]
        self.difference()

    def test_exit(self):
        self.log[17]['exit']=1
        self.difference()

    def test_capture(self):
        self.log[18]['raw_sha256']=sha(b'other')
        self.difference()

    def test_load_digest(self):
        self.raw+=b' '
        self.difference()

    def test_clock(self):
        self.w['window']['samples_ns'][2]+=1000000000
        self.difference()

    def test_resealed(self):
        for k,value in [('cpu',[65,64]),('gpu',16),('after',[3,7]),('after',[2,8])]:
            rows=[json.loads(line) for line in self.raw.splitlines()]
            rows[3][k]=value
            self.raw=encode(rows)
            self.w['load_sha']=sha(self.raw)
            self.difference()
            self.setUp()

    def test_alias(self):
        self.log[1]=dict(control09=self.w)
        self.difference()

    def test_extra(self):
        self.log.insert(-1,dict(point='drained',exit=0,primary=None))
        self.difference()

    def test_unexpected_fields(self):
        self.w['rejected']=True
        self.difference()

    def test_wall_interval(self):
        self.w['end']=7_999_999_999
        self.difference()

    def test_delayed_first_sample(self):
        self.log[13]['footprint']['seconds']=1.6
        self.trace['samples'][0]['ns']=1_600_000_000
        self.difference()

    def test_repeated_sample(self):
        self.log[16]['footprint']['seconds']=1
        self.trace['samples'][1]['ns']=1_000_000_000
        self.difference()

    def test_permit_is_never_granted(self):
        self.assertEqual(self.new(),dict(checked=True,launch_allowed=False,credit=False))

    def test_previous_schema_explicit(self):
        self.log[1]=dict(control09=self.w)
        review=check(self.log,self.trace,self.data,self.t,load_bytes=self.raw,control_key="control09")
        self.assertFalse(review['credit'])

    def test_wrong_terminal(self):
        self.t=sha(b"another action")
        self.difference()

    def test_ambiguous_terminal(self):
        self.t=self.log[-1]['terminal']=True
        self.difference()

    def test_missing_or_extra_event_every_position(self):
        original = self.log
        for i in range(len(original)):
            with self.subTest(position=i):
                self.log = original[:i] + original[i+1:]
                self.difference()
                self.log = original[:i] + [original[i]] + original[i:]
                self.difference()

    def test_invalid_exit_types(self):
        for i in (17, 19, 20):
            self.log[i]['exit'] = False
            self.difference()
            self.log[i]['exit'] = 0

    def test_missing_sensor(self):
        self.log[7].pop('gpu')
        self.difference()

    def test_window_raw_alias(self):
        self.raw = self.raw.replace(b'"gpu": 15', b'"gpu": 99, "gpu": 15', 1)
        self.w['load_sha'] = sha(self.raw)
        self.difference()

    def test_contaminated_load(self):
        self.log[7]['causes'].append("busy")
        self.difference()

    def test_final_guard(self):
        self.log.insert(17, dict(swaps=[2, 7]))
        self.log.insert(18, dict(supply=31))
        self.difference()

    def test_separate_load_required(self):
        self.w['load'] = 'load-02-9000000001.ndjson'
        self.difference()


if __name__ == '__main__':
    unittest.main()
