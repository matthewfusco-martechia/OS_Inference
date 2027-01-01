from copy import deepcopy
import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
checks = runpy.run_path(str(HERE / 'audit.py'))
audit, classify = checks['audit'],checks['classify']


class Test(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((HERE / 'observed.json').read_bytes())
        self.rows = self.data['attempts']
        self.clean = dict(self.rows[1],attempt=1000,bounded_reads=True,swap_delta=[0,0],
                          supervisor=0,wrapper=0,final_guard='verified',decision='control_only')

    def test_history(self):
        result = audit(self.data)
        self.assertFalse(result['qualified_for_release'])
        self.assertEqual(result['comparable_requests'],0)
        self.assertEqual(result['decisions'][:2], ['hold_eof','hold_paging'])

    def test_unsupported(self):
        for label in self.data['claims']:
            copy = deepcopy(self.data)
            copy['claims'][label] = True
            self.assertRaises(ValueError,audit,copy)

    def test_order(self):
        for rows in (self.rows[1:], self.rows[:2], self.rows[::-1], self.rows+[self.rows[-1]]):
            self.assertRaises(ValueError,audit,dict(self.data,attempts=rows))

    def test_schema(self):
        for k,val in [('revision',True),('layers',2.0),('chunks',[2048,2048.0]),
                      ('schedule',[False,2,1,3]),('device','another Mac')]:
            self.assertRaises(ValueError,audit,dict(self.data,**{k:val}))

    def test_final(self):
        for v in (dict(attempt=118),dict(bounded_reads=False),dict(reviewed=True),
                  dict(decision='pass'),dict(sample_high_bytes=0)):
            data = deepcopy(self.data)
            data['attempts'][-1].update(v)
            self.assertRaises(ValueError,audit,data)

    def test_relabel(self):
        for r in self.rows[:2]:
            r['decision'] = 'control_only'
            self.assertRaises(ValueError,audit,self.data)
            r['decision'] = classify(r)

    def test_success_limit(self):
        self.assertEqual(classify(self.clean),'control_only')
        for key in self.clean:
            self.assertRaises(ValueError,classify,{k:v for k,v in self.clean.items() if k!=key})

    def test_clock(self):
        for name,val in [('eof_ns',None),('reap_ns',10**9+1),('exit_ns',1),
                         ('reap_ns',self.clean['exit_ns']),('eof_ns',True),('exit_ns',-1)]:
            self.assertRaises(ValueError,classify,dict(self.clean,**{name:val}))

    def test_failures(self):
        for name,val in [('child',False),('wrapper',1),('supervisor',1),('reap',1),('reviewer',True),
                         ('swap_delta',[0,1]),('swap_delta',[1,0]),('power','battery'),('containment',1),
                         ('sample_high_bytes',12<<30),('sample_count',1),('bytes_written',261101055),
                         ('gpu',[16,0,0,0]),('cpu',[[64,100]]*4),('final_guard','unknown')]:
            self.assertRaises(ValueError,classify,dict(self.clean,**{name:val}))

    def test_holds(self):
        self.assertRaises(ValueError,classify,dict(self.rows[0],eof_ns=13))
        self.assertRaises(ValueError,classify,dict(self.rows[0],supervisor=0,wrapper=0))
        self.assertRaises(ValueError,classify,dict(self.rows[1],swap_delta=[0,0]))
        self.assertRaises(ValueError,classify,dict(self.rows[1],supervisor=0,wrapper=0))
