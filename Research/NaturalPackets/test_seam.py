import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/'seam.py'))
enc, sha, packet = S['encode'], S['sha'], S['packet']
src = HERE.parent/'NaturalLifetime/tail.py'
if sha(src.read_bytes()) != 'b9abd2b0c72140496e1d3a917b16c391b8e5f5e9c686795ce3bd45b65ca4b689':
    raise ValueError('fixture drift')
T = runpy.run_path(str(src))


def fixture(extra=False):
    d,loads = T['fixture'](1)
    _,marker,r,log,stdout = d['packets'][0]
    action='natural-00'
    prev=sha(b'outer of synthetic natural build')
    receipt=enc(dict(attempt=json.loads(marker),trace=json.loads(r)['trace'],result={'synthetic':True}))
    terminal=sha(receipt)
    rows=[json.loads(x) for x in log.splitlines()]
    rows[-1]=dict(terminal=terminal)
    if extra:
        rows[17:17]=rows[2:4]
    log=b''.join(map(enc,rows))
    supervisor=b'synthetic diagnostics\naccuracy99 '+terminal.encode()+b'\n'
    outer=enc(dict(action=action,file=action+'.supervisor-101',observations=action+'.log',
                   previous=prev,exit=0,stdout=sha(supervisor),log=sha(log),terminal=terminal))
    return d,dict(position=0,request='101',previous=prev,claimed=enc(dict(action=action,previous=prev)),
                  expected_marker=marker,terminal=terminal,outer_pin=sha(outer),supervisor=supervisor,
                  notice=b'accuracy99',load_bytes=loads[0],outer=outer,marker=marker,
                  receipt=receipt,log=log,stdout=stdout)


class Tests(unittest.TestCase):
    def setUp(self):
        self.d,self.a=fixture()

    def replace_outer(self,**changes):
        self.a['outer']=enc(dict(json.loads(self.a['outer']),**changes))
        self.a['outer_pin']=sha(self.a['outer'])

    def test_both_to_receiver(self):
        for extra in (False,True):
            d,a=fixture(extra)
            p=packet(**a)
            self.assertTrue(all(x is a[k] for x,k in zip(p,('outer','marker','receipt','log','stdout'))))
            self.assertNotEqual(a['terminal'],a['outer_pin'])
            self.assertEqual(len(a['log'].splitlines()),30 if extra else 28)
            d['packets'][0]=p
            # Synthetic receiver fixture only. Preserve the original precommit, frame and witness.
            files=d['files']
            link=json.loads(files['00.delivery'])
            link.update(outer=sha(p[0]),receipt=sha(p[2]),telemetry=sha(p[3]))
            files['00.delivery']=enc(link)
            d['receiver_tail']=sha(files['00.delivery'])
            self.assertEqual(len(T['C']['history'](d,T['L']['BUILD'],T['L']['ORIGIN'])),2)
            with self.assertRaises(KeyError):
                T['replay'](d,(a['load_bytes'],))

    def test_placeholder(self):
        self.a['terminal']=self.a['outer_pin']
        self.assertRaisesRegex(ValueError,'primary identity',packet,**self.a)

    def test_supervisor_swap(self):
        self.replace_outer(stdout=sha(self.a['stdout']))
        self.assertRaisesRegex(ValueError,'outer',packet,**self.a)

    def test_changed_native(self):
        self.a['stdout']+=b' '
        self.assertRaisesRegex(ValueError,'custody bytes',packet,**self.a)

    def test_unclaimed(self):
        self.replace_outer(observations='natural-00.refused-101')
        self.assertRaisesRegex(ValueError,'outer',packet,**self.a)

    def test_crossed_request(self):
        self.a['request']='102'
        self.assertRaisesRegex(ValueError,'outer',packet,**self.a)

    def test_crossed_marker(self):
        self.a['expected_marker']+=b' '
        self.assertRaisesRegex(ValueError,'primary identity',packet,**self.a)

    def test_repeated_notice(self):
        self.a['supervisor']*=2
        self.replace_outer(stdout=sha(self.a['supervisor']))
        self.assertRaisesRegex(ValueError,'supervisor terminal',packet,**self.a)

    def test_failed_exit(self):
        self.replace_outer(exit=False)
        self.assertRaisesRegex(ValueError,'outer',packet,**self.a)

    def test_bad_direct_exit_resealed(self):
        rows=list(map(json.loads,self.a['log'].splitlines()))
        rows[17]['exit']=1
        self.a['log']=b''.join(map(enc,rows))
        self.replace_outer(log=sha(self.a['log']))
        self.assertRaisesRegex(ValueError,'direct exit',packet,**self.a)

    def test_load(self):
        self.a['load_bytes']+=b' '
        self.assertRaisesRegex(ValueError,'window digest',packet,**self.a)


if __name__=='__main__':
    unittest.main()
