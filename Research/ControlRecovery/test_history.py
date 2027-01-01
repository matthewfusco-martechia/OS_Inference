"""Synthetic receipt histories. No owner installation or device access."""
from hashlib import sha256
from pathlib import Path
import json
import runpy
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import history as c
import owner


def h(s):
    return sha256(s.encode('utf8')).hexdigest()


def seal(record):
    raw=c._canonical(record)
    return sha256(raw).hexdigest(),raw


def stage(g,slot):
    attempts=[h("attempt"+str(i)) for i in range(4)]
    fixed={k:v for k,v in g.items() if k not in ("attempt","slot","prior","enrollment")}
    enrollment=seal(dict(version=1,common=fixed,attempts=attempts,modes=list(c.MODES)))
    records=[]
    for i in range(slot):
        records.append(seal(dict(version=1,enrollment=enrollment[0],attempt=attempts[i],slot=i,
            prior=[p for p,_ in records],donor=h("donor"),startNS=100*i+1,reapNS=100*i+99,
            **c._cost(i),observer=h("o"+str(i)),terminal=h("t"+str(i)),review=h("r"+str(i)),
            workerExit=0,supervisorExit=0,verifierExit=0,reaped=True,contained=True,accepted=True,
            guards=True,isolated=True,exact=True,memoryVerified=True,retired=True)))
    g.update(enrollment=enrollment[0],attempt=attempts[slot],slot=slot,prior=[p for p,_ in records])
    return slot,enrollment,tuple(records)



class Control(unittest.TestCase):
    def test_summary(self):
        record=json.loads(c.read(HERE/'observed.json',c.SUMMARY))
        decision=c.verify(record)
        self.assertFalse(decision['timing'] or decision['launch'] or decision['authorized'])
        self.assertEqual(decision['control']['predictions'],28)
        self.assertEqual(decision['control']['active_rows'],8219)
        record['historical']['reused']=6144
        with self.assertRaises(ValueError):c.verify(record)

    def test_projection(self):
        for i in range(4):
            g, _=owner.example()
            inputs=stage(g,i)
            outcome=c.check_history(g,*inputs)
            self.assertFalse(outcome['authorized'] or outcome['launch'])
            active=outcome['cost']
            self.assertEqual(active['processed'],[8192,2048,2048,8192][i])
            self.assertEqual(active['reserved'],[802160640,519045120,519045120,802160640][i])
            self.assertEqual(active['selected'],[0,283115520,283115520,0][i])

    def test_slot_and_order(self):
        g,_=owner.example()
        slot,plan,chain=stage(g,3)
        for args in [(0,plan,chain),(False,plan,()),(slot,plan,chain[:-1]),(slot,plan,chain[::-1])]:
            with self.assertRaises(ValueError):c.check_history(g,*args)
        for key in ('checkpoint','tokenizer','binary','attempt','scope','enrollment'):
            with self.assertRaises(ValueError):c.check_history(dict(g,**{key:h('wrong')}),slot,plan,chain)

    def test_receipt_consistency(self):
        g,_=owner.example()
        slot,plan,chain=stage(g,3)
        old=json.loads(chain[-1][1])
        for key,change in (('isolation',False),('startNS',1),('reapNS',100),
                           ('slot',1),('previous',[]),('donor',h("other")),
                           ('reserved',495),('reused',0),('processed',8192),
                           ('prior',[]),('workerExit',1),('supervisorExit',75),
                           ('verifierExit',False),('exact',False),('isolated',False),
                           ('observer',json.loads(chain[0][1])['observer']),
                           ('memoryVerified',False),('accepted',False),('reaped',False),
                           ('retired',False),('guards',False),('contained',False)):
            data=seal(dict(old,**{key:change}))
            changed=chain[:-1]+(data,)
            claimant=dict(g,prior=[p for p,_ in changed])
            with self.subTest(key=key),self.assertRaises(ValueError):
                c.check_history(claimant,slot,plan,changed)

    def test_full_receipts(self):
        g,_=owner.example()
        slot,plan,chain=stage(g,1)
        sig,data=chain[0]
        for fake in ((sig,b''),(sig,data+b' '),(h("other"),data)):
            with self.assertRaises(ValueError):c.check_history(g,slot,plan,(fake,))

    def test_inputs(self):
        claim,source=owner.example()
        rules=owner.A
        self.assertFalse(rules['compare_projection'](claim,source)['ready'])
        for key,value in [('project','foreign'),('controlNumber',5),('controlForced',True),
                          ('controlExact',False),('controlReused',1),('epoch',True),
                          ('binding',h('other')),('controlPrompt',h('other'))]:
            with self.assertRaises(ValueError):rules['compare_projection'](claim,dict(source,**{key:value}))


if __name__ == '__main__':
    unittest.main()
