import runpy,sys,unittest
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import independent as s

class Test(unittest.TestCase):
    def test_abi(self):
        original=HERE
        public=HERE.parent
        host=s.reconstruct_host(*[f.read_bytes() for f in [
           public/'RelayRoles/roles.mm',public/'RelayRoles/fixture.hpp',
           public/'ReferenceControl/host.mm.in',original/'observer.mm.in']])
        source=original/'attention40.py'
        self.assertEqual(s.sha(source.read_bytes()),'bf992b3d10e8339e2fac076700c67f5b7a13d0f2a75d6255e5af1119dcda815e')
        h,m=runpy.run_path(str(source))['compose']()
        self.assertEqual(host,h)
        src,msl=runpy.run_path(str(source))['material']()
        self.assertEqual(s.sha(src),'f0f75db26212d9566b5fb76a4e733b38a0a054f6c4700445f19b28d09cdd9712')
        self.assertEqual(msl,m)
        self.assertEqual(s.inspect(h,m)['guarded_bytes'],2001920)
        seq=['fgetc(stdin)==EOF',"barrier(fd,'R','G')",'MTLCreateSystemDefaultDevice()',
             'verify(true);','dispatch(queue,pipe','verify(false);','fflush(stdout)',"barrier(fd,'D','E')",'verify(false);']
        i=0
        for token in seq:i=host.index(token.encode(),i)+len(token)
        with self.assertRaises(ValueError): s.inspect(h,m+b'\n')

    def test_ownership(self):
        self.assertEqual(s.ownership(),dict(fp_writes=131072,bf_writes=32768,poison=294912))
        self.assertEqual(len(s.stimulus()),819200)
        self.assertEqual(s.require_exact(s.expected())['sha256'],s.EXPECTED)

    def test_narrowing(self):
        for bits,pv,bf in [(8,63934,12209),(11,63384,2993)]:
            raw=s.expected(bits)
            r=s.score(raw,diagnose=True)
            self.assertEqual(r['counts'],dict(qk=0,pv=pv,bf16=bf,poison=0))
            self.assertEqual(sum(r['distance_to_narrowed_P'][str(bits)].values()),0)
            self.assertEqual(r['first']['pv']['row'],2)
            with self.assertRaises(ValueError): s.require_exact(raw)

    def test_tamper(self):
        gold=s.expected()
        for b in (bytearray(gold),gold[1:],gold+b'\0'):
            with self.assertRaises(ValueError): s.score(b)
        b=bytearray(gold)
        for pos in (65535,524287,524288+256,len(b)-1): b[pos]^=128
        report=s.score(bytes(b))
        self.assertEqual(report['counts'],dict(qk=1,pv=1,bf16=1,poison=1))
        self.assertEqual(report['first']['pv']['head'],39)
        self.assertEqual(report['first']['bf16']['column'],127)

if __name__=='__main__':unittest.main()
