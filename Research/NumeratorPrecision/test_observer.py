from pathlib import Path
import runpy,struct,unittest
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here/'observer.py'))
oracle=runpy.run_path(str(here.parent/'CausalPV/oracle.py'))
pack=struct.pack
def patch(b,i,n):
    return b[:4*i]+pack('<I',n)+b[4*i+4:]
class Tests(unittest.TestCase):
    def test_all(self):
        previous=None
        count=0
        for key,(old,b) in zip(a['positions'](),oracle['records'](),strict=True):
            c,t,h,r,s=old
            self.assertEqual(key[:4],(c,r,h,s))
            ctx=struct.unpack_from('<128H',oracle['context'](r),256*h) if s==2 else None
            previous=a['record'](b,key,previous if s else None,ctx)
            if previous:count+=1
        self.assertEqual(count,2816)
    def test_mutations(self):
        get=lambda slot:oracle['record'](0,0,0,1,slot)
        def read(slot,b,prev=None,ctx=None):
            return a['record'](b,(0,1,0,slot,(slot-1)*32),prev,ctx)
        prev=read(1,get(1))
        ctx=struct.unpack_from('<128H',oracle['context'](1))
        for s,fields in [(0,[0,767]),(1,[1,8,14,15,48,51,82,624,767]),(2,[8,11,14,80,112,240,368,496,624,752])]:
            for i in fields:
                with self.subTest(s=s,i=i):
                    b=get(s)
                    n=struct.unpack_from('<I',b,4*i)[0]
                    with self.assertRaises(ValueError):read(s,patch(b,i,n^1),prev,ctx)
        with self.assertRaises(ValueError):read(2,get(2),prev,[1]*128)
    def test_discriminator(self):
        # Translate the two-key diagnostic into the same V offsets on a tiny buffer.
        g=a['two'].__globals__
        from unittest.mock import patch
        bits=a['bits']
        with patch.dict(g,Q=0,KV=0):
            v=pack('<128H',*([0xbf00]*128))+bytes(7*256)+pack('<128H',*([0x3f80]*128))
            x=4123/8192
            p=[0]*768
            p[80:82]=[bits(1),bits(x)]
            p[13]=bits(1+x)
            p[14]=bits(1/(1+x))
            p[368:624]=[bits(4120/8192-.5)]*256
            p[624:752]=[0x3aff0000]*128
            z=a['two'](0,p,p,v)
            self.assertEqual(z['k16']['count'],0)
            self.assertEqual(z['rtz_bf16']['count'],0)
            self.assertEqual(z['full_bf16']['count'],128)
            p[496+127]^=1
            self.assertEqual(a['two'](0,p,p,v)['k32']['first'],127)
    def test_observe(self):
        from unittest.mock import patch
        sha=a['sha']
        args=dict(input_sha=sha(b'i'),stock_ctx_sha=(sha(b'ab'),sha(b'cd')),strict_ctx_sha=(sha(b'ax'),sha(b'cx')))
        with patch.dict(a['observe'].__globals__,OUTPUT=8,INPUT=1,Q=2,trace=lambda *x:{}):
            z=a['observe'](b'abcdabcd',b'i',strict=(b'ax',b'cx'),**args)
            self.assertFalse(z['stock'][0]['localized'])
            self.assertEqual(z['strict'][1]['first']['byte'],1)
            self.assertFalse(z['acceptance'])
            with self.assertRaises(ValueError):a['observe'](b'abcdabcd',b'i',strict=(b'ax',b'zz'),**args)
            with self.assertRaises(ValueError):a['observe'](b'abcdabcX',b'i',**args)
            with self.assertRaises(ValueError):a['observe'](b'abcdabcd',b'X',**args)
    def test_coords(self):
        x=bytes(65538)
        self.assertEqual(a['first'](1,x,x[:-1]+b'x'),dict(chunk=1,row=2054,head=16,channel=0,byte=65537))
        with self.assertRaises(ValueError):a['observe'](b'',b'',input_sha='',stock_ctx_sha=(),strict_ctx_sha=())
if __name__=='__main__':unittest.main()
