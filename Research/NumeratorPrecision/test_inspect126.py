from pathlib import Path
from fractions import Fraction as F
from struct import pack
from unittest.mock import patch
import runpy,unittest
here=Path(__file__).resolve().parent
x=runpy.run_path(str(here/'inspect126.py'))
rn,read,half,setup,predict,row=(x[k] for k in ('rn','read','half','setup','predict','row'))
def sample():
    h=5
    s=[0]*768
    s[:8]=[0x61363257,0,1,h,0,1,1,h//5]
    s[80:82]=[rn(1),rn(F(4123,8192))]
    _,s[13],rcp=setup(s[80:82])
    t=s.copy()
    t[4]=32
    t[6]=2
    t[10]=rn(1)
    t[14]=rcp
    t[80:82]=[0,0]
    v0=[0]*128
    v1=v0.copy()
    out=v0.copy()
    i=127
    v0[i]=0xbf00
    v1[i]=0x3f80
    out[i]=0x3aff
    for y in (s,t):y[368+i]=y[496+i]=rn(F(24,8192))
    t[624+i]=rn(read(t[496+i])*read(rcp))
    return h,s,t,v0,v1,out
class Test(unittest.TestCase):
    def test_exact_and_125(self):
        h,s,t,a,b,c=sample()
        z=row(h,s,t,a,b,c,[0]*128)
        self.assertEqual(z['first']['words'],dict(full=0x3b10,rtz=0x3aff,half=0x3b15))
        self.assertEqual(z['first']['channel'],127)
        self.assertEqual(z['stock_differences'],dict.fromkeys(x['MODES'],1))
        peer=runpy.run_path(str(here/'observer.py'))['two']
        stim=bytes(256)+pack('<128H',*a)+bytes(1792)+pack('<128H',*b)
        with patch.dict(peer.__globals__,Q=0,KV=0):
            y=peer(h,s,t,stim)
        self.assertTrue(x['cross'](z,y))
        y['k16']['count']+=1
        self.assertFalse(x['cross'](z,y))
    def test_negative(self):
        w,_,r=setup([rn(1),rn(F(4123,8192))])
        self.assertEqual({k:v[1] for k,v in predict(w,(0x3f00,0xbf80),r).items()},
                         dict(full=0xbb10,rtz=0xbaff,half=0xbb15))
        self.assertEqual(predict(w,(0x8000,0x8000),r)['full'][1],0)
        self.assertEqual(predict(w,(0,0x8001),r)['full'][1],0x8000)
    def test_ambiguity(self):
        h,s,t,a,b,c=sample()
        z=row(h,s,t,[0]*128,[0]*128,c)
        self.assertIsNone(z['first'])
        self.assertTrue(all(v==1 for v in z['differences'].values()))
        z=row(h,s,t,a,b,c)
        self.assertEqual(z['triple'],1)
    def test_half(self):
        self.assertEqual(half(F(1,2**25)),0)
        self.assertEqual(half(F(3,2**25)),F(1,2**23))
        self.assertEqual(half(F(2049,4096)),F(1,2))
        self.assertEqual(half(F(2051,4096)),F(513,1024))
        self.assertEqual(rn(F(257,256),7),0x3f80)
        self.assertEqual(rn(F(259,256),7),0x3f82)
        w,_,_=setup([rn(1),rn(F(1,2**32))])
        self.assertEqual(w['half'][1],0)
        self.assertEqual(w['rtz'][1],F(1,2**32))
    def test_refusal(self):
        for pos in (2,6,80,82):
            h,s,t,a,b,c=sample()
            s[pos]^=1
            with self.assertRaises(ValueError):row(h,s,t,a,b,c)
        for pos in (0x7f80,0xffc1):
            h,s,t,a,b,c=sample()
            b[-1]=pos
            with self.assertRaises(ValueError):row(h,s,t,a,b,c)
        with self.assertRaises(ValueError):x['inspect'](b'',b'',review125={})
if __name__=='__main__':unittest.main()
