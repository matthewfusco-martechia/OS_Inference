from pathlib import Path
from hashlib import sha256
from struct import unpack_from,pack,unpack
from fractions import Fraction as F
import runpy
import unittest

HERE=Path(__file__).resolve().parent
O=runpy.run_path(str(HERE/'oracle.py'))
def need(ok,why):
    if not ok:
        raise ValueError(why)



def f(x):
    return unpack('<f',pack('<f',x))[0]



def bf(x):
    """Exact nearest-even BF16 for this normal rational witness range."""
    x = F(x)
    if not x: return 0
    if x < 0: return 0x8000 | bf(-x)
    e = x.numerator.bit_length()-x.denominator.bit_length()
    e -= x < F(2)**e
    if not -126 <= e <= 126: raise ValueError('outside fixture')
    return ((126+e)<<7) + round(x * F(2)**(7-e))


def trace(row):
    """Selected-channel log2 recurrence for one actual service threadgroup row."""
    need(type(row) is int and 0<=row<4096,'row')
    second=row>=2048
    s={2048:2,2049:4} if second else {32:2,33:3}
    v={2046:2,2047:0 if second else F(1,4),2048:F(-3,8),2049:4}
    if not second:
        v.update({31:F(1,4),32:F(-3,8)})
    peak=None
    den=num=F(0)
    direct=weight=F(0)
    for base in range(0,(row//64+1)*64,32):
        n=min(32,max(0,row+1-base))
        valid=range(base,base+n)
        top=max([s.get(i,0) for i in valid]+([] if peak is None else [peak]))
        factor=F(0) if peak is None else F(2)**(peak-top)
        den*=factor
        num*=factor
        carry=num
        for i in valid:
            w=F(2)**s.get(i,0)
            weight+=w
            direct+=w*v.get(i,0)
            den+=w/F(2)**top
            num+=w*v.get(i,0)/F(2)**top
        peak=top
        need(num/den==direct/weight,'online reduction')
        yield (base,n,peak,factor,den,carry,num,num/den)


def read(words,index):
    return unpack('<f',pack('<I',unpack_from('<H',words,2*index)[0]<<16))[0]


class Check(unittest.TestCase):
    def test_complete(self):
        y=b''.join(O['reference']())
        x=O['fixture']()
        score=O['score']
        self.assertEqual(score(x,y),dict(credit=False,launch_allowed=False,context_words=41943040,
                         trace_words=2359296,output_sha256=O['GOLD_SHA']))
        self.assertRaises(ValueError,score,x,b'')
        self.assertRaises(ValueError,score,b'',y)

    def test_stimulus_and_direct_sum(self):
        # Read actual Q/K/V bytes and independently accumulate all unnormalized
        # powers and V2. Check every row against exact rational nearest BF16.
        it=O['blocks']()
        for chunk in range(2):
            q,k,v=next(it),next(it),next(it)
            self.assertEqual(len(q),2048*40*128*2)
            self.assertEqual(len(k),len(v))
            self.assertEqual(len(k),(chunk+1)*2048*1024*2)
            q0=[read(q,i) for i in range(128)]
            self.assertEqual([i for i,x in enumerate(q0) if x],[3,4,5])
            self.assertTrue(q==q[:256]*(40*2048))
            total=numer=0
            for r in range((chunk+1)*2048):
                key=k[r*2048:r*2048+256]
                self.assertEqual(k[r*2048:r*2048+2048],key*8)
                dot=sum(q0[j]*read(key,j) for j in (3,4,5))
                z=f(dot*f(f(128**-.5)*f(1.44269504089)))
                self.assertEqual(z,int(z))
                w=1<<int(z)
                total+=w
                numer+=w*int(8*read(v,r*1024+2))
                if r<2048*chunk:continue
                ref=O['context'](r)
                target=bf(F(numer,total*8))
                for h in range(8):
                    self.assertEqual(read(v,r*1024+h*128+66),h)
                    self.assertEqual(unpack_from('<H',ref,h*5*256+4)[0],target)
                    self.assertEqual(read(ref,h*5*128+66),h)
            if chunk:
                self.assertEqual([read(k,2047*1024+i) for i in (64,65,66,67)],
                                 [-3,1.1015625,-.5390625,.0078125])
                self.assertEqual(read(v,2047*1024+2),0)
                self.assertEqual(read(v,2048*1024+2),-.375)

    def test_scalar_witness(self):
        for q in (0,8,31,32,40,63,2047,2048,2056,2079,2080,2111,4095):
            prior=list(trace(q))
            for base,n,top,factor,den,carry,num,ratio in prior[-3:]:
                start=(q//64)*64
                slot=1+(base-start)//32
                raw=O['record'](q//2048,(q%2048)//64,39,q,slot)
                self.assertEqual(unpack_from('<8I',raw),(0x61363257,q//2048,q,39,base,int(slot>0),slot,7))
                values=unpack('<768f',raw)
                self.assertEqual((values[9],values[10],values[13],values[242],values[498]),
                                 (top,factor,den,carry,num))
                self.assertEqual(sum(x!=0 for x in values[80:112]),n)
                self.assertEqual(values[12]+sum(values[80:112]),den)
                if slot==2:
                    self.assertEqual(values[626],f(float(num)*values[14]))
                    self.assertEqual(O['bf'](values[626]),bf(ratio))

    def test_poison(self):
        count=0
        for key,raw in O['records']():
            self.assertEqual(len(raw),3072)
            ch,t,h,q,slot=key
            if (ch,t,slot)==(0,0,0):
                self.assertEqual(raw,b'\xff'*3072)
                continue
            count+=1
            for i,u in enumerate(unpack('<768I',raw)):
                if i>=752 or slot!=2 and (i==14 or i>=624):
                    self.assertEqual(u,0xffffffff)
                elif i>=8:
                    self.assertNotEqual((u>>23)&255,255)
        self.assertEqual(count,2816)

    def test_changed_trace(self):
        r=O['record'](1,0,5,2048,1)
        for i,val in [(0,0),(6,2),(9,0x7f800000),(10,0x3f800000),(13,0x7fc00000),
                      (49,0),(81,0x3f800000),(242,0),(370,0),(498,0),(624,0),(767,0)]:
            b=bytearray(r)
            b[i*4:i*4+4]=pack('<I',val)
            self.assertRaises(ValueError,O['compare'],memoryview(b),r,4,'trace')

    def test_context_tamper(self):
        row=O['context'](32)
        for i,x in [(7,0x8000),(128,0x7f80),(2,0x7fc0),(5119,1)]:
            b=bytearray(row)
            b[2*i:2*i+2]=pack('<H',x)
            self.assertRaises(ValueError,O['compare'],memoryview(b),row,2,'context')


if __name__=='__main__':unittest.main()
