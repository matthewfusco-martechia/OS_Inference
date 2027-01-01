from pathlib import Path
import runpy,unittest
from fractions import Fraction as F
from struct import unpack_from
HERE=Path(__file__).resolve().parent
m=runpy.run_path(str(HERE/'online.py'))
D=m['coordinates']()
def coord(t,l,i):
    return unpack_from('<II',D,(32*t+l)*1040+16*(i+1)+8)
def visible(q,k,r):
    base=r//64*64
    shift=k-q
    stop=min((base+64+shift+31)//32,(k+31)//32)
    dense=min(stop,(base+shift)//32,k//32)
    for kb in range(stop):
        for panel in range(2):
            for x in range(16):
                col=kb*32+panel*16+x
                if kb>=dense:
                    if kb==k//32 and k%32 and panel*16+x>=k%32:continue
                    if kb>=(base+shift)//32 and r+shift<col:continue
                yield col

class Online(unittest.TestCase):
    def test_identity(self):
        s=m['material']().decode()
        b=m['base']()
        self.assertEqual(s[s.index('kernel void service_attention'):],b[b.index('kernel void service_attention'):])
        self.assertEqual(s[:s.index('  static_assert(TQ == 1,')],b[:b.index('  static_assert(TQ == 1,')])
        def sections(text,end):
            return [chunk.split(end)[0] for chunk in text.split('    // Do S = Q @ K.T')[1:]]
        self.assertEqual(sections(b,'    // Update O'),sections(s,'    // Retain strict'))
        for part,n in [('simdgroup_barrier(',2),('threadgroup_barrier(',3),('simd_shuffle(',8),
                       ('simd_all(',1),('factor[i >> 3]',2),('rcp[i >> 3]',1),
                       ('pv.run(left0, right, carry)',2),('pv.run(left1, right, carry)',2),
                       ('right[i] = T(0)',1),('int(y) < lim_rows_q',1)]:
            self.assertEqual(s.count(part),n,part)
        with self.assertRaises(ValueError):m['splice'](b+' ',*m['parts']())
    def test_routes(self):
        # Recover the two gather rounds from source lanes, using raw metadata coordinates.
        for l in range(32):
            first=(l&22)|((l&8)>>3)|((l&1)<<3)
            vectors=[]
            for turn in (0,1):
                src=first^(turn<<3)
                hi=((src>>3)&1)^turn
                vectors.append([coord(0,src,i+2*hi) for i in (0,1,4,5)])
            if l%2:vectors.reverse()
            a,b=vectors
            self.assertEqual(a[:2]+b[:2]+a[2:]+b[2:],[coord(3,l,i) for i in range(8)])
            for i in range(16):
                x,y=coord(5,l,i)
                self.assertEqual(coord(4,l,i),(x,y))
                self.assertEqual(y,coord(0,l,4*(i>>3))[1])
    def test_edges(self):
        for q in (1,15,16,17,31,32,33,63,64,65,2047,2048,2049):
            for k in (q,q+1,q+31,q+2048):
                for r in {x for x in (0,15,16,31,32,63,64,2046,2047,2048,q-1) if x<q}:
                    self.assertEqual(list(visible(q,k,r)),list(range(k-q+r+1)))
            # Last query block. Negative residual rows must not wrap to uint.
            last=(q-1)//64
            stored=set()
            for tm in range(0,64,16):
                for l in range(32):
                    for i in range(16):
                        x,y=coord(5,l,i)
                        if not q%64 or y<q%64-tm:
                            for off in range(0,128,32):
                                stored.add((tm+y,off+x))
            self.assertEqual(stored,{(r,c) for r in range(q-64*last) for c in range(128)})
        for rem in range(1,32):
            reads=[(16*p+y,x) for p in range(2) for l in range(32) for i in range(16)
                   for x,y in (coord(4,l,i),) if 16*p+y<rem]
            self.assertEqual(sorted(reads),[(r,c) for r in range(rem) for c in range(32)])
    def test_online(self):
        # Small exact log2 example with a higher peak after 32 keys and masked future.
        def check(r):
            peak=None
            num=den=F(0)
            for base in (0,32):
                valid=[c for c in range(base,base+32) if c<=32+r]
                logit=lambda c: (5+r%3 if c==32+r else c%4)
                value=lambda c: (c*7+r)%13-6
                high=max(([peak] if peak is not None else [])+[logit(c) for c in valid])
                alpha=F(2)**(peak-high) if peak is not None else 0
                num*=alpha
                den*=alpha
                for panel in (base,base+16):
                    for c in valid:
                        if panel<=c<panel+16:
                            p=F(2)**(logit(c)-high)
                            num+=p*value(c)
                            den+=p
                peak=high
            dense=list(range(33+r))
            exact=F(sum(2**logit(c)*value(c) for c in dense),sum(2**logit(c) for c in dense))
            self.assertEqual(num/den,exact)
            return alpha,den
        rows=[check(r) for r in range(16)]
        self.assertTrue(all(rows[r]!=rows[r+8] for r in range(8)))
        wrong=sum(rows[coord(5,l,i)[1]]!=rows[coord(0,l,i%8)[1]] for l in range(32) for i in range(16))
        self.assertEqual(wrong,256)
    def test_counters(self):
        a,b=[m['counters'](2048,k) for k in (2048,4096)]
        self.assertEqual((a['visible'],b['visible'],a['edge'],b['edge']),(39680,121600,2560,2560))
        for key,total in dict(pv=10649600,uint4_shuffles=5324800,votes=20480,
                              simd_barriers=1331200,threadgroup_barriers=337920,context_bf16=41943040).items():
            self.assertEqual(2*(a[key]+b[key]),total)
if __name__=='__main__':unittest.main()
