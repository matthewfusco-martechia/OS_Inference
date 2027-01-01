import runpy, unittest
from pathlib import Path
from struct import pack,unpack_from

HERE=Path(__file__).resolve().parent
m=runpy.run_path(str(HERE/'predict.py'))

def synthetic(swap=False):
    """An algebraic representative only. No measured coordinates assumed."""
    out=bytearray()
    for tag in range(9):
        for lane in range(32):
            n=8 if tag%3==0 else 16
            out.extend(pack('<4I',tag,lane,2,n))
            for i in range(64):
                if i>=n:
                    out.extend(pack('<4I',i,2,0xffffffff,0xffffffff))
                    continue
                x=(lane&1)*4+(lane&8)+i%4+16*(i>=8 and tag!=7)
                y=((lane>>1)&3)+((lane>>2)&4)+(i&4)*2+16*(i>=8 and tag==7)
                if tag==4:
                    x,y=x%16+16*(y//8),4*((y%8)//2)+y%2+2*(x//16)
                if tag==5:
                    x,y=x%16+16*(y//8),y%8+8*(x//16)
                if swap and tag==3: x^=1
                if swap and tag==4: y^=1
                out.extend(pack('<4I',i,1,x,y))
    return bytes(out)

class Tests(unittest.TestCase):
    def test_reconstruction(self):
        maps=m['wire_maps'](synthetic())
        for s in (True,False):
            self.assertEqual(m['terms'](maps,s),m['terms'](None,s))
            wire,raw=m['reconstruct'](s)
            self.assertEqual(m['predict'](wire,maps,s),raw)
            if s: self.assertEqual(unpack_from('<f',raw,65536+64)[0],-43186/262144)
    def test_indeterminacy(self):
        a,b=[m['wire_maps'](synthetic(s)) for s in (False,True)]
        self.assertNotEqual(a[3],b[3])
        self.assertNotEqual(a[4],b[4])
        self.assertEqual(m['terms'](a),m['terms'](b))
        for i in (4,5):
            c=a.copy()
            c[i]=a[i-3]
            self.assertNotEqual(m['terms'](c),m['terms']())
    def test_malformed(self):
        data=synthetic()
        for bad in (data[1:],data[:32]+data[16:32]+data[48:],bytes(len(data))):
            with self.assertRaises(ValueError):m['wire_maps'](bad)
        with self.assertRaises(ValueError):m['predict'](b'')
    def test_derivation(self):
        path=HERE.parents[1]/'Research/AttentionFragments/precision.py'
        self.assertEqual(m['sha'](path.read_bytes()),'a80ef7fb9885872f5202fe74c8bfa3949daf203a1b1b93d07c2be2b86e815503')
        p=runpy.run_path(str(path))
        w,raw=m['reconstruct'](True)
        v=p['_weights'](w,0,0)
        cols=[s+j for s in range(0,128,32) for j in range(4)]
        basis=[v[c][:8]+v[c+16][:8] for c in cols]
        denom,inv=p['_inverse'](basis)
        for r in range(8):
            for t in (0,16):
                y=[int(unpack_from('<f',raw,65536+512*r+4*(c+t))[0]*262144) for c in cols]
                nums=p['_dots'](inv,y)
                coeff=p['_coefficients'](w,0,r+t//2,0)
                self.assertEqual(nums,[denom*coeff[k] for k in (0,1,4,5,8,9,12,13,2,3,6,7,10,11,14,15)])

if __name__=='__main__': unittest.main()
