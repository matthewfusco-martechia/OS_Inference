from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import control

SHAPES=[("query",5120,5120),("key",1024,5120),("value",1024,5120),
        ("output",5120,5120),("gate",17408,5120),("up",17408,5120),("down",5120,17408)]


def plan():
    m=2048
    common=[2*m*17408]*3
    peaks=[]
    rows=[]
    for i,(name,n,k) in enumerate(SHAPES,1):
        full=common+[2*n*k,n*k//2,n*k//32,n*k//32]+[4*m*n,2*m*n]*2
        tap=full+[4*(k//16)*m*32]*2+[2*32*k]+[4*m*32,2*m*32]*2
        active=full+common if name=="up" else []
        peaks.append(max(sum(x)+512*len(x) for x in (active,tap)))
        rows.append((name,n,k,0,32*(1+(37*i)%(n//32-2)),n-32))
    expected=dict(ok=True,roles=7,rows=m,columns_per_tap=96,
        prefixes=sum(k//16*m*96 for _,n,k in SHAPES),
        coefficients=sum(k*96 for _,n,k in SHAPES),
        full_words=sum(m*n for _,n,k in SHAPES),
        activation_words=2*m*17408,peak_buffer_bytes=max(peaks))
    return rows,peaks,expected


class Test(unittest.TestCase):
    def test_grid(self):
        rows,peaks,expected=plan()
        for name,n,k,*starts in rows:
            self.assertEqual(len(set(starts)),3)
            for off in starts:
                self.assertTrue(0<=off<=n-32 and off%32==0)
                for size in (2*k,k//2,k//32):
                    self.assertEqual(off*size%256,0)
                    self.assertLessEqual((off+32)*size,n*size)
        self.assertEqual(expected["peak_buffer_bytes"],max(peaks))
        self.assertLess(max(peaks),2<<30)

    def test_lane_map(self):
        out=[]
        for lane in range(32):
            row=((lane>>2)&4)|((lane>>1)&3)
            col=(((lane>>2)&2)|(lane&1))*4
            for i in range(8):
                for side in (0,16):
                    out.append((row+(i>>2)*8)*32+col+(i&3)+side)
        self.assertEqual(sorted(out),list(range(512)))

    def test_control(self):
        src=control.source()
        self.assertEqual(sha256(src.encode()).hexdigest(),
                         "cc1e2062cdc18272974f6470f3ce9cb6decb481cd655f248d65b2638ccbc8dca")
        self.assertIn("HotFrag::mma(c0,c1,av",src)
        self.assertNotIn("relay_panel",src)
        self.assertIn("bfloat((g < 0) ? e : 1 - e)",src)

    def test_protocol(self):
        src=Path(__file__).with_name("roles.mm").read_text()
        self.assertLess(src.index("getchar()=='G'"),src.index("MTLCreateSystemDefaultDevice"))
        self.assertLess(src.index("fflush(stdout) && getchar()=='E'"),src.index("int main"))
        self.assertIn("bytes+2*guard<=limit-live",src)
        self.assertEqual(src.count("dispatch(queue,panel"),2)
        self.assertEqual(src.count("dispatch(queue,tap"),1)


if __name__=="__main__":
    print(json.dumps(plan()))
    unittest.main()
