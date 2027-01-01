import runpy,struct,unittest
from pathlib import Path
d=runpy.run_path(str(Path(__file__).with_name('down.py')))
K,N=d['K'],d['N']
coords=d['traffic']()['ownership']()

def bf(x):
    word=struct.unpack('<I',struct.pack('<f',x))[0]
    return (word+32767+((word>>16)&1))>>16
def bits(i):
    return ((i+119)*0x7feb352d ^ (i*0x846ca68b>>7))&0xffffffff
def affine(a):
    return (129+(a&63))/65536,-(128+((a>>6)&63))/8192

class TestDown(unittest.TestCase):
    def test_source(self):
        b=d['material']()
        self.assertEqual(d['sha'](b),d['SOURCE'])
        self.assertEqual(d['FLAGS'],('-std=metal4.0','-fno-fast-math','-mmacosx-version-min=26.2'))
        for q in (b'codes[',b'scales[',b'biases[',b'output[',b'=x[',b'HotFrag::mma(',b'bfloat(acc[s][p][i])'):
            self.assertEqual(b.count(q),1,q)
        for q in (b'threadgroup_barrier',b'threadgroup bfloat',b'fast::'):
            self.assertNotIn(q,b)
        self.assertIn(b'right[p],right[p+1],metal::true_type{}',b)
        self.assertIn(b'M!=2048u',b)
    def test_bound(self):
        z=d['certificate']()
        self.assertEqual(z['reads_and_stores'],dict(x=4096,store=4096,meta=64,code=512,naive_code=1024,naive_meta=1024))
        self.assertFalse(z['eligible'] or z['emitted_traffic_known'])
    def test_grid(self):
        shape=(2048,N,K,0)
        self.assertEqual(d['geometry'](shape),((80,32,1),(32,1,1)))
        for m in (2043,2044,2047,2049):
            with self.assertRaises(ValueError):d['geometry']((m,N,K,0))
        for s in ((2048,K,N,0),(2048,N,K,1),(2048,N,K)):
            with self.assertRaises(ValueError):d['geometry'](s)
        for w,n in ((32,128),(64,32)):
            with self.assertRaises(ValueError):d['geometry'](shape,w,n)
        full={(x,y) for x in range(80) for y in range(32)}
        self.assertEqual({d['swizzle'](*pair) for pair in full},full)
    def test_slots(self):
        seen=set()
        for lane in range(32):
            row,col=d['lane_rc'](lane)
            for s in range(4):
                for i in range(8):
                    r=16*s+row+8*(i>>2);c=col+(i&3)
                    self.assertEqual(coords[6,lane,i],(c,r%16))
                    for p in range(4):
                        self.assertEqual(coords[8,lane,8*(p%2)+i],(c+16*(p%2),r%16))
                        seen.add((r,16*p+c))
        self.assertEqual(seen,{(r,c) for r in range(64) for c in range(64)})
    def test_shift_model_only(self):
        for m in (2043,2044,2047,2048):
            rows=[]
            for y in range(32):
                base=d['base_row'](m,y)
                self.assertTrue(0<=base<=m-64)
                rows.extend(r for r in range(base,base+64) if r>=64*y and r<m)
            self.assertEqual(rows,list(range(m)))
            self.assertEqual(1984-d['base_row'](m,31),2048-m)
    def test_order(self):
        b=d['material']()
        marks=[b'vec<float,8>(0.0f)',b'for (uint k=0;k<K;k+=64)',b'for (uint t=0;t<64;t+=16)',
               b'right[p][4*j+q]=bfloat(value+bias)',b'av[i]=x[',b'HotFrag::mma(',b'output[r*N+']
        self.assertEqual(sorted(map(b.index,marks)),list(map(b.index,marks)))
        self.assertEqual([k+t for k in range(0,K,64) for t in range(0,64,16)],list(range(0,K,16)))
        self.assertEqual(bf(1+1/256),0x3f80)
        self.assertEqual(bf(1+3/256),0x3f82)
        self.assertEqual(bf(-0.),0x8000)
    def test_fetched_values(self):
        # Simulate all simultaneous sends before selecting any source lane.
        for panel,k in ((0,0),(1536,8192),(N-64,K-64)):
            metadata={};packed={}
            for l in range(32):
                row,_=d['lane_rc'](l)
                for h in range(2):
                    n=panel+32*h+row+8*(l&1)+16*((l>>3)&1)
                    metadata[h,l]=n*(K//64)+k//64
                for p in range(4):
                    n=panel+16*p+row+8*(l&1)
                    for t in range(0,64,16):
                        packed[t,p,l]=n*(K//8)+(k+t)//8+((l>>3)&1)
            self.assertEqual(len(set(metadata.values())),64)
            self.assertEqual(len(set(packed.values())),512)
            seen=set()
            for (t,p,l),own in packed.items():
                for j in range(2):
                    code=own if j==(l&1) else packed[t,p,l^1]
                    source=(l&22)|j|((p%2)*8)
                    a=metadata[p//2,source]
                    value=bits(code)>>(16*(l&1))
                    for q in range(4):
                        x,y=coords[7,l,(p%2)*8+4*j+q]
                        pos=(panel+32*(p//2)+y)*K+k+t+x
                        self.assertEqual((a,code),(pos//64,pos//8))
                        byte=value>>(4*(q&2))
                        scale,bias=affine(a)
                        got=(scale*0.0625)*(byte&240) if q&1 else scale*(byte&15)
                        expected=scale*((bits(pos//8)>>(4*(pos%8)))&15)
                        self.assertEqual(bf(got+bias),bf(expected+bias))
                        seen.add(pos)
            self.assertEqual(len(seen),4096)
if __name__=='__main__':unittest.main()
