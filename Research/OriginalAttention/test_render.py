from pathlib import Path
import runpy,unittest,struct
here=Path(__file__).resolve().parent
r=runpy.run_path(str(here/'render.py'))
map_sources=runpy.run_path(str(here/'mapping.py'))['sources']
def reviewers():
    data=[(here.parent/p).read_bytes() for p in ('NumeratorPrecision/observer.py','NumeratorPrecision/inspect126.py','NumeratorPrecision/bounds.py')]
    out=[]
    for src in map_sources(*data):
        ns={}
        exec(src,ns)
        out.append(ns)
    return out
class Test(unittest.TestCase):
    def test_identity(self):
        h,s=r['material']()
        original,b,w=r['originals']()
        self.assertEqual(s[:len(b)],b)
        self.assertEqual(h,r['repin'](original,w['INPUT']))
        t=s[len(b):]
        for token,n in [(b'otile_t::NAXFrag_t::mma(',2),(b'Otile.frag_at(0,strip130)[i130]',7),
                        (b'simdgroup_barrier(',2),(b'16u*strip130 + sn',7),(b'uint4(0xffffe000u)',0),
                        (b'128u*ik',2),(b'const uint head62 = tid.y == 21 ? 0u : tid.y == 32 ? 1u : tid.y == 9 ? 2u : tid.y == 4 ? 3u',1)]:
            self.assertEqual(t.count(token),n,token)
        with self.assertRaises(ValueError):r['instrument'](b+b' ',w)
    def test_lane_mapping(self):
        coords=set()
        for lane in range(32):
            sn=4*(((lane>>2)&2)|(lane&1))
            sm=((lane>>2)&4)|((lane>>1)&3)
            for strip in range(8):
                for i in range(8):
                    xy=(sm+8*(i>>2),16*strip+sn+(i&3))
                    self.assertNotIn(xy,coords)
                    coords.add(xy)
        self.assertEqual(coords,{(y,x) for y in range(16) for x in range(128)})
    def test_records(self):
        o,i,b=reviewers()
        oracle=runpy.run_path(str(r['ROOT']/'CausalPV/oracle.py'))
        seen=set()
        self.assertEqual(i['HEADS'],(21,32,9,4))
        for key,(off,other) in zip(o['positions'](),b['locations'](),strict=True):
            self.assertEqual(key,other)
            c,row,h,slot,k=key
            if slot==0:prev=None
            block=oracle['record'](c,(row%2048)//64,h,row,slot)
            ctx=struct.unpack_from('<128H',oracle['context'](row),h*256) if slot==2 else None
            prev=o['record'](block,key,prev,ctx)
            self.assertIn(b['inspect_record'](block,key),(0,None))
            if slot==2:seen.add((row,h))
        self.assertEqual(off+3072,93323264)
        self.assertTrue({(15,21),(16,32),(22,9),(2048,4)}<=seen)
    def test_remap(self):
        with self.assertRaises(ValueError):map_sources(b'',b'',b'')
        o,_,_=reviewers()
        block=bytearray(3072)
        with self.assertRaises(ValueError):o['record'](block,(0,15,21,1,0),None,None)
if __name__=='__main__':unittest.main()
