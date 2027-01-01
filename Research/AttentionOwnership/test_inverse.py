import unittest,runpy
from pathlib import Path
from struct import unpack_from,pack_into
from hashlib import sha256
here=Path(__file__).resolve().parent
m=runpy.run_path(str(here/'inverse.py'))
def sample(change_k=False):
    p=here/'test_predict.py'
    if sha256(p.read_bytes()).hexdigest()!='513b17e97c95e31c5dca81da81d733320e2d2d6f93a1feefb500c378154ad2ab':
        raise ValueError('sample')
    d=bytearray(runpy.run_path(str(p))['synthetic']())
    if change_k:
        # An equivalent K labeling of the same retrospective integer contraction.
        for tag in (3,4):
            for l in range(32):
                for i in range(8 if tag==3 else 16):
                    off=((tag*32+l)*65+1+i)*16+8+4*(tag-3)
                    k=unpack_from('<I',d,off)[0]
                    pack_into('<I',d,off,(k&1)+2*(k//4)+4*(k&2))
    return bytes(d)

class Inverse(unittest.TestCase):
    def test_two_labelings(self):
        for alt in (False,True):
            s=m['score'](sample(alt))
            self.assertEqual((s['prefix'],s['final']),(65536,32768))
            c=s['cost']
            self.assertEqual((c['sg_blocks'],c['pv_calls'],c['base_v_bytes']),(1331200,10649600,10905190400))
            self.assertEqual([r['remote'] for r in c['routes']], [192,0,0,0] if alt else [0,384,0,0])
    def test_bijection(self):
        for (take,put),n in zip(m['inverse'](sample()),(256,512,512)):
            self.assertEqual([put[t] for t in take],list(range(n)))
            self.assertEqual([take[t] for t in put],list(range(n)))
    def test_corrupt(self):
        d=sample()
        for tag,slot,word,val in ((3,1,2,0),(3,0,2,16),(4,0,3,16),(5,0,2,32),
                                  (3,0,1,0),(3,8,1,1),(7,0,2,15),(3,-1,3,65)):
            b=bytearray(d)
            pack_into('<I',b,((tag*32)*65+slot+1)*16+4*word,val)
            with self.assertRaises(ValueError): m['inverse'](bytes(b))
        with self.assertRaises(ValueError): m['inverse'](d[1:])
    def test_order_sensitive(self):
        # Positive FP32 adjacent additions to one. Reordering changes the sum.
        def add(a,b): return unpack_from('<f',m['pack']('<f',a+b))[0]
        h=2**-24
        self.assertNotEqual(add(add(1,h),h),add(1,add(h,h)))
if __name__=='__main__': unittest.main()
