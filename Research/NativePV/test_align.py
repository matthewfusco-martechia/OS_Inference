from pathlib import Path
import runpy,unittest
from struct import pack_into

m=runpy.run_path(str(Path(__file__).with_name('align.py')))
class Test(unittest.TestCase):
    def test_tail(self):
        _,old,strict=m['original']()
        host,shader=m['material']()
        self.assertEqual(host,old)
        self.assertEqual(shader[:strict.index(m['ANCHOR'])],strict[:strict.index(m['ANCHOR'])])
        tail=shader[strict.index(m['ANCHOR']):]
        for term in (b'16, 32, 16, false, false, false',b'simd_all(mapped)',b'threadgroup_barrier(',
                     b'left0[i] = prob[p];',b'left1[i] = prob[p + 16];',b'right[i] = V[',
                     b'pv.run(left0, right, carry);',b'pv.run(left1, right, carry);',
                     b'trace[16384 + ik*8192 + (tm + y)*128 + id*16 + x] = carry[i];',
                     b'if (ik == 1) O[y*5120 + id*16 + x] = bfloat(carry[i]);'):
            self.assertEqual(tail.count(term),1)
        self.assertLess(tail.index(b'left1[i] ='),tail.index(b'for (short id'))
        self.assertLess(tail.index(b'carry[i] = 0.0f'),tail.index(b'for (short ik'))
        self.assertNotIn(b'simd_shuffle',tail)
    def test_wire(self):
        blob=m['wire']()
        m['validate'](blob)
        for tag,i,pos,x in ((3,-1,3,9),(3,2,2,2),(4,4,2,0),(5,8,3,0),(5,0,1,0),(5,16,1,1),(7,0,2,16)):
            bad=bytearray(blob)
            pack_into('<I',bad,tag*32*1040+(i+1)*16+4*pos,x)
            with self.assertRaises(ValueError):m['validate'](bytes(bad))
    def test_softmax_route(self):
        d=set()
        for lane in range(32):
            for i in range(8):
                s,j=m['route'](lane,i)
                self.assertEqual(m['xy'](0,s,j),m['xy'](3,lane,i))
                d.add((s,j))
                # Sender emits its own bit3 half first, then the opposite.
                gather=(lane&22)|((lane>>3)&1)|((lane&1)<<3)
                turn=((i>>1)&1)^(lane&1)
                sender=gather^(turn<<3)
                self.assertEqual((s,j),(sender,(i&5)|((((sender>>3)&1)^turn)<<1)))
                # C row rescale selects the same row's factor as the legacy Stile row.
                for c in (i,i+8):
                    self.assertEqual(m['xy'](5,lane,c)[1],m['xy'](0,lane,4*(c>>3))[1])
        self.assertEqual(len(d),256)
    def test_replay(self):
        self.assertEqual(m['replay'](),dict(p_staged=8192,v_read=65536,pv=65536,
                                            bf16=32768,poison=294912,qk_rescored=False))
if __name__=='__main__':unittest.main()
