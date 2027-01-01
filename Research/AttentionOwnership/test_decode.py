from pathlib import Path
import runpy
import struct
import unittest

decode = runpy.run_path(str(Path(__file__).with_name('decode.py')))['decode']
PAD = 2**32-1


def wire(replication=1,flip=(),wide=False):
    """Synthetic generator transcribed forward from Swift get_coord."""
    buf = bytearray()
    for t in range(9):
        for lane in range(32):
            span = 8 if t in (0,3,6) else 16
            cap = 64 if wide else span*replication
            buf.extend(struct.pack('<4I',t,lane,2,cap))
            for j in range(64):
                if j>=span*replication:
                    buf.extend(struct.pack('<4I',j,0 if j<cap else 2,PAD,PAD))
                    continue
                i = j%span
                qid = lane>>2
                y = ((qid&4)|((lane>>1)&3)) + (i%8>>2)*8
                x = ((qid&2)|(lane&1))*4 + i%4
                if i>=8:
                    if (t==7) != (t in flip):
                        y += 16
                    else:
                        x += 16
                buf.extend(struct.pack('<4I',j,1,x,y))
    return bytes(buf)


def setrow(b,t,lane,slot,values):
    o = 16*((t*32+lane)*65+1+slot)
    return b[:o]+struct.pack('<4I',*values)+b[o+16:]


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = wire()

    def test_reference(self):
        d = decode(self.b)
        self.assertTrue(d['complete'] and d['fixed_compatible'])
        self.assertEqual(sum(p['valid'] for p in d['planes'].values()),3840)
        self.assertEqual(d['pv_valid_slot_changes'],dict(A=0,B=0,C=0))

    def test_conditional_limits(self):
        d = decode(wire(wide=True))
        self.assertTrue(d['fixed_compatible'])
        self.assertEqual(d['planes']['qk_relaxed.A']['invalid'],32*56)
        for n in (65,32767,32768,65535,65536,PAD):
            self.assertRaises(ValueError,decode,setrow(self.b,0,0,-1,(0,0,2,n)))
        for xy in ((16,0),(0,16),(PAD,0),(2**31,2**31)):
            p = decode(setrow(self.b,0,0,0,(0,1,*xy)))['planes']['pv_relaxed.A']
            self.assertEqual((p['outside'],p['missing']),(1,1))

    def test_wire(self):
        for bad in (self.b[1:],self.b+b'!',bytearray(self.b),bytes([165])*299520):
            self.assertRaises(ValueError,decode,bad)
        for i,row in [(-1,(1,0,2,8)),(-1,(0,1,2,8)),(-1,(0,0,1,8)),(0,(9,1,0,0)),
                      (0,(0,0,1,PAD)),(0,(0,2,PAD,PAD)),(0,(0,3,PAD,PAD)),
                      (8,(8,0,PAD,PAD)),(8,(8,1,0,0)),(8,(8,2,PAD,0))]:
            self.assertRaises(ValueError,decode,setrow(self.b,0,0,i,row))

    def test_axis(self):
        for t,name in [(7,'qk_relaxed.B'),(1,'pv_relaxed.B'),(4,'pv_strict.B'),(8,'qk_relaxed.C')]:
            p = decode(wire(flip=[t]))['planes'][name]
            self.assertEqual((p['outside'],p['missing'],p['duplicates']),(256,256,0))

    def test_hole_and_collision(self):
        for row,delta in [((0,0,PAD,PAD),(1,0)),((0,1,1,0),(0,1))]:
            p = decode(setrow(self.b,1,0,0,row))['planes']['pv_relaxed.B']
            self.assertEqual((p['invalid'],p['duplicates']),delta)
            self.assertEqual(p['missing'],1)

    def test_replication(self):
        for factor in (2,4):
            d = decode(wire(factor))
            self.assertFalse(d['fixed_compatible'] or d['complete'])
            for p in d['planes'].values():
                count = p['shape'][0]*p['shape'][1]
                self.assertEqual(p['multiplicity'],{factor:count})
                self.assertEqual(p['missing'],0)
                self.assertEqual(p['duplicates'],count*(factor-1))

    def test_permute(self):
        b = setrow(setrow(self.b,5,0,0,(0,1,1,0)),5,0,1,(1,1,0,0))
        d = decode(b)
        self.assertTrue(d['complete'])
        self.assertFalse(d['fixed_compatible'])
        self.assertEqual(d['pv_valid_slot_changes'],dict(A=0,B=0,C=2))

    def test_zero_capacity(self):
        b = setrow(self.b,0,0,-1,(0,0,2,0))
        for j in range(8):
            b = setrow(b,0,0,j,(j,2,PAD,PAD))
        p = decode(b)['planes']['pv_relaxed.A']
        self.assertEqual((p['capacity_range'],p['missing'],p['invalid']),((0,8),8,0))


if __name__=='__main__':
    unittest.main()
