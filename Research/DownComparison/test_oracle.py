"""Bounded synthetic slices only."""
import runpy,unittest,struct
from pathlib import Path
from hashlib import sha256
m=runpy.run_path(str(Path(__file__).with_name('oracle.py')))
def direct(n):
    v=struct.unpack('<I',struct.pack('<f',n))[0]
    return struct.pack('<H',(v+32767+((v>>16)&1))>>16)
def scalar(i):
    for shift,prime in ((16,0x7feb352d),(15,0x846ca68b)):
        i=((i^(i//2**shift))*prime)%2**32
    return i^(i//65536)
class Test(unittest.TestCase):
    def test_source(self):
        m['_pins']()
        self.assertEqual(m['SIZES'],(20971520,44564480,2785280,2785280,178257920))
    def test_seed(self):
        for i in (0,1234,m['SEED_WORDS']-128):
            self.assertEqual(m['_seed'](i,128),b''.join(direct((scalar(j+6172835)%255-127)/128) for j in range(i,i+128)))
    def test_weights(self):
        for start in (0,1023,m['GROUPS']-4):
            out=m['_chunk'](start,4,{})
            expected=[bytearray() for _ in out]
            for g in range(start,start+4):
                h=scalar(g+7*98627)
                s=(129+(h&63))/65536
                b=-(128+((h>>6)&63))/8192
                expected[1]+=direct(s);expected[2]+=direct(b)
                for j in range(8):
                    bits=scalar(g*8+j+7*12711111)
                    expected[0]+=struct.pack('<I',bits)
                    for k in range(8):expected[3]+=direct(s*((bits>>(4*k))&15)+b)
            self.assertEqual(out,tuple(expected))
    def test_rounding(self):
        for n in range(-1528,1857):
            self.assertEqual(struct.pack('<H',m['_bf'](n,16)),direct(n/65536))
    def test_slots(self):
        sizes,p=m['_stream'](17,3)
        self.assertEqual(sizes,(34,96,6,6,384))
        x=bytearray(2304)
        x[1696:1856]=bytes.fromhex(''.join(p))
        self.assertFalse(m['compare'](bytes(x),p)['eligible'])
        for i in range(5):
            y=x.copy();y[1696+32*i]^=1
            with self.assertRaises(ValueError):m['compare'](bytes(y),p)
        with self.assertRaises(ValueError):m['compare'](bytes(x[:-1]),p)
if __name__=='__main__':unittest.main()
