from pathlib import Path
import struct, sys, unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import attention40 as a

def f32(b,pos):return struct.unpack_from('<f',b,pos)[0]
def bf16(b,pos):return f32(b'\0\0'+b[pos:pos+2],0)
def narrow(x,bits):
    q=int(x*8192)  # inputs are multiples of 2^-13
    assert q/8192==x
    step=1<<max(0,q.bit_length()-bits)
    return round(q/step)*step/8192

class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw,cls.gold=a.fixture()

    def test_source(self):
        host,metal=a.compose()
        prefix,obs=metal.split(b'\n// Synthetic fragment observation only.')
        self.assertEqual(a.sha(prefix),a.BASE)
        self.assertEqual(obs.count(b'::NAXFrag_t::mma('),2)
        self.assertIn(b'Ktile.frag_at(1, 0),\n              metal::true_type{}',obs)
        self.assertIn(b'Vtile.frag_at(0, 1),\n              metal::false_type{}',obs)
        self.assertIn(b'dispatch(queue,pipe,4,1,128,{{q},{k},{v},{p},{words},{bfout}})',host)
        self.assertEqual(host.count(b'verify(false);'),2)
        self.assertLess(host.index(b"barrier(fd,'R','G')"),host.index(b'MTLCreateSystemDefaultDevice()'))
        self.assertLess(host.index(b'fflush(stdout)'),host.index(b"barrier(fd,'D','E')"))

    def test_decode(self):
        # Independent wire addressing and float sums. Each intermediate is exact.
        raw=self.raw
        for j,h in enumerate((0,4,5,39)):
            for r in (0,1,15,16,31,32,47,48,63):
                q=[bf16(raw,2*((r*40+h)*128+t)) for t in range(128)]
                p=[f32(raw,786432+4*((64*j+r)*32+t)) for t in range(32)]
                self.assertEqual(max(p),1)
                self.assertTrue(all(v==0 for v in p[r+1:]))
                for col in (0,15,16,31):
                    k=[bf16(raw,655360+2*((col*8+h//5)*128+t)) for t in range(128)]
                    for panel in range(8):
                        x=sum(q[t]*k[t] for t in range((panel+1)*16))
                        off=131072*j+8192*panel+128*r+4*col
                        self.assertEqual(struct.pack('<f',x),self.gold[off:off+4])
                for col in (0,15,16,31,32,63,64,95,96,127):
                    v=[bf16(raw,720896+2*((t*8+h//5)*128+col)) for t in range(32)]
                    for panel in range(2):
                        x=sum(p[t]*v[t] for t in range((panel+1)*16))
                        off=j*131072+65536+panel*32768+r*512+col*4
                        self.assertEqual(struct.pack('<f',x),self.gold[off:off+4])
                    w=struct.unpack('<I',struct.pack('<f',x))[0]
                    expected=round(w/65536)
                    self.assertEqual(struct.unpack_from('<H',self.gold,524288+2*((40*r+h)*128+col))[0],expected)

    def test_discriminates(self):
        self.assertLess(max(128*63**2,32*8192*31),2**24)
        for bits in (8,11):
            p=[f32(self.raw,786432+4*(31*32+t)) for t in range(32)]
            v=[bf16(self.raw,720896+2*(t*1024+127)) for t in range(32)]
            self.assertNotEqual(sum(narrow(z,bits)*w for z,w in zip(p,v)),sum(z*w for z,w in zip(p,v)))
        # A split first half of K16 must not pass as the intended QK product.
        q=[bf16(self.raw,2*t) for t in range(16)]
        k=[bf16(self.raw,655360+2*t) for t in range(16)]
        self.assertNotEqual(sum(q[t]*k[t] for t in range(8)),f32(self.gold,0))
        # PV transposing its first 16x16 value block is also detectable.
        wrong=sum(p[t]*bf16(self.raw,720896+2*t) for t in range(16))
        self.assertNotEqual(wrong,f32(self.gold,65536+31*512))

    def test_failure(self):
        self.assertFalse(a.require_exact(self.gold)['service_verified'])
        for bad in (self.gold[:-1],self.gold+b'0',bytearray(self.gold)):
            with self.assertRaises(ValueError): a.score(bad)
        raw=bytearray(self.gold)
        for off in (0,65536,524288,524288+256):
            raw[off]^=1
        result=a.score(bytes(raw))
        self.assertEqual(result['different'],dict(qk=1,pv=1,bf16=1,poison=1))
        with self.assertRaises(ValueError): a.require_exact(bytes(raw))

if __name__=='__main__': unittest.main()
