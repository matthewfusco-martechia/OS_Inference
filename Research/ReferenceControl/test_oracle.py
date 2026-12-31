"""Check integer staging against independent IEEE packing and direct panel reductions."""
from pathlib import Path
import struct,sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import oracle as c

def bf(value):
    u=struct.unpack('<I',struct.pack('<f',value))[0]
    return (u+32767+((u>>16)&1))>>16

def decode(word):
    return struct.unpack('<f',struct.pack('<I',word<<16))[0]

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x,cls.w=c.operands()
        cls.a,cls.b=c.wire(cls.x,cls.w)
        cls.raw,cls.bound,cls.coarse=c.exact_planes(cls.x,cls.w)

    def test_all_input_words(self):
        self.assertEqual(c.digest(self.a),'c0131966d5af580bb988b8beeba143a7e390e8f83e442eb9652c76bc016f7bd6')
        self.assertEqual(c.digest(self.b),'3bda0a2db2c2f15b93a1ea912ed0a1530e6f98a3358d6458910be9c22cd5d1f5')
        a=[bf((c.mix(i+1234567)%255-127)/128) for i in range(16*c.K)]
        b=[]
        for i in range(32*c.K):
            h=c.mix(i//64+98627)
            scale=(129+(h&63))/65536
            bias=-(128+((h>>6)&63))/8192
            n=(c.mix(i//8+12711111)>>(4*(i%8)))&15
            b.append(bf(scale*n+bias))
        self.assertEqual(self.a,struct.pack('<81920H',*a))
        self.assertEqual(self.b,struct.pack('<163840H',*b))

    def test_planes(self):
        self.assertEqual(c.digest(self.raw[:2048]),'98908b422262da831a62e32a526d83c6fb2bbde9a6f7e598d1851029f4112fa3')
        self.assertEqual(self.raw[:4],bytes.fromhex('a023873d'))
        self.assertEqual(len(self.raw),655360)
        self.assertEqual(self.bound,17822224)
        self.assertEqual(self.coarse,[(13,15,j,4 if j==5072 else 2) for j in range(4960,5120,16)])
        self.assertEqual(c.digest(self.raw),'5829e10dbb0c78101040e8794154bf93e3bd27f30e4d46b027369078ebdfe368')
        self.assertEqual(c.digest(self.raw[-2048:]),'009de8bd052e361cfd11ddae64ff6f41756a358e2b1e1abd87bfde07b2fde481')

    def test_decoded_order(self):
        # Traverse panel-major and reverse the inner product. Round each panel to binary32.
        a=[decode(w) for w in struct.unpack('<81920H',self.a)]
        b=[decode(w) for w in struct.unpack('<163840H',self.b)]
        sums=[0.0]*512
        for j in range(320):
            for i in range(512):
                r,col=divmod(i,32)
                start=r*c.K+16*j
                weight=col*c.K+16*j
                v=sum((a[start+k]*b[weight+k] for k in reversed(range(16))),sums[i])
                sums[i]=struct.unpack('<f',struct.pack('<f',v))[0]
            self.assertEqual(struct.pack('<512f',*sums),self.raw[2048*j:2048*(j+1)])
        self.assertEqual(c.digest(struct.pack('<512H',*map(bf,sums))),
                         '7b9220362fdeedb509db30883a203984b06af3255724db332796570279388325')

    def test_rejections(self):
        with self.assertRaises(ValueError):c.accumulate(1<<24,[1]+[0]*15)
        with self.assertRaises(ValueError):c.bits((1<<24)+1,23,23)
        with self.assertRaises(ValueError):c.wire(self.x[1:]+[0],self.w)
        with self.assertRaises(ValueError):c.wire(self.x,self.w[::-1])
        self.assertEqual(c.accumulate(1<<24,[2]+[0]*15)[0],(1<<24)+2)
        self.assertEqual(c.bf_units(-257),-256)
        self.assertEqual(c.bf_units(259),260)

if __name__=='__main__':unittest.main()
