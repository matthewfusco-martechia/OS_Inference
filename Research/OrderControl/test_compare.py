from pathlib import Path
import struct, sys, unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import compare as o

def flip(b,i):
    return b[:i]+bytes([b[i]^128])+b[i+1:]

class Order(unittest.TestCase):
    def setUp(self):
        self.data,self.first=o.fixture()

    def test_source(self):
        host=o.source().decode()
        self.assertEqual(host.count('dispatch(queue,'),1)
        self.assertEqual(host.count('verify(false);'),2)
        for s in ('constexpr U k=32;', 'load(d,lib,@"reference",32)', 'shape[]={rows,S,k,1}',
                  'dispatch(queue,ref,1,1,32,{{x},{w},{fp},{y},{prefix}},shape);',
                  'stage(x,0,rows);','stage(w,256,S);','x.digest()==xSHA && w.digest()==wSHA',
                  'for (auto z:{&x,&w,&fp,&y,&prefix}) z->verify();',
                  'if (strcmp(argv[1],"32")) return 1;', 'need(live==12800 && peak==live,'):
            self.assertIn(s,host)
        self.assertEqual(12800,sum([1024,2048,2048,1024,4096])+5*512)
        sequence=['"input identity"', "barrier(fd,'R','G')",'MTLCreateSystemDefaultDevice()',
                  'verify(true);','dispatch(queue,','verify(false);','{&prefix,&fp,&y}',
                  'fflush(stdout)',"barrier(fd,'D','E')",'verify(false);']
        start=0
        for token in sequence: start=host.index(token,start)+len(token)
        self.assertNotIn('relay_panel',host)
        with self.assertRaises(ValueError): o._overlay(host)

    def test_operand_integrity(self):
        a,b=o.operands(self.data)
        self.assertEqual(b''.join((a+b)[i*64+j:i*64+j+32] for j in [0,32] for i in range(48)),self.data)
        for bad in [self.data[:-2],self.data+b'\0',self.data[1536:]+self.data[:1536]]+[
                flip(self.data,j) for j in (0,511,512,1535,1536,2047,2048,3071)]:
            with self.assertRaises(ValueError): o.operands(bad)

    def test_independent_scalar(self):
        exact,left=o.scalar(self.data)
        # Independent FP32 pack after each addition versus once per prefix.
        panels=list(struct.iter_unpack('<768H',self.data))
        def bf(v): return struct.unpack('<f',struct.pack('<I',v<<16))[0]
        for i in range(16):
            for j in range(32):
                e=l=0
                for h,block in enumerate(panels):
                    for t in range(16):
                        v=bf(block[16*i+t])*bf(block[256+16*j+t])
                        e+=v
                        l=struct.unpack('<f',struct.pack('<f',l+v))[0]
                    off=4*(32*i+j)
                    self.assertEqual(struct.pack('<f',e),exact[h][off:off+4])
                    self.assertEqual(struct.pack('<f',l),left[h][off:off+4])
        for (p,q),count in zip((exact,left),(448,320)):
            y=b''.join(struct.pack('<H',o.cast(v)) for v, in struct.iter_unpack('<I',q))
            bad=p+q+q+y
            result=o.arithmetic(bad)
            self.assertEqual(result['k16_different'],count)
            self.assertFalse(result['k32_digest_equal'])
            self.assertFalse(result['exact'])
            with self.assertRaises(ValueError): o.require_exact(self.first+bad[2048:])

    def test_rounding(self):
        for w,v in [(0,0),(0x80000000,0x8000),(32768,0),(32769,1),(0x3f808000,0x3f80),
                    (0xbf818000,0xbf82),(0x3fffffff,0x4000)]:
            self.assertEqual(o.cast(w),v)
        for w in [-1,True,2**32,0xff800000,0x7fc00000,0x7f7fffff]:
            with self.assertRaises(ValueError): o.cast(w)

    def test_stream_double(self):
        # Only this low-level test substitutes a second plane. Production uses GOLD.
        q=struct.pack('<II',0x3f808000,0xbf818000)+bytes(2040)
        y=struct.pack('<HH',0x3f80,0xbf82)+bytes(1020)
        gold=(o.GOLD[0],o.sha(q))
        raw=self.first+q+q+y
        self.assertTrue(o._compare(raw,gold,self.first)['exact'])
        self.assertFalse(o.arithmetic(raw)['exact'])
        for i in [3,2047,2048,4095,4096,6143,6144,7167]:
            self.assertFalse(o._compare(flip(raw,i),gold,self.first)['exact'])
        for bad in [raw[:-1],raw+b' ',bytearray(raw)]:
            with self.assertRaises(ValueError): o.arithmetic(bad)
        for v in [0x7fc00000,0xff800000,0x7f7fffff]:
            bad=struct.pack('<I',v)+q[4:]
            r=o._compare(self.first+bad+bad+y,(gold[0],o.sha(bad)),self.first)
            self.assertFalse(r['exact'])
            self.assertEqual(r['bad_casts'],1)

    def test_sensitivity(self):
        self.assertEqual(o.coverage(),dict(elements=512,once=448,left=320,first_words=[0,2,1],later_differ=[True,True]))

    def test_published_scope(self):
        import json
        report=json.loads((Path(__file__).parent/'observed.json').read_bytes())
        self.assertIs(report['timing_eligible'],False)
        self.assertEqual(report['order']['sha256'],o.STREAM_SHA)
        self.assertEqual(report['order']['prefix_sha256'],list(o.GOLD))
        self.assertEqual(report['input_sha256'],o.INPUT)
        self.assertEqual(report['build']['host_source_sha256'],o.sha(o.source()))
        self.assertEqual(report['guards']['peak_sample_bytes'],max(report['guards']['process_samples_bytes']))
        self.assertTrue(all(type(v) is int and v==0 for v in report['exits'].values()))
        self.assertEqual([r['child'] for r in report['prior']],[False,False,False])
        with self.assertRaises(ValueError):o.compare_record(report,self.first+bytes(5120))

if __name__=='__main__': unittest.main()
