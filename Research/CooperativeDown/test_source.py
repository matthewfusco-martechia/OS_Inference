import unittest,struct,runpy
from pathlib import Path
d=runpy.run_path(str(Path(__file__).with_name('source.py')))
sha=d['sha']
class Test(unittest.TestCase):
    def test_inputs(self):
        self.assertEqual(d['input_pins'](),d['INPUTS'])
        self.assertEqual(d['ARENA'],677650688)
        self.assertLess(d['ARENA'],2<<30)
    def test_bindings(self):
        out=d['material']()
        self.assertEqual(list(out),['capture.mm','down.metal','trace.metal'])
        h=out['capture.mm']
        self.assertEqual(h.count(b'dispatch(queue,'),4)
        self.assertIn(b'index==5) ++index;',h)
        self.assertIn(b'setBytes:shape length:16 atIndex:5',h)
        self.assertIn(b'{{x},{codes},{scales},{biases},{traced},{tap}},full',h)
        self.assertIn(b'[[buffer(6)]]',out['trace.metal'])
        self.assertNotIn(b'[[buffer(6)]]',out['down.metal'])
        seq=[b"barrier(fd,'R','G')",b'capture251(argv);',b'need(live==0',b"barrier(fd,'D','E')",b'::close(fd)']
        self.assertEqual(list(map(h.index,seq)),sorted(map(h.index,seq)))
        self.assertNotRegex(h,br"\bstdin\b")
    def test_inverse(self):
        out=d['material']();t=out['trace.metal']
        self.assertEqual(d['inverse'](t),out['down.metal'])
        for x in (t+b' ',t.replace(b'==16u',b'==32u'),t.replace(b'17408',b'5120')):
            with self.assertRaises(ValueError):d['inverse'](x)
    def test_trace(self):
        self.assertEqual([k+t for k in range(0,17408,64) for t in range(0,64,16)
                          if k+t in (0,16,17408-16)],[0,16,17392])
        dest=set()
        for l in range(32):
            row=((l>>2)&4)|((l>>1)&3)
            col=(((l>>2)&2)|(l&1))*4
            for s in range(4):
                for p in (0,2):
                    for i in range(8):
                        r=16*s+row+8*(i>>2)
                        for j in (0,16):
                            dest.add((r,16*p+col+(i&3)+j))
        self.assertEqual(dest,{(r,c) for r in range(64) for c in range(64)})
        self.assertLess(3*2048*5120,2**32)
    def test_ties(self):
        for n in range(32,64):
            sign=-1 if n&2 else 1
            word=49 if n&1 else 17
            value=sign*((word&15)+(word>>4)/256)
            bits=struct.unpack('<I',struct.pack('<f',value))[0]
            self.assertEqual(bits,(0x80000000 if n&2 else 0)|(0x3f818000 if n&1 else 0x3f808000))
            self.assertEqual(d['bf'](value),(0x8000 if n&2 else 0)|(0x3f82 if n&1 else 0x3f80))
        self.assertEqual(d['bf'](-0.),0x8000)
    def test_order(self):
        case=d['module'](d['P']/'Research/OrderControl/compare.py','9ffab6405176576a4ce4b0541b7eb69b8d0b8e4bf4dbfbf81159b6cfcc749075')
        a,first=case['fixture']()
        self.assertEqual(d['order']()[2],first)
        for alt in case['scalar'](a):
            self.assertTrue(all(sha(tile)!=ref for tile,ref in zip(alt,d['GOLD'])))
    def test_wire(self):
        # Synthetic second panel only. Production rejects it. Use an isolated
        # function globals copy to exercise the remaining integrity checks.
        first=d['order']()[2];second=struct.pack('<512f',*range(512))
        seals=[sha(bytes([i])) for i in range(4)]
        fake=first+second+''.join([*d['INPUTS'],*seals,*seals,seals[-1]]).encode()
        with self.assertRaises(ValueError):d['review'](fake)
        f=d['review']
        check=type(f)(f.__code__,dict(f.__globals__,GOLD=(sha(first),sha(second))))
        report=check(fake)
        self.assertFalse(report['eligible'] or report['timing'] or report['full_raw_replay'])
        for idx in [0,2048]+[4096+64*i for i in range(16)]:
            bad=bytearray(fake)
            bad[idx]=ord('a') if bad[idx]!=ord('a') else ord('b')
            with self.assertRaises(ValueError):check(bytes(bad))
        for bad in (fake+b' ',fake[:-1],bytearray(fake)):
            with self.assertRaises(ValueError):check(bad)
if __name__=='__main__':unittest.main()
