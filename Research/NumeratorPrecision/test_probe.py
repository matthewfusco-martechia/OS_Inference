from pathlib import Path
import struct,runpy,unittest
p=runpy.run_path(str(Path(__file__).with_name('probe.py')))
sha=p['sha']
def word(f):return struct.unpack('<I',struct.pack('<f',f))[0]
def value(n):return struct.unpack('<f',struct.pack('<I',n))[0]
def f(x):return value(word(x))
def bf(x):
    n=word(x)
    return (n+32767+((n>>16)&1))>>16

class Test(unittest.TestCase):
    def test_inversion(self):
        old,s=p['base']()
        h,t=p['material'](sha(b'synthetic source pin'),mode=p['MODE'])
        self.assertNotEqual(old,h)
        self.assertEqual(p['recover'](t),s)
        self.assertEqual(t.count(b' & uint4(0xffffe000u)'),16)
        self.assertEqual(t.count(b'16, 32, 16, false, false, false,'),2)
        for func in t.split(b'METAL_FUNC void oscilla_')[1:]:
            if b'native61' not in func:continue
            loops=func.split(b'Stile.template row_reduce<SumOp>(sum_score);')
            self.assertEqual(len(loops),3)
            for loop in loops[1:]:
                before,after=loop.split(b'pv.run(left0',1)
                self.assertEqual(before.count(b'uint4(0xffffe000u)'),4)
                self.assertIn(b'pv.run(left1',after)
        for x in (s,t[:-1],t.replace(b'0xffffe000u',b'0xfffff000u',1)):
            with self.assertRaises(ValueError):p['recover'](x)
    def test_limits(self):
        for pin,mode in [(p['OLD'],p['MODE']),('0'*64,p['MODE']),('a'*64,'timing'),('a'*64,'strict')]:
            with self.assertRaises(ValueError):p['material'](pin,mode=mode)
        pair=('a'*64,'b'*64)
        with self.assertRaisesRegex(ValueError,'non-discriminating'):
            p['classify'](b'',stock_ctx_sha=pair,strict_ctx_sha=pair)
        with self.assertRaisesRegex(ValueError,'wire'):
            p['classify'](b'',stock_ctx_sha=pair,strict_ctx_sha=pair[::-1])
    def test_discriminator(self):
        # Single already-exponentiated two-key probability row. No model.
        x=4123/8192
        t=value(word(x)&0xffffe000)
        h=struct.unpack('<e',struct.pack('<e',x))[0]
        def ctx(n,d):
            return bf(f(f(-.5+n)*f(1/f(1+d))))
        self.assertEqual([ctx(x,x),ctx(t,x),ctx(h,x),ctx(t,t)],[0x3b10,0x3aff,0x3b15,0x3b00])
        for i in range(128):
            self.assertEqual(value(word(2.**-i)&0xffffe000),2.**-i)
    def test_truncation(self):
        for exponent in (1,60,126):
            for top in range(1024):
                for low in (0,4095,4096,4097,8191):
                    n=exponent<<23|top<<13|low
                    self.assertEqual(value(n&0xffffe000),(1024+top)*2.**(exponent-137))
if __name__=='__main__':unittest.main()
