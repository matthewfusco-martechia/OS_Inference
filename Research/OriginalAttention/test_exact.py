from pathlib import Path
import runpy,unittest,struct
here=Path(__file__).resolve().parent
x=runpy.run_path(str(here/'exact.py'))
w=lambda a:struct.unpack('<I',struct.pack('<f',a))[0]
def pad(a):return a+[0]*(16-len(a))
class Test(unittest.TestCase):
    def test_round(self):
        for exponent in range(255):
            for tail in (0,1,0x7fff,0x8000,0x8001,0x7e1234):
                n=(exponent<<23)+tail
                self.assertEqual(x['rn'](x['units'](n)),n)
                self.assertEqual(x['bf'](n),(n+32767+((n>>16)&1))>>16)
        self.assertEqual(x['mul'](0x80000000,w(1)),0x80000000)
    def test_signed(self):
        a=x['panel'](pad([w(1),w(4123/8192)]),pad([0x3f00,0xbf80]),0,w(-24/8192))
        self.assertIn('chop_once',a['matching'])
        self.assertNotIn('full_once',a['matching'])
        b=x['panel'](pad([w(1),w(2**-25)]),pad([0,0x3f80]),0,0)
        self.assertEqual(b['matching'],['half_rtz_once'])
    def test_cancel(self):
        z=x['panel']([w(1)]*16,pad([0x3f80,0x3300,0xbf80,0x3300]),0,0)
        self.assertEqual(z['matching'],['chop_pairwise'])
        self.assertEqual(z['predictions']['chop_serial'],w(2**-25))
        self.assertEqual(z['predictions']['chop_once'],w(2**-24))
        z=x['panel'](pad([w(1)]),pad([0xbf80]),w(1),0)
        self.assertIsNone(z['cancellation'])
    def test_midpoint(self):
        for n in [0x3f808000,0x3f808001,0xbf807fff]:
            z=x['normalize'](n,w(1),w(1),n,x['bf'](n))
            self.assertEqual(z['midpoint_distance'],(n&65535)-32768)
            with self.assertRaises(ValueError):x['normalize'](n,w(1),w(1),n^1,x['bf'](n))
    def test_windows(self):
        oracle=runpy.run_path(str(here.parent/'CausalPV/oracle.py'))
        for (r,h),d in zip(x['SITES'],(29,77,126,13)):
            c=r//2048
            def fetch(s):return struct.unpack('<768I',oracle['record'](c,0,h,r,s))
            def value(k,g,i):
                self.assertEqual((g,i),(h//5,d))
                self.assertIn(k,range(2016,2112) if c else range(64))
                return 0
            z=x['point'](r,h,d,fetch,value,0)
            self.assertEqual(len(z['slabs']),2+c)
            self.assertEqual(z['normalization']['reciprocal'],z['normalization']['reciprocal_rne'])
            with self.assertRaises(ValueError):x['point'](r,h,d,fetch,value,1)
if __name__=='__main__':unittest.main()
