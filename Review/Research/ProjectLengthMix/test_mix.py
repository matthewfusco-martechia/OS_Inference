"""Small independent checks for shape compatibility and admission accounting."""
from pathlib import Path
import runpy
import unittest

source = runpy.run_path(str(Path(__file__).with_name("mix.py")))
geometry,common,costs = (source[k] for k in ("geometry","common","costs"))


class Geometry(unittest.TestCase):
    def test_exhaustive_width(self):
        for n in range(2049,131073):
            width,lo,hi = geometry(n)
            chunks = (n-1+2047)//2048
            self.assertEqual(width,(n-1+chunks-1)//chunks)
            self.assertTrue(lo<=n<=hi and hi-lo<chunks)

    def test_boundary(self):
        for n,w,lo in [(8192,2048,8190),(32704,2044,32690)]:
            self.assertEqual(geometry(n),(w,lo,n+1))
            self.assertNotEqual(geometry(n+2)[0],w)
            self.assertNotEqual(geometry(lo-1)[0],w)
            self.assertEqual(geometry(n+1)[0],w)

    def test_only_approved(self):
        x = [1]*32704
        self.assertEqual(common(x,x,0),0)
        self.assertEqual(common(x,x,30659),28616)
        self.assertEqual(common(x,x+[1],30660),30660)
        self.assertEqual(common(x,x+[1,1],30660),0)
        self.assertEqual(common(x,x,32704),30660)

    def test_first_change(self):
        x = [3]*8192
        for i,allowed in [(0,0),(2047,0),(2048,2048),(4095,2048),(6144,6144)]:
            other = x[:]
            other[i] += 1
            self.assertEqual(common(x,other,6144),allowed)

    def test_slots(self):
        mib = 1 << 20
        _,two,replace = costs(32704,32704,30660,30660)
        self.assertEqual((two/mib,replace/mib),(1710,1822.5))
        _,two,replace = costs(32704,32768,30660,0)
        self.assertEqual(two/mib,3060)
        self.assertGreater(replace,2560*mib)
        self.assertLess(costs(8192,8256,6144,0)[2],2560*mib)

    def test_invalid(self):
        for n in [False,1,2048,32704.1,131073]:
            with self.assertRaises(ValueError):
                geometry(n)
        y = [1]*8192
        for cap in (8193,-1):
            with self.assertRaises(ValueError):
                common(y,y,cap)


if __name__=="__main__":
    unittest.main()
