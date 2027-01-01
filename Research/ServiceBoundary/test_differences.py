from io import BytesIO
from pathlib import Path
from hashlib import sha256
import runpy
import struct
import unittest

D = runpy.run_path(str(Path(__file__).resolve().with_name('differences.py')))


class Checks(unittest.TestCase):
    def test_tally(self):
        a = bytes(65536)+struct.pack('<HHHH',0,0x3f80,0x3f80,0x3f81)
        b = bytes(65536)+struct.pack('<HHHH',0x8000,0x3f80,0x3f82,0x3f82)
        r = D['tally'](BytesIO(a),BytesIO(b),len(a))
        self.assertEqual(r,dict(words=32772,unequal=3,sign_bit_different=1,one_step_same_sign=1,
                                largest_absolute_delta=0.015625,first=32768))

    def test_torn(self):
        for b in (b'X',b'\x80\x7f',b'\xc0\xff'):
            self.assertRaises(ValueError,D['tally'],BytesIO(bytes(2)),BytesIO(b),2)

    def test_identity(self):
        h = sha256(b'abc').hexdigest()
        D['identity'](BytesIO(b'abc'),3,h)
        for value in (b'ab',b'abx',b'abcd'):
            self.assertRaises(ValueError,D['identity'],BytesIO(value),3,h)

    def test_numerator(self):
        for p in (0.,0.125,0.25,0.5,1.):
            self.assertEqual(D['clear_low_bits'](p),p)
        p = 0.5 + 3*2**-13
        self.assertEqual(D['clear_low_bits'](p),0.5)
        self.assertNotEqual(struct.unpack('<e',struct.pack('<e',p))[0],0.5)
        for p in (-1.,1.1,float('nan')):
            self.assertRaises(ValueError,D['clear_low_bits'],p)
