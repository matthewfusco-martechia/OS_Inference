"""CPU-only checks with an independent byte reader and fixed-point controls."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import struct
import unittest

HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE/"cases.py"))
ORDER = [("layout",1), ("carry",3), ("cancel_a",2), ("cancel_b",2),
         ("ties",3), ("mixed_tail",3), ("qk",8), ("projection",320), ("down",1088)]
SHA = "62ea2af76d4ed817ad19fb5964f63e53d39c79407cee9f623c347a0b7f615ab4"


def lane(data,p,index,b=False):
    start = p*1536 + (512 if b else 0) + 32*index
    return [struct.unpack("<f",b"\0\0"+data[j:j+2])[0] for j in range(start,start+32,2)]


def fixed(data):
    # Integers in units of 2^-10 for both inputs and 2^-20 for the dot products.
    accum = [0]*512
    for p in range(len(data)//1536):
        for r in range(16):
            a = [x*1024 for x in lane(data,p,r)]
            for c in range(32):
                b = [x*1024 for x in lane(data,p,c,True)]
                assert all(x.is_integer() for x in a+b)
                accum[32*r+c] += sum(int(x)*int(y) for x,y in zip(a,b))
        yield struct.pack("<512f",*(x/1048576 for x in accum))


def rne(x):
    return struct.unpack("<f",struct.pack("<f",x))[0]


def paths(data,r,c):
    # Models for constructing discriminators only. Neither is an assumed instruction set.
    x = y = 0.
    scalar,paired = [],[]
    for p in range(len(data)//1536):
        products = [u*v for u,v in zip(lane(data,p,r),lane(data,p,c,True))]
        for z in products:
            x = rne(x+z)
        for i in range(0,16,2):
            y = rne(y+rne(products[i]+products[i+1]))
        scalar.append(x)
        paired.append(y)
    return scalar,paired


class TestCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = dict(M["cases"]())

    def test_pin_order_and_shapes(self):
        payload = (HERE/"summary.json").read_bytes()
        self.assertEqual(sha256(payload).hexdigest(),SHA)
        self.assertEqual(json.loads(payload),M["summary"]())
        items = M["cases"]()
        self.assertEqual([(name,len(data)) for name,data in items],[(n,p*1536) for n,p in ORDER])
        self.assertEqual(sum(len(data) for _,data in items),2196480)
        rows = json.loads(payload)["rows"]
        self.assertEqual(len(rows),len(ORDER))
        for row,(name,p) in zip(rows,ORDER):
            data = self.data[name]
            answer = M["oracle"](name)
            self.assertEqual(answer is None,name not in ("layout","carry"))
            self.assertEqual(row,dict(name=name,k=p*16,panels=p,input_bytes=p*1536,
                prefix_bytes=p*2048,sha256=sha256(data).hexdigest(),
                oracle_sha256=sha256(answer).hexdigest() if answer is not None else None))
            self.assertIs(type(data),bytes)
        items.clear()
        self.assertEqual(len(M["cases"]()),9)

    def test_exact_controls(self):
        for name in ("layout","carry"):
            expected = b"".join(fixed(self.data[name]))
            self.assertEqual(expected,M["oracle"](name))
            self.assertTrue(M["verify"](name,expected,expected)["passed"])
        layout = struct.unpack("<512f",M["oracle"]("layout"))
        self.assertEqual(len({abs(x) for x in layout}),512)

    def test_power_witness_on_either_side_and_across_boundary(self):
        a,b = self.data["cancel_a"],self.data["cancel_b"]
        for p in range(2):
            for i in range(16):
                self.assertEqual(lane(a,p,i),lane(b,p,i,True))
                self.assertEqual(lane(b,p,i),lane(a,p,i,True))
        for data,r,c in ((a,1,0),(b,0,1)):
            self.assertEqual(paths(data,0,0),([1,1],[0,0]))
            self.assertEqual(paths(data,r,c),([2**26,1],[2**26,0]))
        self.assertEqual(lane(a,0,0)[:4],[2**26,1,-2**26,1])

    def test_halfway_even_odd_and_neighbors(self):
        data = self.data["ties"]
        ulp = 2**-23
        self.assertEqual(paths(data,0,0),([1,1,0],[1,1+ulp,ulp]))
        self.assertEqual(paths(data,1,0)[0], [1+ulp,1+2*ulp,2*ulp])
        self.assertEqual(paths(data,2,0)[0][-1],2*ulp)
        self.assertEqual(paths(data,4,0)[0][-1],0)
        self.assertEqual(paths(data,0,1),([-1,-1,0],[-1,-1-ulp,-ulp]))

    def test_finite_and_padding(self):
        for data in self.data.values():
            self.assertFalse(any((word&0x7f80)==0x7f80 or
                                 (word&0x7f80)==0 and word&127
                                 for word, in struct.iter_unpack("<H",data)))
        data = self.data["mixed_tail"]
        zeros = set()
        for p,(m,n,w) in enumerate(((16,32,16),(15,31,16),(11,17,13))):
            for i,word in enumerate(struct.unpack_from("<768H",data,p*1536)):
                j,k = divmod(i,16)
                active = k<w and (j<m or 16<=j<16+n)
                self.assertEqual(bool(word&32767),active)
                if not active:
                    zeros.add(word)
        self.assertEqual(zeros,{0,32768})

    def test_long_dyadic_weights(self):
        for name in ("projection","down"):
            data = self.data[name]
            for p in range(len(data)//1536):
                for c in range(32):
                    g = 17*c + 11*(p//4)
                    scale = (1+g%3)*2.0**(-7-g%4)
                    lo = -(6+g%4)
                    self.assertTrue(all((x/scale).is_integer() and lo<=x/scale<=lo+15
                                        for x in lane(data,p,c,True)))

    def test_prefix_and_signed_zero(self):
        expected = M["oracle"]("carry")
        altered = bytearray(expected)
        altered[0] ^= 1
        result = M["verify"]("carry",bytes(altered),bytes(altered))
        self.assertFalse(result["passed"])
        self.assertEqual(result["pair"]["different"],0)
        self.assertEqual(result["controls"]["right"]["first"]["panel"],0)
        altered[0] ^= 1
        altered[4099] ^= 128
        result = M["verify"]("carry",expected,bytes(altered))
        self.assertFalse(result["passed"])
        self.assertEqual(result["pair"],dict(different=1,first=dict(panel=2,row=0,column=0,
             k_consumed=48,left_bits="00000000",right_bits="80000000")))

    def test_diagnostic_and_fail_closed(self):
        data = bytes(4096)
        changed = bytearray(data)
        changed[2044] = changed[-4] = 1
        got = M["verify"]("cancel_a",data,bytes(changed))
        self.assertIsNone(got["controls"])
        self.assertFalse(got["passed"])
        self.assertEqual(got["pair"]["different"],2)
        self.assertEqual(got["pair"]["first"]["column"],31)
        self.assertEqual(got["pair"]["first"]["row"],15)
        self.assertRaises(ValueError,M["oracle"],"other")
        for invalid in [data[:-1],data+b" ",bytearray(data)] + [
                data[:-4]+struct.pack("<I",word) for word in (0x7f800000,0xff800000,0x7fc00000)]:
            for left,right in ((invalid,data),(data,invalid)):
                self.assertRaises(ValueError,M["verify"],"cancel_a",left,right)
        for invalid in (float("nan"),float("inf"),1+2**-8,1+2**-30):
            self.assertRaises(ValueError,M["bf"],invalid)


if __name__=="__main__":
    unittest.main()
