import sys
from pathlib import Path
import struct
from hashlib import sha256
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import order


class Test(unittest.TestCase):
    def test_discriminator(self):
        x,b,result = order.fixture()
        a = [struct.unpack("<f",struct.pack("<I",v<<16))[0] for v in x[:4]]
        self.assertEqual(a,[2**26,1,-2**26,1])
        self.assertEqual(b[0],0x3f80)
        control,other = (bytes.fromhex(result["sample"][k]) for k in ("metal","sme"))
        self.assertEqual(control[:4],bytes(4))
        self.assertEqual(sum(u!=v for u,v in zip(struct.iter_unpack("<I",control),
                                                  struct.iter_unpack("<I",other),strict=True)),448)
        self.assertNotEqual(sha256(other).hexdigest(),result["metal"][0])
        self.assertNotEqual(sha256(bytes.fromhex("00000080")+control[4:]).hexdigest(),result["metal"][0])
        self.assertNotEqual(*result["metal"])

    def test_tiles(self):
        _,_,result = order.fixture()
        block = bytes.fromhex(result["sample"]["metal"])
        plane = b"".join(block[i:i+128]*2 for i in range(0,2048,128))*8
        for r in range(0,128,16):
            for c in (0,32):
                tile = b"".join(plane[i:i+128] for i in (4*((r+j)*64+c) for j in range(16)))
                self.assertEqual(tile,block)

    def test_host(self):
        host = order.generate()
        self.assertEqual(sha256(host.encode()).hexdigest(),
                         "c808497644be333e661404afafd55db67ac1c9dc9cc837fc416dc2e7034be09c")
        self.assertIn("{0,1,2,3,6,7,8,5,4}",host)
        self.assertIn("if (!ref.accept(bytes+pad)) return 14",host)
        self.assertIn("hashes[p!=0]",host)
        self.assertNotIn("kernel void",host)


if __name__=="__main__":
    unittest.main()
