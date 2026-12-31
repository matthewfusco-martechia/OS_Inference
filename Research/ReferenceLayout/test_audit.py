"""Negative controls use only changed in-memory strings and data."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import audit as a

class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        q,cls.gen,cls.capture,cls.host=a.sources()
        cls.raw=q['original_tile']()

    def test_result(self):
        r=a.audit()
        self.assertEqual((r['input_words'],r['local_outputs'],r['prefix_words'],r['prefix_bytes']),
                         (768,512,20971520,83886080))
        self.assertEqual(r['first_destination'],[0,0,0])
        self.assertEqual(r['first_dot_input_lanes'],[0,1,8,9])
        self.assertIsNone(r['historical_full_word'])
        self.assertFalse(r['device_evidence'] or r['timing_eligible'])

    def test_host(self):
        for before,after in [('guard+arg.offset','arg.offset'),('len*4','len*2'),
                             ('M,S,k,1','M,n,k,1'),('off*2','off'),('5?5:6','5?6:5')]:
            with self.subTest(before=before),self.assertRaises(ValueError):
                a.host_contract(self.host.replace(before,after))

    def test_input(self):
        for i in (0,510,512,1024,1535):
            damaged=bytearray(self.raw)
            damaged[i]^=1
            with self.assertRaisesRegex(ValueError,'BF16 staging'):
                a.compare(self.gen,self.capture,damaged)

    def test_addresses(self):
        for before,after in [('(r+index/16)*K','(r+index/16)*16'),
            ('c+16+index/16','c+index/16'),('dest+16','dest+15'),('index%16','index%8'),
            ('lane >> 2','lane >> 1'),('metal::true_type{}','metal::false_type{}')]:
            with self.subTest(before=before),self.assertRaises(ValueError):
                a.compare(self.gen.replace(before,after),self.capture,self.raw)

    def test_panel_zero_alone_is_insufficient(self):
        for before,after in [('j*M*N','j*N'),('16*j','8*j'),('tile.y*16','tile.y*8'),('K/16','K/32')]:
            with self.subTest(before=before),self.assertRaisesRegex(ValueError,'affine layout'):
                a.compare(self.gen.replace(before,after),self.capture,self.raw)

    def test_packed_source(self):
        for before,after in [('index+256u','index+255u'),('a + 256u','a + 128u'),('out+16u','out+8u')]:
            with self.subTest(before=before),self.assertRaises(ValueError):
                a.compare(self.gen,self.capture.replace(before,after),self.raw)

    def test_restricted_expressions(self):
        with self.assertRaises(ValueError):a.expr('fn(0)')
        with self.assertRaises(ValueError):a.expr('4294967295u+1')({})

if __name__=='__main__':unittest.main()
