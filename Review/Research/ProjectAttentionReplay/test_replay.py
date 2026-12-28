"""CPU-only contract checks. No private vectors, model, Metal or device."""
from argparse import ArgumentParser
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
stage = runpy.run_path(str(HERE/"stage.py"))
engine = stage["ROOT"]
EXPECTED = "d334914f9f625f28d06cee270c5edf1e8b0719d9e9d97f5f2486691f4bf511b6"
DIMS = ((8192,6144,6144,2049),(32704,30660,30720,2045))
SIZES = (64,4,4,64,4,4)


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = stage["generate"](engine)
        cls.plan = json.loads(cls.files["manifest.json"])

    def test_pins_and_scope(self):
        self.assertEqual(stage["digest"](self.files["manifest.json"]),EXPECTED)
        self.assertEqual(set(self.files),{"manifest.json","cases.h","host.mm","decode.metal","build.sh"})
        self.assertEqual(self.plan["parent"],stage["ORIGINAL"])
        for name,pin in self.plan["staged"].items():
            self.assertEqual(stage["digest"](self.files[name]),pin)
        self.assertEqual(stage["digest"](self.files["decode.metal"]),stage["SOURCE"])
        self.assertEqual(self.plan["order"],[0,1,1,0]*4)
        self.assertEqual(self.plan["layer"],20)
        self.assertEqual(len(self.plan["cases"]),2)
        for case,(n,p,pitch,rows) in zip(self.plan["cases"],DIMS,strict=True):
            self.assertEqual((case["prompt"],case["sessions"],case["scenario"]),(n,4,"equal"))
            self.assertEqual((case["pitch"],case["prefix"],case["capacity"]),(pitch,p,2560))
            self.assertEqual(case["lengths"],[p+rows]*4)
            self.assertEqual(p+rows,n+1)
        for k in stage["PINS"]:
            with patch.dict(stage["PINS"],{k:"a"*64}),self.assertRaisesRegex(ValueError,"control"):
                stage["generate"](engine)

    def test_packed_input_plane_order(self):
        # Each source file omits head padding. Compute both six-plane
        # offsets and occupied destination intervals independently.
        for n,p,pitch,rows in DIMS:
            for active,stride,count in ((p,pitch,1),(rows,2560,4)):
                self.assertEqual(8*active*sum(SIZES),1152*active)
                for owner in range(count):
                    src=0
                    for plane,width in enumerate(SIZES):
                        for head in range(8):
                            expected=(sum(SIZES[:plane])*8+head*width)*active
                            self.assertEqual(src,expected)
                            begin=((owner*8+head)*stride)*width
                            end=begin+active*width
                            self.assertLessEqual(end,((owner*8+head+1)*stride)*width)
                            self.assertLessEqual(end,count*8*stride*width)
                            src+=active*width
                    self.assertEqual(src,1152*active)
            self.assertEqual(p+rows,n+1)
        self.assertEqual(4*40*128,20480)

    def test_private_partition_oracle(self):
        # Logical row references, independently from the packed data.
        # The final owner alone gets a distinct private marker. The seam
        # must preserve each partition's original modulo class at 32K.
        for n,p,_,rows in DIMS:
            a=256
            self.assertIn(p%a,(0,196))
            for block in range(a):
                shared = [base+i*a for base in range(block,p,4*a) for i in range(4) if base+i*a<p]
                first = block+((p-block+a-1)//a)*a
                for owner in range(4):
                    visits=[(None,r) for r in shared]+[(owner,t-p) for t in range(first,n+1,a)]
                    stock=[(None,t) if t<p else (owner,t-p) for t in range(block,n+1,a)]
                    self.assertEqual(stock,visits)
                    private=[idx for who,idx in visits if who is not None]
                    self.assertTrue(private and min(private)>=0 and max(private)<rows)
                    changed=[(who,idx) for who,idx in visits if who==3]
                    self.assertEqual(bool(changed),owner==3)
                    foreign=[(None,r) for r in shared]+[((owner+1)%4,r) for r in private]
                    self.assertNotEqual(stock,foreign)
                    if p%a:
                        restarted=[(None,r) for r in shared]+[(owner,r) for r in range(block,rows,a)]
                        self.assertNotEqual(stock,restarted)

    def test_static_host_contract(self):
        src=self.files["host.mm"].decode()
        for required in ("s.st_nlink==1","O_NOFOLLOW","(s.st_mode&07777)==0600","(s.st_mode&07777)==0700",
                         "count==14","NSJSONWritingSortedKeys","digests.count==14","!stockNative",
                         "actual.compare(expected)","expected.hash()==original","selectRoute(t,grants,p.gpu)==shared",
                         "attempt(0,false)","attempt(1,false)","p.gpu=='s'","checked==20 && oracles==6"):
            self.assertIn(required,src)
        self.assertNotIn("randomWord",src)
        self.assertNotIn("void fill(",src)
        self.assertNotIn("O_WRONLY",src)
        self.assertNotIn("O_RDWR",src)
        self.assertEqual(src.count("std::fwrite("),1)
        self.assertLess(src.index("Capture capture(argv[2]"),src.index("MTLCreateSystemDefaultDevice()"))
        self.assertLess(src.index("require(!stockNative"),src.index("for (unsigned m:order)"))
        self.assertLess(src.index("require(expected.hash()==original"),src.index("for (unsigned m:order)"))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,default=engine)
    engine=p.parse_args().engine
    unittest.main(argv=["replay"],verbosity=2)
