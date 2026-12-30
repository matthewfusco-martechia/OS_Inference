import sys
from pathlib import Path
from hashlib import sha256
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from source import source


class Test(unittest.TestCase):
    def test_source(self):
        text=source()
        self.assertEqual(sha256(text.encode()).hexdigest(),
                         "bd3423cebf1c3a45022fcdeceadb6bf263f59738d074ff46cc2a26882b3e9a24")
        self.assertEqual(text.count("op.run("),2)
        self.assertLess(text.rindex("op.run("),text.index("prefixes["))
        host=Path(__file__).with_name("check.mm").read_text()
        self.assertLess(host.index("getchar()!='G'"),host.index("MTLCreateSystemDefaultDevice"))
        self.assertGreater(host.index("getchar()!='E'"),host.index("waitUntilCompleted"))

    def test_exact(self):
        ties=negative=positive=0
        for n in range(64):
            w=[]
            for k in range(128):
                g=n*2+k//64
                q=(n*3+(k%16 if k<32 else k)*7+k//32*5+n*(k%16))%16
                raw=q*(129+g%7)+(-8+g%3)*128
                step=1<<max(0,abs(raw).bit_length()-8)
                ties+=step>1 and abs(raw)%step==step//2
                w.append(round(raw/step)*step)
            for m in range(123):
                total=0
                for k,v in enumerate(w):
                    a=(m*7+(k%16 if k<32 else k)*11+m*(k%16))%15-7
                    total+=(-a if 16<=k<32 else a)*v
                    if k==31:
                        self.assertEqual(total,0)
                positive+=total>0
                negative+=total<0
        self.assertTrue(ties and negative and positive)
        self.assertLess(128*7*2048,2**24)

if __name__=="__main__":
    unittest.main()
