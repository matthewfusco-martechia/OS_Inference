"""The device lane is simulated. No command, device, weights or tokenizer are used."""
from hashlib import sha256
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

STEP=runpy.run_path(str(Path(__file__).resolve().parents[2]/"scripts/project/pair_step.py"))["step"]


class Once(unittest.TestCase):
    def setUp(self):
        f=TemporaryDirectory()
        self.addCleanup(f.cleanup)
        self.d=Path(f.name)
        raw=b'{"study":"warm","commands":[[],[]]}'
        (self.d/"plan.json").write_bytes(raw)
        self.pin=sha256(raw).hexdigest()
        self.args=["warm",f.name,self.pin,"0","R","P","F"]
        self.env=dict(LOCK="gate",PYTHON="py",TOKENIZER="t",OSCILLA_MODEL_DIR="m")
        self.seen=[]

    def done(self,i):
        self.seen.append(i)
        for ext in ("started","stderr","json"):
            with (self.d/f"{i:02}.{ext}").open("xb") as f:
                f.write((self.pin+"\n").encode() if ext=="started" else b"{}")

    def mock(self,command):
        self.assertEqual(command[:2],["/bin/bash","gate"])
        if command[2]=="/bin/bash":
            for i in range(self.pre):
                self.done(i)
            return 0 if self.pre==2 else 69
        self.assertEqual(command[-2],"--index")
        self.done(int(command[-1]))
        return 0

    def runpair(self,n):
        self.pre=n
        self.assertEqual(STEP(self.args,self.env,self.mock),0)
        self.assertEqual(self.seen,[0,1])
        with self.assertRaises(ValueError):
            STEP(self.args,self.env,self.mock)

    def test_both(self):
        self.runpair(2)

    def test_refusal_before_pair(self):
        self.runpair(0)

    def test_refusal_between_arms(self):
        self.runpair(1)

    def test_resume(self):
        self.done(0)
        self.runpair(2)

    def test_never_retry(self):
        for ext in ("pending","started","stderr"):
            path=self.d/("00."+ext)
            def refuse(cmd):
                path.touch()
                return 69
            with self.assertRaises(ValueError):
                STEP(self.args,self.env,refuse)
            path.unlink()
        self.assertEqual(STEP(self.args,self.env,lambda cmd: 8),8)
        self.assertEqual(self.seen,[])

    def test_wrong_trial(self):
        for k,v in ((2,"0"*64),(0,"packed"),(3,"1"),(3,"2")):
            args=self.args[:]
            args[k]=v
            with self.assertRaises(ValueError):
                STEP(args,self.env,self.mock)


if __name__=="__main__":
    unittest.main()
