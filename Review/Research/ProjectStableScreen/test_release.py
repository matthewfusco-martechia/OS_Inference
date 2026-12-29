"""No device. Intercept ownership, clocks, counter and exec for the 8K stability gate."""
from hashlib import sha256
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

R=runpy.run_path(str(Path(__file__).with_name("release.py")))
G=R["preflight"].__globals__


class Gate(unittest.TestCase):
    def setUp(self):
        slot=TemporaryDirectory()
        self.addCleanup(slot.cleanup)
        root=Path(slot.name).resolve()
        self.d=root/"bg-8192-02"
        self.d.mkdir()
        self.pin=sha256(b"proof").hexdigest()
        (self.d/"plan.json").write_bytes(b"proof")
        self.d.with_suffix(".pin").write_bytes((self.pin+"\n").encode())
        self.ticks=0
        self.keeper=Mock()
        self.log=Mock()
        self.p=patch.dict(G,BASE=root,CONTROL=self.pin,held=self.keeper,note=self.log)
        self.p.start()
        self.addCleanup(self.p.stop)

    def verify(self,values,hook=None):
        def tick(n):
            self.ticks+=n*10**9
            if hook:
                hook()
        clock=Mock(monotonic_ns=lambda:self.ticks,time_ns=lambda:self.ticks,sleep=tick)
        with patch.dict(G,time=clock,swaps=Mock(side_effect=values)):
            return R["preflight"](self.d,self.pin)

    def test_steady(self):
        self.assertEqual(self.verify([7]*14).name,"study.py")
        self.assertEqual(self.keeper.call_count,2)
        self.log.assert_called_once_with(self.d,[0,-1,7,7,12*10**9,0])

    def test_drift_in_window(self):
        self.assertIsNone(self.verify([6,6,7,7]))
        self.assertEqual(self.log.call_args.args[1][-1],97)

    def test_drift_after_window(self):
        self.assertIsNone(self.verify([6]*13+[7]))

    def test_never_resume_started(self):
        with self.assertRaises(ValueError):
            self.verify([7]*14,lambda:(self.d/"started").touch())
        with self.assertRaises(ValueError):
            R["ready"](self.d,self.pin)

    def test_plan_drift_and_counter_reset(self):
        with self.assertRaises(ValueError):
            self.verify([6,5])
        with self.assertRaises(ValueError):
            R["ready"](self.d,"0"*64)

    def test_private_chat_routes_use_the_other_collector(self):
        for profile in ("decode","layer","cancel-chat","cancel-agent"):
            new=self.d.with_name("retain-"+profile+"-8192-01")
            self.d.rename(new)
            self.d.with_suffix(".pin").rename(new.with_suffix(".pin"))
            self.d=new
            self.assertEqual(R["ready"](new,self.pin).parent.name,"ProjectRetainedCheck")


if __name__=="__main__":
    unittest.main()
