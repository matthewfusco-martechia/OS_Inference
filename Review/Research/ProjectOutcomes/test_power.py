"""Simulate power loss and sleep without accessing the device or running a process."""
from pathlib import Path
import runpy
import subprocess
import unittest
import tempfile

P=runpy.run_path(str(Path(__file__).resolve().with_name("kernel_power.py")))


class Fake:
    def __init__(self,*states):
        self.states=iter(states)

    def wait(self,timeout):
        assert timeout==P["PERIOD"]
        status=next(self.states)
        if status is None:
            raise subprocess.TimeoutExpired("test",timeout)
        return status


class Power(unittest.TestCase):
    def test_pass(self):
        self.assertEqual(P["collect"](Fake(None,0),lambda:True,iter([0,8,12]).__next__),2)

    def test_failure(self):
        for power,clock,status in ((False,[0,8],None),(False,[0,2],0),(True,[0,1],1),
                                   (True,[0,120],None),(True,[6,5],0)):
            with self.assertRaises(RuntimeError):
                P["collect"](Fake(status),lambda:power,iter(clock).__next__)

    def test_aligned_guard(self):
        src=Path(__file__).resolve().parents[1]/"ProjectStockMac"
        valid=runpy.run_path(str(src/"controlled.py"))["validate"]
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp)
            files=base/"scripts/project"
            files.mkdir(parents=True)
            for name in ("milestone.py","milestone_capture.py"):
                (files/name).write_bytes((src/name).read_bytes())
            valid(base,base)
            for name in ("processes.jsonl","results.json"):
                (base/name).touch()
                with self.assertRaisesRegex(ValueError,"previous"):
                    valid(base,base)
                (base/name).unlink()
            (files/"milestone.py").write_bytes(b"test")
            with self.assertRaisesRegex(ValueError,"Different"):
                valid(base,base)

    def test_comparison_exit(self):
        with self.assertRaisesRegex(RuntimeError,"Standard aligned comparison exited with status 1"):
            P["collect"](Fake(1),lambda:True,iter([0,2]).__next__,label="Standard aligned comparison")

    def test_limit(self):
        with self.assertRaisesRegex(RuntimeError,"90-minute"):
            P["collect"](Fake(*([None]*700)),lambda:True,iter(range(0,5800,8)).__next__)


if __name__=="__main__":
    unittest.main()
