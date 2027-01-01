"""Local synthetic child actors only. No model, real input or benchmark process."""
from pathlib import Path
from unittest.mock import patch
import json
import os
import subprocess
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import owner as o


def child(action):
    name,seal = json.loads(sys.stdin.buffer.readline(2048))
    root = HERE/name
    if action=="revoke":
        o.withdraw(root,seal)
        return 0
    if action=="inspect":
        print(json.dumps(o.recover(root,seal)))
        return 0
    a = o.DummyOwner(root,seal)
    if action=="race":
        if sys.stdin.buffer.read(1)!=b"G":
            return 4
    try:
        a.claimOnce()
    except ValueError:
        return 3
    if action=="crash":
        def crash(call):
            os._exit(27)
        a._use=crash
        a.spendAndRead(0)
        return 5
    return 0


class Owner(unittest.TestCase):
    def setUp(self):
        cm=o.workspace()
        self.root,self.seal=cm.__enter__()
        self.addCleanup(cm.__exit__,None,None,None)
        self.a=o.DummyOwner(self.root,self.seal)
        self.header=o.wire([self.root.name,self.seal])

    def cmd(self,action):
        return [sys.executable,"-I","-B","-S",str(HERE/"test_owner.py"),action]

    def run_actor(self,action,expected=0):
        res=subprocess.run(self.cmd(action),cwd=self.root,timeout=4,input=self.header,
                           stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        self.assertEqual(res.returncode,expected,res.stderr)
        return res.stdout

    def audit(self):
        return o.recover(self.root,self.seal)

    def test_close(self):
        a=self.a
        a.claimOnce()
        a.requireCurrent()
        self.assertEqual(a.spendAndRead(0),b"B-0")
        self.assertEqual(a.spendAndRead(1),b"D-0")
        self.assertEqual(a.authenticatedControl6(),(6,a.grant["controlEvent"],a.grant["controlReport"]))
        a.dummyScoreStep()
        a.closeOnce()
        r=self.audit()
        self.assertTrue(r["local_close_recorded"])
        self.assertFalse(r["qualified"] or r["resumable"] or r["authorized"])
        self.assertEqual(json.loads(self.run_actor("inspect")),r)
        self.run_actor("claim",3)
        self.assertRaises(ValueError,a.closeOnce)

    def test_race(self):
        procs=[]
        try:
            for _ in range(2):
                p=subprocess.Popen(self.cmd("race"),cwd=self.root,stdin=subprocess.PIPE,
                                   stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                procs.append(p)
                p.stdin.write(self.header)
                p.stdin.flush()
            for p in procs:
                p.stdin.write(b"G")
                p.stdin.close()
            self.assertEqual(sorted(p.wait(timeout=4) for p in procs),[0,3])
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
                    p.wait(timeout=2)
                p.stdin.close()
        self.assertEqual(self.audit()["steps"],list(o.ORDER[:2]))
        self.assertRaises(ValueError,self.a.claimOnce)

    def test_abrupt_restart(self):
        self.run_actor("crash",27)
        r=json.loads(self.run_actor("inspect"))
        self.assertEqual(r["steps"],list(o.ORDER[:3]))
        self.assertTrue(r["spent"])
        self.assertFalse(r["resumable"])
        self.run_actor("claim",3)
        self.assertRaises(ValueError,self.a.spendAndRead,0)

    def test_withdraw_inflight(self):
        a=self.a
        a.claimOnce()
        original=a._use
        def in_flight(call):
            self.assertEqual(self.audit()["steps"][-1],"take-receiver")
            value=original(call)
            self.run_actor("revoke")
            return value
        a._use=in_flight
        self.assertRaises(ValueError,a.spendAndRead,0)
        self.assertEqual(self.audit()["steps"][-2:],["take-receiver","withdraw"])
        self.assertRaises(ValueError,a.spendAndRead,1)
        self.run_actor("claim",3)

    def test_between_markers(self):
        a=self.a
        a.claimOnce()
        a.spendAndRead(0)
        self.run_actor("revoke")
        self.assertRaises(ValueError,a.requireCurrent)
        with patch.object(a,"_use") as use:
            self.assertRaises(ValueError,a.spendAndRead,1)
            use.assert_not_called()
        self.assertEqual(self.audit()["steps"][-1],"withdraw")

    def test_deadline(self):
        a=self.a
        a.claimOnce()
        with patch.object(o,"monotonic_ns",return_value=self.seal["deadline"]):
            self.assertRaises(ValueError,a.spendAndRead,0)
        self.assertEqual(self.audit()["steps"][-1],"abandon")
        self.run_actor("claim",3)

    def test_mismatched(self):
        for key,value in [("project","willow"),("epoch",10),("controlNumber",7),
                          ("controlEvent","7"*64),("controlReport","f"*64),("slot",1)]:
            a=o.DummyOwner(self.root,self.seal)
            a.grant[key]=a.source[key]=value
            self.assertRaises(ValueError,a.claimOnce)
        for key in ("receiver","donor"):
            a=o.DummyOwner(self.root,self.seal)
            a.grant[key]["session"]="chat"
            self.assertRaises(ValueError,a.claimOnce)
        self.assertFalse(self.audit()["spent"])
        self.a.claimOnce()
        self.assertRaises(ValueError,self.a.spendAndRead,False)
        self.assertEqual(self.audit()["steps"][-1],"abandon")

    def test_duplicate(self):
        a=self.a
        a.claimOnce()
        a.spendAndRead(0)
        self.assertRaises(ValueError,a.spendAndRead,0)
        self.assertRaises(ValueError,a.spendAndRead,1)
        self.run_actor("claim",3)

    def test_failed_sync(self):
        self.a.claimOnce()
        with patch.object(o.os,"fsync",side_effect=OSError),patch.object(self.a,"_use") as use:
            self.assertRaises(OSError,self.a.spendAndRead,0)
            use.assert_not_called()
        self.run_actor("claim",3)

    def test_integrity(self):
        self.a.claimOnce()
        p=self.root/o.FILE
        with p.open("ab") as f:
            f.write(b"{")
        self.assertRaises(ValueError,self.audit)
        self.run_actor("claim",3)
        p.rename(self.root/"prior")
        p.symlink_to("prior")
        self.assertRaises(OSError,self.audit)
        p.unlink()
        p.touch(mode=0o600)
        self.assertRaises(ValueError,self.audit)

    def test_epoch_drift_is_sticky(self):
        a=self.a
        a.claimOnce()
        a.source["epoch"]+=1
        self.assertRaises(ValueError,a.requireCurrent)
        a.source["epoch"]-=1
        self.assertRaises(ValueError,a.spendAndRead,0)
        self.assertEqual(self.audit()["steps"][-1],"abandon")

    def test_withdraw_at_close(self):
        a=self.a
        a.claimOnce()
        a.spendAndRead(0)
        a.spendAndRead(1)
        a.authenticatedControl6()
        a.dummyScoreStep()
        a._use=lambda call:self.run_actor("revoke")
        self.assertRaises(ValueError,a.closeOnce)
        r=self.audit()
        self.assertFalse(r["local_close_recorded"])
        self.assertEqual(r["steps"][-2:],["take-close","withdraw"])

    def test_abandon(self):
        self.a.claimOnce()
        self.a.abandon()
        self.run_actor("claim",3)
        self.assertEqual(self.audit()["steps"][-1],"abandon")


if __name__=="__main__":
    if sys.argv[1:] and sys.argv[1] in ("revoke","inspect","crash","claim","race"):
        sys.exit(child(sys.argv[1]))
    unittest.main()
