"""Arrival ordering, full comparison coverage and rejection tests. No model needed."""
import runpy
from pathlib import Path
import unittest

D = runpy.run_path(str(Path(__file__).resolve().with_name("prefix.py")))
V,P = D["V"],D["Prefix"]


def scenario(profile):
    jobs,arms = P.schedule(32704,profile)
    rows = []
    for cmd,arm in zip(jobs,arms):
        b = (95 if arm=="resident" else 100)*10**6
        rows.append(dict(command=cmd,arm=arm,mode=cmd[2],value=int(cmd[3]),native_resumed=True,phase="decode",
               on_time_service=True,a_ns=1000*10**6,b_ns=b,visible_ns=b+5,completion_ns=b+7,
               enqueued_ns=b+1000*10**6,predicted_ns=b-1,queue_ns=1,finish_ns=b+1500*10**6,
               intended_ns=220*10**6,words=V["WORDS"] if arm=="audit" else [0]*3,
               tokens=56,jobs=3,exact=2,ticket_correct=True,missed_polls=0,swapouts=0,
               sampled_peak_bytes=11<<30,peak_mlx_bytes=9<<30,sampled_below_12_gib=True,all_visible=True))
    return rows,dict(profile=profile,n=32704)


class Paired(unittest.TestCase):
    def test_audit(self):
        rows,p=scenario("audit")
        out=P.outcome(rows,p)
        self.assertTrue(out["screen_allowed"])
        self.assertFalse(out["advance"])
        self.assertEqual(out["matched_words"],3020000256)
        rows[0]["words"]=[0]*3
        with self.assertRaises(ValueError):
            P.outcome(rows,p)

    def test_order(self):
        rows,p=scenario("screen")
        result=P.outcome(rows,p)
        self.assertEqual(result["b"]["wins"],6)
        self.assertAlmostEqual(result["b"]["saved_pct"],5)
        self.assertTrue(result["advance"])
        self.assertFalse(P.outcome(rows[:-1],p)["advance"])
        with self.assertRaises(ValueError):
            P.outcome(rows[::-1],p)
        with self.assertRaises(ValueError):
            P.outcome([dict(rows[0],words=V["WORDS"])]+rows[1:],p)
        for bad in (dict(native_resumed=False),dict(phase="prefill"),dict(on_time_service=False),
                    dict(a_ns=2000*10**6),dict(intended_ns=800*10**6),dict(finish_ns=10**10),
                    dict(b_ns=500*10**6),dict(visible_ns=900*10**6),dict(missed_polls=1),
                    dict(swapouts=1),dict(ticket_correct=False),dict(sampled_below_12_gib=False)):
            sample=[dict(rows[0],**bad)]+rows[1:]
            self.assertFalse(P.outcome(sample,p)["advance"])

    def test_isolation(self):
        self.assertEqual(P.options("stock"),{})
        with self.assertRaises(ValueError):
            P.schedule(8192,"screen")
        with self.assertRaises(ValueError):
            P.schedule(32704,"fast")
        self.assertEqual(P.files()["verifier"],D["VENDOR"])


if __name__=="__main__":
    unittest.main()
