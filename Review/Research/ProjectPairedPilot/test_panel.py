"""Read back synthetic two-writer successes and failures from the sealed files."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

D=Path(__file__).resolve().parent
F=runpy.run_path(str(D/"test_study.py"))
S=runpy.run_path(str(D/"panel.py"))
B=runpy.run_path(str(D.parent/"ProjectOutcomes/catalog.py"))
R=runpy.run_path(str(D.parent/"ProjectOutcomes/report.py"))


class Read(unittest.TestCase):
    def setUp(self):
        self.q=q=F["Pilot"]()
        self.addCleanup(q.doCleanups)
        q.setUp()

    def confirm(self,n,why=None):
        q=self.q
        for i in range(n):
            q.emit(i)
        if why:
            q.emit(n,why)
        report=q.export()
        data=q.out/"sealed"
        read=lambda p,s,b:S["close"](data,p,s,b)
        stop=n!=10
        self.assertEqual(report,read(q.pin,report["stamp"],stop))
        for a in ((q.pin,report["stamp"],not stop),(q.pin,"f"*64,stop),("b"*64,report["stamp"],stop)):
            with self.assertRaises(ValueError):
                read(*a)
        self.assertEqual(B["entries"](data,"paired-pilot"),{f.name:f.read_bytes() for f in data.iterdir()})
        summary=S["summarize"](report)
        self.assertEqual(summary,B["derived"]("paired-pilot",report))
        html=S["render"]("sample-01",report,R["link"],R["table"])
        self.assertNotIn(q.pin,html)
        self.assertNotIn("token_ids",html)
        self.assertFalse(summary["service_eligible"])
        return report,summary,html

    def test_matched(self):
        d,r,page=self.confirm(10)
        self.assertIn("Both orders",page)
        self.assertIn("Withheld",page)
        self.assertEqual((r["control_ids"],r["tentative_ids"],r["delivered_extra_ids"],r["drained_commands"]),
                         (440,452,12,10))
        for fn in (lambda a:a["runs"][8].update(received_mask=3),lambda a:a.update(matched_control_ids=439),
                   lambda a:a["runs"][3].update(seeds=[17,23]),lambda a:a.update(dispatch=True),
                   lambda a:a["runs"][6].update(final=a["runs"][0]["final"]),
                   lambda a:a["runs"][4].update(command_count=1),lambda a:a.update(sampled_peak_bytes=0)):
            v=deepcopy(d)
            fn(v)
            with self.assertRaises(ValueError):
                S["summarize"](v)

    def test_abort(self):
        _,r,page=self.confirm(3,"native drain quarantined")
        self.assertEqual((r["attempted"],r["verified"],r["unattempted"]),(4,3,6))
        self.assertEqual((r["control_ids"],r["tentative_ids"]),(132,138))
        self.assertIn("native drain quarantined",page)
        self.assertNotIn("Both orders",page)

    def test_marker_only(self):
        _,r,page=self.confirm(0,"open")
        self.assertEqual(r["failed"],[{"index":0,"reason":"interrupted"}])
        self.assertEqual(r["delivered_extra_ids"],0)
        self.assertIsNone(r["sampled_peak_bytes"])
        self.assertIn("0/10 verified",page)

    def test_unknown_files(self):
        self.q.emit(0)
        p=self.q.root
        for k in ("10.started","01.pending","01.stderr","01.result.json"):
            (p/k).write_text("{}")
            with self.assertRaises(ValueError):
                B["entries"](p,"paired-pilot")
            (p/k).unlink()


if __name__=="__main__":
    unittest.main()
