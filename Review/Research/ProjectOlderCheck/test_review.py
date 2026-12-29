"""Independent recovery review, including stopped value and skipped attempts."""
from copy import deepcopy
from pathlib import Path
import json
import runpy
import unittest

HERE=Path(__file__).resolve().parent
A=runpy.run_path(str(HERE/"review.py"))
F=runpy.run_path(str(HERE.parent/"ProjectOlderValues/test_study.py"))
B=runpy.run_path(str(HERE.parent/"ProjectOutcomes/catalog.py"))
view=runpy.run_path(str(HERE.parent/"ProjectOutcomes/report.py"))["older_keys"]


class Readback(unittest.TestCase):
    def setUp(self):
        q=self.q=F["Suite"]()
        self.addCleanup(q.doCleanups)
        q.setUp()
        d,p,e=self.old=q.predecessor()
        self.parent=json.loads((d/"plan.json").read_bytes())
        self.prev=q.base.study.replay(d,p,e)
        self.c=q.child(self.old)

    def score(self,bad=False):
        c=self.c
        for i in range(3):
            c.add(i,c.study.anchor if bad else None)
        doc=c.study.seal(c.root,c.pin,self.q.root/"export")
        self.assertEqual(10,len(B["entries"](c.root,"older-values")))
        self.args=(c.pin,doc["evidence_sha256"],bad,B["older_check"])
        self.assertEqual(A["validate"](c.plan,doc,*self.args),doc)
        return doc

    def test_chain(self):
        f=lambda plan:A["link"](self.parent,self.prev,plan)
        self.assertEqual(f(self.c.plan),self.c.plan["older"])
        for change in (lambda p:p["older"].update(cut="f"*64),
                       lambda p:p.update(plane="key"),lambda p:p.update(parent_evidence="a"*64),
                       lambda p:p["registered_cli"].update(k32=p["older"]["binary"]),
                       lambda p:p["older"].update(samples=list(reversed(p["older"]["samples"])))):
            plan=deepcopy(self.c.plan)
            change(plan)
            with self.assertRaises(ValueError):
                f(plan)

    def test_success(self):
        d=self.score()
        html=view("sample-01",d,True)
        for s in ("Older prompt values","6/8","8/8","Sham recovered","382.5 MiB of values"):
            self.assertIn(s,html)
        for mutate in (lambda r:r.update(parent_disposition="hold"),
                       lambda r:r.update(disposition="scored_negative"),
                       lambda r:r["cases"][0].update(plane="key"),
                       lambda r:r["cases"][1].update(tag=True),
                       lambda r:r["cases"][1]["state"].update(inputs_sha256=r["older"]["inputs"]),
                       lambda r:r["older"].update(cut="e"*64),
                       lambda r:r["cases"][2]["state"].update(samples_sha256=r["older"]["samples"][0])):
            other=deepcopy(d)
            mutate(other)
            with self.assertRaises(ValueError):
                A["validate"](self.c.plan,other,*self.args)

    def test_scored_negative(self):
        d=self.score(True)
        self.assertEqual("scored_negative",d["disposition"])
        self.assertIn("Stopped at first failed check",view("sample-01",d,True))
        with self.assertRaises(ValueError):
            A["validate"](self.c.plan,d,self.c.pin,d["evidence_sha256"],False,B["older_check"])

    def test_interrupted_no_score(self):
        c=self.c
        c.add(0)
        (c.root/"01.attempt.json").write_bytes(A["encode"](
            dict(index=1,plan=c.pin,previous=c.previous)))
        d=c.study.replay(c.root,c.pin,partial=True)
        A["validate"](c.plan,d,c.pin,d["evidence_sha256"],True,B["older_check"])
        self.assertEqual([2],d["pending"])
        self.assertIn("2 of 3",view("sample-01",d,True))


if __name__=="__main__":
    unittest.main()
