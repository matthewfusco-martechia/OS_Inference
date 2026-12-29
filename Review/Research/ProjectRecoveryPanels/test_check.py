"""Use only the two parent suites' portable artificial receipts and public controls."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import runpy
import unittest

HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE/"check.py"))
CURRENT, FIT = "current-row", "fit-trial"


def fixtures(kind, pin):
    path = HERE.parent/M["SOURCES"][kind][0]/"test_study.py"
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("Fixture changed")
    return runpy.run_path(str(path))


C = fixtures(CURRENT, "9419c2d04d74c39fb3420e97da84d869b17287131a600ce8e3f974052c50afba")
F = fixtures(FIT, "2c8eeb9fc78fa68680ac721fb871ff8dab933176505866fec6dc947fce3f9337")


def current(kind="recover", edit=None):
    d = C["Data"]()
    for i in range(3):
        d.add(i,kind,edit if i==2 else None)
    return d.replay()


def fit(n=12, last=None):
    with TemporaryDirectory(dir=HERE) as tmp:
        r = F["Replay"]()
        r.tmp = Path(tmp)
        r.root = r.tmp/"mock"
        r.root.mkdir()
        r.s = F["Synthetic"](F["parent"](r.tmp/"operand"))
        r.plan = r.s.plan(F["BINARY"])
        raw = F["encode"](r.plan)
        r.pin = r.previous = F["digest"](raw)
        F["write"](r.root/"plan.json",raw)
        r.through(n)
        if last:
            last(r,n)
        return r.replay(partial=True)


def validate(kind, doc):
    return M["validate"](kind,doc,doc["plan_sha256"],doc["evidence_sha256"],not doc["complete"])


def render(kind, doc, name="synthetic-01"):
    return M["view"](kind,name,doc,lambda n,t:f'<a href="{n}">{t}</a>',
                     lambda h,rows,c:c+"".join(h)+" ".join(" ".join(row) for row in rows))


class Panels(unittest.TestCase):
    def invalid(self, kind, doc, mutations):
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                d = deepcopy(doc)
                mutation(d)
                self.assertRaises(ValueError,validate,kind,d)

    def test_current(self):
        d = current()
        self.assertEqual(validate(CURRENT,d)["status"],"recovery")
        self.invalid(CURRENT,d,[
            lambda x:x.update(assisted=0),
            lambda x:x["cases"][0]["state"].update(prefill_sha256="3"*64),
            lambda x:x["cases"][1]["token_ids"].__setitem__(63,0),
            lambda x:x["cases"][1]["state"].update(checked_slots=0),
            lambda x:x["cases"][2]["state"].update(prior_sha256="6"*64),
            lambda x:x["cases"][2]["state"]["decision"]["selected"][0].update(score=500.0),
            lambda x:x["cases"][2]["result"].update(raw_delta=-1.0),
            lambda x:x["cases"][2]["result"].update(first_changed_attention=None),
            lambda x:x["cases"][2]["slots"]["Birch"].update(official=False),
            lambda x:x["cases"][2].update(visible_ids=48),
            lambda x:x["cases"][2].update(peak_bytes=12<<30)])
        for k in ("stop","no_effect","wrong"):
            r = current(k)
            self.assertEqual(validate(CURRENT,r)["status"],"scored_negative")
            self.assertIn("Scored",render(CURRENT,r))

    def test_control_drift_and_interrupt(self):
        d = C["Data"]()
        d.add(0,edit=lambda r,t:r["token_ids"].__setitem__(63,0))
        invalid = d.replay()
        self.assertEqual(validate(CURRENT,invalid)["status"],"invalid")
        self.assertIn("2 skipped",render(CURRENT,invalid))
        stopped = fit(0,lambda r,i:r.attempt(i))
        self.assertEqual(validate(FIT,stopped)["skipped"],11)
        self.assertIn("Interrupted",render(FIT,stopped))
        self.assertRaises(ValueError,validate,FIT,fit(2))

    def test_fit(self):
        d = fit()
        self.assertEqual(validate(FIT,d)["status"],"complete")
        self.assertIn("Dictionary",render(FIT,d))
        self.invalid(FIT,d,[
            lambda x:x["operand"].update(accepted_groups=30),
            lambda x:x["cases"][0].update(stop=151643),
            lambda x:x["cases"][2]["state"].update(changed_history=0),
            lambda x:x["cases"][2]["state"].update(metal_high=(8<<20)+1),
            lambda x:x["cases"][2]["quality"].update(prefix_preserved=False),
            lambda x:x["cases"][2]["comparison"]["prefill"].update(layer_zero=["KC"]),
            lambda x:x["cases"][3].update(index=4),
            lambda x:x["cases"][4]["state"].update(final_sha256="1"*64),
            lambda x:x["cases"][5]["callback_ns"].__setitem__(55,100),
            lambda x:x["cases"][5].update(max_gap_ns=1500000001),
            lambda x:x["cases"][8]["state"].update(first_difference=42),
            lambda x:x["strict_gate"]["verified"].pop(),
            lambda x:x["triplets"][1].update(accepted=False)])
        self.assertRaises(ValueError,M["validate"],FIT,d,d["plan_sha256"],"9"*64,False)
        self.assertRaises(ValueError,M["validate"],FIT,d,d["plan_sha256"],d["evidence_sha256"],True)
        self.assertRaises(ValueError,render,FIT,d,'x" onclick="bad')

    def test_retention_and_vocabulary(self):
        fail = fit(5,lambda r,i:r.emit(i,[15]+r.s.perfect("dictionary")[1:]))
        self.assertEqual(validate(FIT,fail)["status"],"scored_negative")
        self.assertIn("lost Maple",render(FIT,fail))
        failure = fit(2,lambda r,i:r.emit(i,[39]+r.s.perfect("sham")[1:]))
        self.assertIn("original grader",render(FIT,failure))
        self.assertEqual(validate(FIT,failure)["status"],"scored_negative")
        change = lambda row,t:row["token_ids"].__setitem__(63,16)
        post = fit(1,lambda r,i:r.emit(i,change=change))
        self.assertEqual(validate(FIT,post)["status"],"implementation_failure")
        self.assertIn("Changed control IDs",render(FIT,post))

    def test_failure_receipt(self):
        def failed(r,i):
            r.attempt(i)
            F["write"](r.root/f"{i:02}.failure.json",F["encode"](dict(phase="collect",code="resident")))
        d = fit(1,failed)
        self.assertEqual(validate(FIT,d)["status"],"resource_hold")
        self.assertIn("No score", render(FIT,d))
        self.invalid(FIT,d,[
            lambda x:x["cases"][1].update(failures=["<script>"]),
            lambda x:x["cases"][1].update(phase="interrupted"),
            lambda x:x["cases"][1].update(exact=True),
            lambda x:x.update(verdict="scored_negative")])

    def test_fit_failures(self):
        d = fit(2,lambda r,i:r.emit(i,r.s.anchors["sham"]["ids"]))
        self.assertEqual(validate(FIT,d)["status"],"scored_negative")
        self.assertIn("9 skipped",render(FIT,d))
        self.assertIn("6/8",render(FIT,d))
        self.invalid(FIT,d,[
            lambda x:x.update(pending=[]),
            lambda x:x["cases"][2].update(phase="implementation_failure"),
            lambda x:x["cases"][2].update(failures=["lost_field"]),
            lambda x:x["strict_gate"]["first_failure"].update(reason="prior replay failed"),
            lambda x:x["failures"].clear()])
        for verdict,edit in [
            ("resource_hold",lambda r,t:r.update(resident_bytes=12<<30)),
            ("implementation_failure",lambda r,t:F["change_plane"](r,"final",239))]:
            bad = fit(0,lambda r,i:r.emit(i,change=edit))
            self.assertEqual(validate(FIT,bad)["status"],verdict)
            self.assertIn("11 skipped",render(FIT,bad))


if __name__=="__main__":
    unittest.main()
