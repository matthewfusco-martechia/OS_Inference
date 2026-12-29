"""Public controls plus disposable synthetic data, no device or compiler."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
A = runpy.run_path(str(HERE/"check.py"))
S = A["controls"]()[0]
T = S["source"]("ProjectOrderRobustness/test_study.py",
                "38030523d2f6693a94f08baf97b21f647bb0137f94126075fa9bfc97478766a2")
K = "order-robustness"


def example(n=8,tail=None):
    t = T["Tests"]()
    try:
        t.setUp()
        t.through(n)
        if tail:
            tail(t,n)
        return t.replay(partial=True)
    finally:
        t.doCleanups()


def inspect(d):
    return A["validate"](K,d,d["plan_sha256"],d["evidence_sha256"],not d["complete"])


def render(d,name="scale-01"):
    return A["view"](K,name,d,lambda path,label:f'<a href="{path}">{label}</a>',
           lambda headers,rows,caption:caption+" "+" ".join(headers)+" "+" ".join(" ".join(r) for r in rows))


class Panels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.complete = example()

    def rejects(self,doc,*mutations):
        for m in mutations:
            with self.subTest(change=m):
                mutated = deepcopy(doc)
                m(mutated)
                self.assertRaises(ValueError,inspect,mutated)

    def test_complete_and_scope(self):
        d = self.complete
        self.assertEqual(inspect(d),dict(attempted=8,skipped=0,status="screen_complete",planned=8))
        html = render(d)
        self.assertIn("6/8 · stop 48",html)
        self.assertIn("recovered Birch, Elm",html)
        self.assertNotIn("token_ids",html)
        self.assertNotIn(";",html)
        self.assertNotIn(":",html)
        self.assertRaises(ValueError,render,d,'x"><script>')
        for args in (("fit-trial",d["plan_sha256"],d["evidence_sha256"],False),
                     (K,"d"*64,d["evidence_sha256"],False),
                     (K,d["plan_sha256"],"e"*64,False),
                     (K,d["plan_sha256"],d["evidence_sha256"],True)):
            self.assertRaises(ValueError,A["validate"],args[0],d,*args[1:])

    def test_grade_clocks_and_scope(self):
        self.rejects(self.complete,
            lambda d:d.update(eligible_for_unseen=True),
            lambda d:d.update(order_evidence="e"*64),
            lambda d:d.update(stored_order="sham",k32_pin="2"*64),
            lambda d:d["cases"][0].update(correct_positions=8),
            lambda d:d["cases"][1]["slots"]["Birch"].update(anywhere=False),
            lambda d:d["cases"][1].update(stop=151643),
            lambda d:d["cases"][4]["token_ids"].__setitem__(63,0),
            lambda d:d["cases"][5].update(first_difference=42),
            lambda d:d["cases"][6].update(power="Battery Power"),
            lambda d:d["cases"][6].update(peak_bytes=12<<30),
            lambda d:d["cases"][6].update(samples=True),
            lambda d:d["cases"][7]["callback_ns"].__setitem__(33,0),
            lambda d:d["cases"][7].update(ttft_s=float("nan")))

    def test_controls_and_witness(self):
        self.rejects(self.complete,
            lambda d:d["cases"][0]["state"].update(final_sha256="c"*64),
            lambda d:d["cases"][1].update(mode="stock"),
            lambda d:d["cases"][1]["state"].update(scale_bits=0x3db504f3),
            lambda d:d["cases"][1]["state"].update(witness_sha256="b"*64),
            lambda d:d["cases"][1]["state"].update(blocks=64),
            lambda d:d["cases"][2].update(prompt_sha256="2"*64),
            lambda d:d["cases"][3]["state"].update(prefill_sha256="6"*64),
            lambda d:d["cases"][5]["comparison"].update(changed_final_planes=0),
            lambda d:d["cases"][5]["comparison"].update(layers=[0]),
            lambda d:d["cases"][7].update(anchor_ids_sha256="7"*64),
            lambda d:d["pairs"][1].update(stock_verified=False),
            lambda d:d["pairs"][3].update(accepted=False))

    def test_scored_loss_and_unattempted_suffix(self):
        d = example(1,lambda t,i:t.emit(i,t.s.anchors["sham"]["ids"]))
        self.assertEqual(inspect(d)["status"],"scored_negative")
        self.assertIn("6 skipped",render(d))
        self.assertIn("Same 64 IDs",render(d))
        self.assertNotIn("recovered ",render(d))
        self.rejects(d,
            lambda x:x.update(pending=[]),
            lambda x:x["cases"][1].update(phase="invalid"),
            lambda x:x["pairs"][0].update(accepted=True),
            lambda x:x["cases"][1]["quality"].update(quality_holds=[]),
            lambda x:x["cases"].extend(self.complete["cases"][2:4]))
        self.assertRaises(ValueError,inspect,example(2))

    def test_later_loss(self):
        def lost(t,i):
            ids = t.s.perfect(S["D"])
            ids[7] = 15 if ids[7]!=15 else 16
            t.emit(i,ids)
        d = example(3,lost)
        self.assertEqual(inspect(d)["status"],"scored_negative")
        self.assertIn("lost ",render(d))
        self.assertNotIn("All four seen pairs",render(d))
        self.assertTrue(d["pairs"][0]["accepted"])
        self.assertFalse(d["pairs"][1]["accepted"])
        self.rejects(d,lambda x:x["cases"][3]["quality"]["changes"]["official"].update(lost=[]))

    def test_interruption_and_resource_holds(self):
        def failed(t,i):
            t.attempt(i)
            S["L"]["write"](t.root/f"{i:02}.failure.json",S["encode"](dict(phase="collect",code="resident")))
        resource = example(1,failed)
        self.assertEqual(inspect(resource)["status"],"resource_hold")
        self.assertIn("No score",render(resource))
        self.rejects(resource,lambda d:d["cases"][1].update(failures=["<bad>"]))
        d = example(0,lambda t,i:t.attempt(i))
        self.assertEqual(inspect(d)["status"],"invalid")
        self.assertIn("7 skipped",render(d))
        d = example(0,lambda t,i:t.emit(i,change=lambda r,trace:r.update(resident_bytes=12<<30)))
        self.assertEqual(inspect(d)["status"],"resource_hold")
        self.assertIn("Resource hold",render(d))

    def test_changed_prompt_state_is_invalid(self):
        d = example(1,lambda t,i:t.emit(i,change=lambda r,_:T["F"]["change_plane"](r,"prefill",0)))
        self.assertEqual(inspect(d)["status"],"invalid")
        self.assertIn("prefill changed",render(d))
        self.assertNotIn("recovered ",render(d))


if __name__=="__main__":
    unittest.main()
