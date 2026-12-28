from pathlib import Path
import runpy
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
D = runpy.run_path(str(HERE/"dynamic.py"))
T = runpy.run_path(str(HERE/"check_dynamic_test.py"))
C = D["C"]


class Dynamic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = C["S"]["context"](C["ROOT"],TOKENIZER)
        cls.plan = D["plan"](cls.ctx,"1"*64,D["NATIVE"])

    def data(self):
        rows = T["example"]()
        for e in rows:
            e["run"] = D["CMD"][1]
        return rows

    def verify(self,rows,ack=100000):
        return D["service"](self.ctx,dict(self.plan,original=dict(zip(D["ORIGINALS"],T["REFS"],strict=True))),
                            rows,ack)

    def test_handoff(self):
        proof = self.verify(self.data())
        self.assertEqual(proof["matched_ids"],1062)
        self.assertEqual(proof["secondary"]["native_resumes"],5)
        self.assertEqual(proof["denied_retries"],2)
        self.assertEqual(proof["exact_commits"],18)
        self.assertEqual(proof["nonpublications"],4)
        by_phase = {x["phase"]:x for x in proof["phases"]}
        self.assertEqual(by_phase["reference"]["delivered_before_chat"],28)
        self.assertEqual(by_phase["natural_resume"]["delivered_after_chat"],23)
        self.assertEqual(by_phase["pending_stop"]["delivered_after_chat"],0)
        self.assertEqual(by_phase["prompt_ready"]["delivered_before_chat"],0)

    def test_timing(self):
        for bad in (lambda rows:rows[0].update(drained_ordinal=4),
                    lambda rows:rows[4]["agent"]["ids"].pop(),
                    lambda rows:rows[5].update(native_resume_ns=None),
                    lambda rows:rows[9]["agent"].update(slot=0),
                    lambda rows:rows[8].update(denied_slots=[]),
                    lambda rows:rows[6].update(native_resume_ns=9),
                    lambda rows:rows[10]["agent"]["ids"].__setitem__(12,99999)):
            rows = self.data()
            bad(rows)
            with self.assertRaises(ValueError):
                self.verify(rows)
        with self.assertRaises(ValueError):
            self.verify(self.data(),100)

    def test_bound(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            raw = C["encode"](self.plan)
            (root/"plan.json").write_bytes(raw)
            self.assertEqual(D["validate"](self.ctx,root,C["digest"](raw))["command"],D["CMD"])
            with self.assertRaises(ValueError):
                C["validate"](self.ctx,root,C["digest"](raw))
            with self.assertRaises(ValueError):
                D["plan"](self.ctx,"1"*64,C["DIGEST"])
            self.assertEqual(D["capture"].__globals__["CMD"][0],"dynamic")
            self.assertEqual(C["capture"].__globals__["CMD"][0],"live")


if __name__=="__main__":
    TOKENIZER = Path(sys.argv.pop(1))
    unittest.main()
