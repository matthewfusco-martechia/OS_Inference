"""Portable source and aggregate checks without any toolchain."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

HERE=Path(__file__).resolve().parent
P=runpy.run_path(str(HERE/"probe.py"))


class Source(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=P["prior"]()
        cls.raw=cls.c["authenticated"]()["render"]()
        cls.files=P["extract"](cls.c,cls.raw)

    def test_host_and_backend_binding(self):
        self.assertEqual(self.c["digest"](self.files),P["DERIVED"])
        local={n:(HERE/n).read_bytes() for n in ["Bridge.cpp","Bridge.h","Trial.swift","Layout.swift"]}
        self.assertEqual(self.c["digest"](local),P["LOCAL"])
        for n in P["HOST"]:
            self.assertEqual(self.files[n],self.raw[P["SESSION"]+n])
        self.assertTrue(self.c["harness"]()["fake.cpp"].startswith(self.files["cpu.inc"]))
        self.assertNotIn(b"int main()",self.files["cpu.inc"])
        self.assertNotIn(b"import Tokenizers",self.files["Leaf.swift"])

    def test_combination_refuses_host_drift(self):
        for name in P["HOST"]+["WarmRing.h","LiveContract.swift"]:
            path=P["SESSION"]+name
            with self.assertRaises(ValueError):
                P["extract"](self.c,dict(self.raw,**{path:self.raw[path]+b"\n"}))

    def test_guard_belongs_to_test_only(self):
        original=self.files["LiveInbox.swift"]
        self.assertIn(b"if waiting === job { waiting = nil }",original)
        self.assertIn(b"func pendingForDrain(_ job: LiveJob) -> Bool",original)
        reader=self.raw["Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift"]
        self.assertIn(b"pass.inbox.pendingForDrain(job) && trace.request(ordinal)",reader)
        self.assertIn(b"guard ticket.slot == 2, ticket.shareable == 0, paused == 0",reader)
        self.assertNotIn(b"box.identify(sent)",reader)
        trial=(HERE/"Trial.swift").read_bytes()
        self.assertLess(trial.index(b"guard box.identify(sent) === t"),trial.index(b"try child(t)"))

    def test_no_admission_on_partial_or_relabelled_runs(self):
        rows=[dict(ordinal=k,cases=54,outer_commits=30,chat_commits=21,
                   substitutions_blocked_by_test=6) for k in (8,16)]
        verify=P["validate"]
        verify(rows)
        for bad in (rows[:1],rows[::-1],[rows[1]]*2):
            with self.assertRaises(ValueError): verify(bad)
        for k in rows[0]:
            for v in (True,float(rows[0][k]),rows[0][k]+1):
                bad=deepcopy(rows)
                bad[0][k]=v
                with self.assertRaises(ValueError): verify(bad)


if __name__=="__main__":
    unittest.main()
