"""Offline source binding and adversarial result-format tests."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

HERE=Path(__file__).resolve().parent
P=runpy.run_path(str(HERE/"probe.py"))
S=P["S"]


class Latch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.upstream,cls.prev,cls.origin=S["dependencies"]()
        cls.parent=cls.origin["render"]()
        cls.active=S["render"](enabled=True)
        cls.box=S["INBOX"]

    def test_disabled_identity_and_isolation(self):
        self.assertEqual(S["render"](),self.parent)
        self.assertEqual(set(self.active),set(self.parent))
        self.assertEqual([k for k,v in self.parent.items() if self.active[k]!=v],[self.box])
        self.assertEqual(self.origin["digest"](self.active),S["OUTPUT"])
        self.assertNotIn(b"cpuHintStride",self.active[self.box])
        for mode in (None,0,1,"true"):
            with self.assertRaises(ValueError):
                S["transform"](self.parent,enabled=mode)

    def test_source_substitution(self):
        for name in [self.box,"Research/ProjectSession/DynamicDecode.swift",
                     "Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift",
                     "Sources/OscillaEngine/BeforeCommit.hpp","scripts/project/build.sh"]:
            for mode in (False,True):
                with self.assertRaises(ValueError):
                    S["transform"]({**self.parent,name:self.parent[name]+b" "},enabled=mode)
        with self.assertRaises(ValueError):S["transform"](self.active,enabled=True)
        with self.assertRaises(ValueError):S["rewrite"](self.parent[self.box]*2)

    def test_original_mutex_and_identity(self):
        raw=self.parent[self.box]
        overlay=self.active[self.box]
        for marker in [b"NSLock(",b"lock.withLock",b"DispatchTime.",b"LiveJob(key,"]:
            self.assertEqual(raw.count(marker),overlay.count(marker))
        self.assertNotIn(b"ObjectIdentifier",overlay)
        self.assertIn(b"guard waiting === original",overlay)
        self.assertIn(b"if case .bound = hint { hint = .withdrawn }",overlay)
        self.assertEqual(overlay.count(b"hint = .vacant"),2)
        submit=overlay.split(b"    func submit(_ grant:",1)[1].split(b"    // Accept only",1)[0]
        self.assertLess(submit.index(b"!valid(grant)"),submit.index(b"guard case .vacant = hint"))

    def test_temporary_sources(self):
        _,files,pin=P["inputs"]()
        self.assertEqual(self.prev["digest"](files),pin)
        prior=self.upstream["extract"](self.prev,self.parent)
        for name,data in prior.items():
            if name=="LiveInbox.swift":
                self.assertTrue(files[name].startswith(self.active[self.box]))
            else:
                self.assertEqual(files[name],data)
        self.assertNotIn(b"guard box.identify(sent) === t",files["Trial.swift"])
        self.assertIn(b"must(replacement?.status == .deferred)",files["Trial.swift"])
        self.assertIn(b"must(pickups ==",files["Trial.swift"])

    def test_no_credit_for_missing_or_relabelled_case(self):
        runs=[dict(ordinal=k,cases=54,outer_commits=36,chat_commits=21,deferred_pre_claim=6)
              for k in (8,16)]
        runs[0].update(early_or_late=5,withdrawal_windows=3,retries_deferred=96,
                       reopenings=6,lifetime_or_close=2,drain_races=24,state_stride=8)
        check=P["validate"]
        check(runs)
        for trial in (runs[1:],runs[::-1],[runs[0]]*2):
            with self.assertRaises(ValueError):check(trial)
        for i,r in enumerate(runs):
            for k,v in r.items():
                for x in (v-1,float(v),True):
                    bad=deepcopy(runs)
                    bad[i][k]=x
                    with self.assertRaises(ValueError):check(bad)
        old=deepcopy(runs)
        old[0]["outer_commits"]=30
        old[0]["substitutions_blocked_by_test"]=old[0].pop("deferred_pre_claim")
        with self.assertRaises(ValueError):check(old)


if __name__=="__main__":
    unittest.main()
