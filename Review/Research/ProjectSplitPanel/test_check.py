"""Synthetic publication checks. Work files exist only in this test's temporary folder."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
C = runpy.run_path(str(HERE/"check.py"))
S = C["reader"]()
T = S["O"]["trusted"](HERE.parent/"ProjectHistorySplit/test_study.py",
                      "730a1c5e797845a2612a83aa7e8b2632b147315102db0426e99e1baf68901797")
ORIGINAL,JOINT = T["ORIGINAL"],T["JOINT"]


def render(doc,name="example-01"):
    return C["render"](name,doc,lambda k,t:f'<a href="{k}">{t}</a>',
        lambda head,rows,cap:cap+" "+" ".join(" ".join(x) for x in rows))


class Panel(unittest.TestCase):
    def setUp(self):
        f = T["Cases"]()
        self.addCleanup(f.doCleanups)
        # Keep all disposable fixtures within ProjectSplitPanel.
        S["bind"](T["Cases"].setUp,HERE=HERE)(f)
        self.f = f

    def test_inventory(self):
        I = C["inventory"]
        names = ["plan.json","00.attempt.json"]
        self.assertEqual(I(names),sorted(names))
        I(names+["00.failure.json"])
        I(names+["00.trace.json","00.result.json","01.attempt.json"])
        for extra in (["00.trace.json"],["01.attempt.json"],["00.failure.json","01.attempt.json"],
                      ["00.attempt.json"],["../plan.json"],["03.attempt.json"],["inputs.bin"]):
            with self.assertRaises(ValueError):
                I(names+extra)

    def test_stopped_side_survives(self):
        k = self.f.finish(JOINT)
        partial = C["join"](key=k)
        self.assertFalse(partial["paired_observations"])
        self.assertEqual(partial["sides"]["key"]["fields"],6)
        self.assertEqual(partial["sides"]["value"]["status"],"pending")
        self.f.choose("value")
        self.f.emit(0)
        self.f.attempt(1)
        v = self.f.replay()
        both = C["join"](("key-01",k),("value-01",v))
        self.assertFalse(both["paired_observations"])
        self.assertEqual(both["sides"]["key"],partial["sides"]["key"])
        self.assertEqual(both["sides"]["value"]["first_failure"]["phase"],"interrupted")
        self.assertIn("Elm again",render(k))
        self.assertIn("Skipped",render(v))
        self.assertNotIn("token_ids",render(v))

    def test_different_regression(self):
        k = self.f.finish(ORIGINAL)
        self.f.choose("value")
        wrong = list(JOINT)
        wrong[1] -= 1
        v = self.f.finish(wrong)
        result = C["join"](k,v)
        self.assertTrue(result["paired_observations"])
        self.assertEqual(result["sides"]["key"]["status"],"exact_retention")
        self.assertEqual(result["sides"]["value"]["status"],"different_regression")
        self.assertIn("different regression",render(v))
        self.assertEqual(result["questions"],1)

    def test_registration_mismatch(self):
        k = self.f.finish(ORIGINAL)
        self.f.choose("value")
        v = self.f.finish(ORIGINAL)
        for a,b in [(("same",k),("same",v)),(v,k),(k,k),(k,dict(v,parent_pin="e"*64)),
                    (k,dict(v,evidence_sha256=k["evidence_sha256"])),
                    (k,dict(v,pair_pins=dict(v["pair_pins"],key="2"*64)))]:
            with self.assertRaises(ValueError):
                C["join"](a,b)
        with self.assertRaises(ValueError):
            render(k,'../<script>')

    def test_false_success(self):
        k = self.f.finish(ORIGINAL)
        for path,bad in [(("complete",),False),(("eligible_for_unseen",),True),
                         (("pending",),[2]),(("prior_joint_failure",),False),
                         (("cases",0,"token_ids",63),999),(("cases",0,"state","prefill_sha256"),"f"*64),
                         (("cases",1,"comparison","same_64_ids"),False),
                         (("cases",2,"state","changed_value_words"),1),
                         (("cases",2,"comparison","first_seam_contrast"),False),
                         (("cases",2,"quality","strict_loss"),True),(("cases",2,"peak_bytes"),12<<30),
                         (("decision","status"),"different_regression"),(("cases",2,"stop"),151643)]:
            d = deepcopy(k)
            cursor = d
            for x in path[:-1]:
                cursor = cursor[x]
            cursor[path[-1]]=bad
            with self.subTest(path=path),self.assertRaises(ValueError):
                C["validate"](d,k["plan_sha256"],k["evidence_sha256"],False)

    def test_control_and_resource_holds(self):
        f = self.f
        f.emit(0,change=lambda row,t:T["T"]["change_plane"](row,"prefill",230))
        self.assertEqual(C["summary"](f.replay())["status"],"unverified")
        f.choose("value")
        hold = f.finish(ORIGINAL,lambda r,t:r["layer_history"].update(mlx_peak_bytes=12<<30))
        self.assertEqual(C["summary"](hold)["status"],"unverified")
        self.assertIn("high water",render(hold))

    def test_raw_replay_boundary(self):
        f = self.f
        k = f.finish(JOINT)
        args = f.root,f.pin,k["evidence_sha256"],HERE,(HERE,S["V"]["PIN"],S["V"]["EVIDENCE"])
        with patch.dict(S,Study=lambda tok,parent,side:f.s):
            self.assertEqual(C["replay"](*args,True),k)
            with self.assertRaises(ValueError):
                C["replay"](*args,False)
            with self.assertRaises(ValueError):
                C["replay"](*args[:4],(HERE,S["V"]["PIN"],"0"*64),True)
            (f.root/"01.trace.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                C["replay"](*args,True)


if __name__=="__main__":
    unittest.main()
