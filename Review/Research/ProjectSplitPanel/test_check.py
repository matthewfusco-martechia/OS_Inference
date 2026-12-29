"""Synthetic publication checks. Work files exist only in this test's temporary folder."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
C = runpy.run_path(str(HERE/"check.py"))
S = C["reader"]()
T = S["O"]["trusted"](C["READER"].with_name("test_study.py"),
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

    def test_resource_and_plane_summaries(self):
        doc = self.f.finish(ORIGINAL)
        for path,bad in [
                ((0,"before","cpu_idle_pct"),[40]),((2,"before","gpu_busy_pct"),16),
                ((2,"samples"),0),((2,"samples"),1),((1,"samples"),2000),
                ((1,"elapsed_s"),20),((0,"exit_misses"),True),((0,"exit_misses"),2),
                ((0,"ttft_s"),0),((1,"first_text_s"),None),((0,"first_difference_through_stop"),0),
                ((1,"resident_bytes"),0),((1,"peak_bytes"),-1),((0,"phys_footprint_peak_bytes"),1<<50),
                ((2,"state","mlx_peak_bytes"),-1),((2,"state","active_after_prepare"),12<<30),
                ((2,"state","witness_sha256"),doc["cases"][1]["state"]["witness_sha256"]),
                ((1,"comparison","prefill","first"),[0,"KC"]),
                ((2,"comparison","final","different_planes"),-5),
                ((2,"comparison","prefill","different_planes"),1),
                ((2,"comparison","prefill","different_planes"),241),
                ((2,"comparison","final","first"),[1,"KS"]),
                ((2,"comparison","prefill","first"),[2,"KC"]),
                ((2,"comparison","final","first"),[1,"other"]),
                ((2,"comparison","final","layers"),[1,2,2]),
                ((2,"comparison","prefill","layers"),[1,40]),
                ((2,"comparison","first_seam_contrast"),1)]:
            bad_doc = deepcopy(doc)
            target = bad_doc["cases"]
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = bad
            with self.subTest(path=path,bad=bad),self.assertRaises(ValueError):
                C["summary"](bad_doc)

    def test_first_source_and_literal_opening(self):
        class Newline(T["T"]["Digits"]):
            def decode(self,ids,skip_special_tokens=True):
                return "".join("\n" if t==198 else T["T"]["Digits"]().decode([t],skip_special_tokens)
                               for t in ids)
        self.f.s.tok = Newline()
        line = self.f.finish(JOINT[:6]+[198]+JOINT[7:])
        self.assertEqual(C["summary"](line)["status"],"different_regression")
        self.assertEqual(C["readouts"](line),dict(first_requested="Maple",first_source="Elm",
                         first_observed="other_station",opening_plus_space_or_stop=False,
                         same_through_stop=False,same_all_64=False))
        self.assertIn("Elm again",render(line))
        altered = deepcopy(line)
        altered["cases"][2]["slots"]["Maple"]["source"] = "Pine"
        with self.assertRaises(ValueError):
            C["readouts"](altered)
        altered["cases"][2]["slots"]["Maple"]["source"] = None
        with self.assertRaises(ValueError):
            C["readouts"](altered)
        self.f.choose("value")
        early = self.f.finish(JOINT[:6]+[151645]+JOINT[7:])
        self.assertEqual(C["summary"](early)["status"],"same_first_substitution")
        self.assertTrue(C["readouts"](early)["opening_plus_space_or_stop"])
        self.assertFalse(C["readouts"](early)["same_through_stop"])
        self.assertFalse(C["readouts"](early)["same_all_64"])

    def test_stop_and_following_ids(self):
        same = C["readouts"](self.f.finish(JOINT))
        self.assertTrue(same["same_all_64"])
        self.f.choose("value")
        doc = self.f.finish(JOINT[:-1]+[198 if JOINT[-1]!=198 else 220])
        info = C["readouts"](doc)
        self.assertTrue(info["same_through_stop"])
        self.assertFalse(info["same_all_64"])
        self.assertIn("Same IDs through the first stop",render(doc))
        self.assertEqual(C["summary"](doc)["fields"],6)

    def test_no_attribution_before_proof(self):
        self.f.attempt(0)
        self.assertIsNone(C["readouts"](self.f.replay()))
        self.f.choose("value")
        held = self.f.finish(ORIGINAL,lambda r,t:r["layer_history"].update(mlx_peak_bytes=12<<30))
        self.assertIsNone(C["readouts"](held))
        self.assertNotIn("Match",render(held))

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
