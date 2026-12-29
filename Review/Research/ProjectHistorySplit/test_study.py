"""Portable receipts and adversarial edits. No native launches, tokenizer or weights."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"study.py"))
H,V,R,D,check,digest,encode,write,bind = (S[k] for k in
        ("H","V","R","D","check","digest","encode","write","bind"))
FIXTURES = "6fb83b5969ad0a54715263905421793dd8fca9ada80242c9d27c5f2fa002bc53"
T = S["O"]["trusted"](HERE.parent/"ProjectLayerHistory/test_study.py",FIXTURES)
CLI = {"k32":"f"*64}
SOURCE = None
ORIGINAL = R["anchor"](D)
JOINT = ORIGINAL[42:48]+ORIGINAL[6:49]+ORIGINAL[:6]+ORIGINAL[55:]


class Synthetic(S["Study"]):
    def __init__(self,side):
        old = T["Synthetic"]()
        self.__dict__.update(vars(old))
        self.authority = dict(binary="a"*64,end=0,rows=[T["fixture"](old,i,JOINT if i==2 else None)
                                                       for i in range(3)])
        self.configure(side)

    def describe(self,job,row,proc):
        # Synthetic prompt stand-in is already checked by the inherited inflate().
        return super().describe(job,dict(row,prompt_ids=None,text=None),proc)


def mock(s,i,ids):
    row = T["fixture"](s,i,ids)
    if i==2:
        m = row["layer_history"]
        m["mode"] = s.side
        untouched = "v" if s.side=="key" else "k"
        m["seam"]["selected_"+untouched] = m["seam"]["rounded_"+untouched]
        m["seam"]["output"] = T["h"]("candidate",s.side)
        for v in m["visits"]:
            v[3 if untouched=="v" else 2] = 0
    return row


class Cases(unittest.TestCase):
    attempt = T["Results"].attempt

    def setUp(self):
        t = TemporaryDirectory(dir=HERE)
        self.addCleanup(t.cleanup)
        self.path = Path(t.name)
        self.work = self.path/"work"
        self.plans = Synthetic("key").plans(CLI)
        self.pins = S["register"](self.work,self.plans)
        self.choose("key")

    def choose(self,side):
        self.root,self.s = self.work/side,Synthetic(side)
        self.plan,self.previous = self.plans[side],self.pins[side]
        self.pin = self.previous

    def emit(self,i,ids=None,change=None):
        bind(T["Results"].emit,fixture=mock)(self,i,ids,change)

    def replay(self,**kw):
        return self.s.replay(self.root,self.pin,**kw)

    def finish(self,ids=None,change=None):
        self.emit(0)
        self.emit(1)
        self.emit(2,ids,change)
        return self.replay()

    def test_parent_failure_mandatory(self):
        self.s = T["Synthetic"]()
        self.root = self.path/"prior"
        self.root.mkdir()
        self.plan = self.s.plan(CLI)
        self.pin = self.previous = digest(encode(self.plan))
        write(self.root/"plan.json",encode(self.plan))
        for i in range(3):
            T["Results"].emit(self,i,JOINT if i==2 else None)
        prior = self.replay()
        triple = self.root,self.pin,prior["evidence_sha256"]
        with self.assertRaisesRegex(ValueError,"wrong predecessor"):
            V["parent"](self.s,triple)
        synthetic = bind(V["parent"],PIN=self.pin,EVIDENCE=prior["evidence_sha256"])
        self.assertEqual(synthetic(self.s,triple)["rows"][2]["token_ids"],JOINT)
        self.assertEqual(prior["first_failure"]["codes"],V["JOINT_HOLDS"])
        (self.root/"02.result.json").write_bytes(b"{}")
        with self.assertRaises((ValueError,KeyError)):
            synthetic(self.s,triple)

    def test_independent_sealed_outcomes(self):
        self.assertNotEqual(self.pins["key"],self.pins["value"])
        for side in S["SIDES"]:
            jobs = self.plans[side]["jobs"]
            self.assertEqual([j["mode"] for j in jobs],["reference","rounded",side])
            self.assertEqual({j["prompt_file_sha256"] for j in jobs},{R["PROMPTS"][D]})
        S["both_registered"](self.s,self.root,self.pin)
        key = self.finish(JOINT)
        self.assertEqual(key["decision"]["status"],"same_first_substitution")
        self.assertEqual(key["first_failure"]["codes"],V["JOINT_HOLDS"])
        self.assertTrue(key["decision"]["same_joint_64"])
        negative = self.path/"negative"
        self.assertEqual(key,self.s.seal(self.root,self.pin,negative))
        self.assertEqual(key,self.s.replay(negative,self.pin,key["evidence_sha256"]))
        self.choose("value")
        S["both_registered"](self.s,self.root,self.pin)
        value = self.finish(ORIGINAL)
        self.assertTrue(value["complete"])
        self.assertEqual(value["decision"]["status"],"exact_retention")
        self.assertEqual(value["cases"][2]["state"]["changed_key_words"],0)
        self.assertGreater(value["cases"][2]["state"]["changed_value_words"],0)
        self.assertFalse(V["paired"](key,value)["both_retained"])
        for v in (key,dict(value,pair_pins=dict(self.pins,key="2"*64))):
            with self.assertRaises(ValueError):
                V["paired"](key,v)

    def test_same_digit_different_substitution(self):
        ids = list(JOINT)
        ids[2] += 1
        x = self.finish(ids)["decision"]
        self.assertTrue(x["same_joint_first_id"])
        self.assertFalse(x["same_joint_first_code"])
        self.assertEqual(x["status"],"different_regression")
        self.choose("value")
        other = self.finish(JOINT[:6]+ORIGINAL[6:])["decision"]
        self.assertEqual(other["status"],"same_first_substitution")
        self.assertFalse(other["same_joint_through_stop"])

    def test_stop_versus_after_stop(self):
        ids = list(ORIGINAL)
        ids[55] = 151643
        early = self.finish(ids)
        self.assertIn("ordinary_stop_changed",early["first_failure"]["codes"])
        self.assertEqual(early["decision"]["status"],"different_regression")
        self.choose("value")
        ids = list(ORIGINAL)
        ids[-1] = 220 if ids[-1]!=220 else 198
        late = self.finish(ids)
        self.assertTrue(late["complete"])
        self.assertEqual(late["decision"]["first_difference_from_control"],63)
        self.assertFalse(late["cases"][2]["state"]["anchor_match"])

    def test_wrong_operand_and_shape(self):
        for side in S["SIDES"]:
            self.choose(side)
            role = 2+S["SIDES"].index(side)
            witness = mock(self.s,2,ORIGINAL)["layer_history"]
            for path,val in ((("visits",0,role),0),(("visits",584,5-role),1),
                             (("visits",1,1),0),(("visits",15,2),False),
                             (("seam","selected_k"),witness["seam"]["selected_v"]),
                             (("max_source_bytes",),2044),(("mode",),"bf16")):
                m = deepcopy(witness)
                obj = m
                for k in path[:-1]:
                    obj = obj[k]
                obj[path[-1]] = val
                with self.assertRaises(ValueError):
                    V["marker"](m,D,side)

    def test_no_credit_after_state_or_seam_drift(self):
        damage = lambda r,t:T["change_plane"](r,"prefill",0)
        self.assertEqual(self.finish(ORIGINAL,damage)["decision"]["status"],"unverified")
        self.choose("value")
        change = lambda r,t:r["layer_history"]["visits"][14].__setitem__(3,3)
        out = self.finish(ORIGINAL,change)
        self.assertIn("seam_mismatch",out["first_failure"]["codes"])
        self.assertEqual(out["decision"]["status"],"unverified")

    def test_unchanged_controls_include_every_plane_and_id(self):
        self.emit(0,change=lambda r,t:T["change_plane"](r,"final",239))
        out = self.replay()
        self.assertIn("prior_active_drift",out["first_failure"]["codes"])
        self.assertEqual(out["pending"],[1,2])
        self.emit(1)
        with self.assertRaisesRegex(ValueError,"continued after failure"):
            self.replay()
        self.choose("value")
        self.emit(0)
        self.emit(1,ORIGINAL[:-1]+[ORIGINAL[-1]+1])
        self.assertIn("anchor_drift",self.replay()["first_failure"]["codes"])

    def test_held_or_incomplete(self):
        self.assertEqual(self.replay(partial=True)["decision"]["status"],"pending")
        with self.assertRaises(ValueError):
            self.s.seal(self.root,self.pin,self.path/"unfinished")
        self.attempt(0)
        self.assertEqual(self.replay()["decision"]["status"],"unverified")
        self.choose("value")
        out = self.finish(ORIGINAL,lambda r,t:r["layer_history"].update(mlx_peak_bytes=12<<30))
        self.assertIn("high_water",out["first_failure"]["codes"])
        self.assertEqual(out["decision"]["status"],"unverified")

    def test_registration_and_power(self):
        (self.work/"value/plan.json").write_bytes(encode(self.plan))
        with self.assertRaises(ValueError):
            S["both_registered"](self.s,self.root,self.pin)
        self.emit(0,change=lambda r,t:t.update(power_end="Battery Power"))
        with self.assertRaises(ValueError):
            self.replay(partial=True)

    def test_stage(self):
        if SOURCE is None:
            self.skipTest("optional in-memory composition requires --source")
        generator = runpy.run_path(str(HERE/"stage.py"))
        files,raw = generator["render"](SOURCE)
        self.assertEqual(digest(raw),S["STAGE"])
        info = S["parse"](raw)
        self.assertEqual(info["prompts"],{"32704/"+D:R["PROMPTS"][D]})
        base = runpy.run_path(str(HERE.parent/"ProjectLayerHistory/stage.py"))
        originals,receipt = base["render"](SOURCE)
        self.assertEqual(digest(receipt),info["layer_parent"])
        changed = {Path(k).name for k,v in files.items() if v!=originals[k]}
        self.assertEqual(changed,{"PromptReader.swift","Command.swift"})
        text, = [v.decode() for k,v in files.items() if k.endswith("/PromptReader.swift")]
        self.assertIn('operand == "key" ? rawK : rk, sv = operand == "value" ? rawV : rv',text)
        self.assertIn('if start == 0 { return (keys, values) }',text)


if __name__=="__main__":
    p = ArgumentParser(add_help=False)
    p.add_argument("--source",type=Path)
    a,argv = p.parse_known_args()
    SOURCE = a.source
    unittest.main(argv=[__file__,*argv])
