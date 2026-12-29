"""Self-contained CPU replay tests. No model, tokenizer, builds or processes."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"study.py"))
H,V,R,O,N,bind,digest,encode,write = (S[k] for k in ("H","V","R","O","N","bind","digest","encode","write"))
T = O["trusted"](HERE.parent/"ProjectLayerHistory/test_study.py",
                 "6fb83b5969ad0a54715263905421793dd8fca9ada80242c9d27c5f2fa002bc53")
SOURCE = None
CLI = T["PIN"]
BASE,STATE = V["anchors"]()


class Synthetic(S["Study"]):
    def __init__(self):
        self.__dict__.update(vars(T["Synthetic"]()))
        self.forbidden = {"c"*64}
        self.controls_setup()

    def describe(self,job,row,proc):
        # Only replace the second prompt digest check for the artificial prompt.
        return super().describe(job,dict(row,prompt_ids=None,text=None),proc)


def mock(s,i,ids=None):
    ids = (BASE if i<2 else s.target+[198]*8) if ids is None else ids
    r = T["fixture"](s,3+i,ids)
    if i<2:
        r["active_kv"] = deepcopy(STATE)
        return r
    mark = r["layer_history"]
    mark["mode"] = "value"
    mark["seam"]["selected_k"] = mark["seam"]["rounded_k"]
    for v in mark["visits"]:
        v[2] = 0
    a = r["active_kv"]
    for k in ("prefill","final"):
        planes = a[k]["planes"]
        planes[:6] = STATE[k]["planes"][:6]
        a[k] = R["kv"]["mark"]("k32",V["PROMPT"],N,a[k]["active_tokens"],planes)
    a["prefix_after_decode"] = a["prefill"]["sha256"]
    return r


class Trials(unittest.TestCase):
    emit = bind(T["Results"].emit,fixture=mock)
    attempt = T["Results"].attempt
    replay = T["Results"].replay

    def setUp(self):
        d = TemporaryDirectory(dir=HERE)
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)/"run"
        self.root.mkdir()
        self.s = Synthetic()
        self.plan = self.s.plan(CLI)
        self.pin = self.previous = digest(encode(self.plan))
        write(self.root/"plan.json",encode(self.plan))

    def finish(self,ids=None,change=None):
        self.emit(0,None,None)
        self.emit(1,None,None)
        self.emit(2,ids,change)
        return self.replay()

    def test_qualified_and_sealed(self):
        self.assertEqual([(j["name"],j["mode"]) for j in self.plan["jobs"]],S["SCHEDULE"])
        self.assertEqual({j["prompt_file_sha256"] for j in self.plan["jobs"]},{V["PROMPT"]})
        self.assertEqual(self.plan["budgets"]["value"]["required_bytes"],2403991552)
        doc = self.finish()
        self.assertTrue(doc["complete"])
        self.assertFalse(doc["assisted"] or doc["timing_eligible"] or doc["release_qualified"])
        self.assertEqual(doc["decision"]["status"],"recovered_both")
        self.assertEqual(doc["decision"]["first_difference"],42)
        self.assertEqual([x["correct_positions"] for x in doc["cases"]],[6,6,8])
        self.assertEqual([x["state"]["stop_index"] for x in doc["cases"]],[48,48,55])
        sealed = self.root.parent/"sealed"
        self.assertEqual(self.s.seal(self.root,self.pin,sealed),doc)
        replay = bind(S["replay"],Study=lambda tokenizer,parent:self.s)
        self.assertEqual(replay(sealed,self.pin,doc["evidence_sha256"],None,None,False),doc)
        for stamp,flag in ((doc["evidence_sha256"],True),("a"*64,False),(None,False)):
            with self.assertRaises(ValueError):
                replay(sealed,self.pin,stamp,None,None,flag)
        (sealed/"01.result.json").write_bytes(b"{}")
        with self.assertRaises((ValueError,KeyError)):
            replay(sealed,self.pin,doc["evidence_sha256"],None,None,False)

    def test_wrong_parent_or_later_drift(self):
        with self.assertRaisesRegex(ValueError,"predecessor"):
            V["parent"](None,(None,"b"*64,V["EVIDENCE"]))
        d = V["D"]
        doc = dict(side="value",plan_sha256=V["PIN"],evidence_sha256=V["EVIDENCE"],
                   parent_pin=V["V"]["PIN"],parent_evidence=V["V"]["EVIDENCE"],
                   complete=True,pending=[],failures=[],decision=dict(status="exact_retention"),
                   cases=[dict(name=d,mode=m,token_ids=R["anchor"](d),failures=[],exact=True,format_ok=True,
                               correct_positions=8,visible_ids=55,stop=151645) for m in S["MODES"]])
        doc["cases"][2].update(state=dict(changed_key_words=0,changed_value_words=9520457348),
                              comparison=dict(first_seam_contrast=True,prefill=dict(different_planes=234),
                                              final=dict(different_planes=234)))
        V["retention"](doc)
        for bad in (dict(doc,pending=[2]),dict(doc,side="key"),dict(doc,cases=doc["cases"][:-1])):
            with self.assertRaises(ValueError):
                V["retention"](bad)
        doc["cases"][2]["token_ids"][63] += 1
        with self.assertRaisesRegex(ValueError,"dictionary retention"):
            V["retention"](doc)
        with self.assertRaises(ValueError):
            self.s.plan({"k32":"c"*64})

    def test_parent_active_drift(self):
        self.emit(0,None,lambda r,t:T["change_plane"](r,"final",239))
        held = self.replay()
        self.assertEqual(held["pending"],[1,2])
        self.assertIn("choice_active_drift",held["first_failure"]["codes"])
        self.emit(1,None,None)
        with self.assertRaisesRegex(ValueError,"continued"):
            self.replay()

    def test_rounded_post_stop(self):
        self.emit(0,None,None)
        self.emit(1,BASE[:-1]+[BASE[-1]+1],None)
        self.assertIn("anchor_drift",self.replay()["first_failure"]["codes"])

    def test_wrong_operands(self):
        original = mock(self.s,2)["layer_history"]
        for key,val in ((("seam","selected_k"),original["seam"]["raw_k"]),
                        (("seam","selected_v"),original["seam"]["rounded_v"]),
                        (("visits",0,2),1),(("visits",1,1),2044),(("visits",584,3),0),
                        (("mode",),"bf16"),(("prompt_sha256",),R["PROMPTS"][V["D"]])):
            m = deepcopy(original)
            obj = m
            for k in key[:-1]:
                obj = obj[k]
            obj[key[-1]] = val
            with self.assertRaises(ValueError):
                V["marker"](m,"sham","value")

    def test_untouched_and_failed_replay(self):
        self.assertEqual(self.replay(partial=True)["decision"]["status"],"pending")
        with self.assertRaises(ValueError):
            self.s.seal(self.root,self.pin,self.root.parent/"bad")
        self.attempt(0)
        self.assertEqual(self.replay()["decision"]["status"],"unverified")
        write(self.root/"00.failure.json",encode(dict(phase="collect",code="collect")))
        self.assertEqual(self.replay()["first_failure"]["phase"],"collect")

    def test_state_drift_overrides_recovery(self):
        doc = self.finish(change=lambda r,t:T["change_plane"](r,"prefill",0))
        self.assertEqual(doc["decision"]["status"],"unverified")
        self.assertIn("layer_zero_drift",doc["decision"]["integrity_holds"])

    def test_no_real_seam_contrast(self):
        def change(r,t):
            r["layer_history"]["seam"]["output"] = mock(self.s,1)["layer_history"]["seam"]["output"]
        self.assertIn("seam_mismatch",self.finish(change=change)["first_failure"]["codes"])

    def test_one_prefill_plane_disappeared_inside_a_changed_layer(self):
        def change(r,t):
            a = r["active_kv"]
            planes = a["final"]["planes"]
            planes[11] = STATE["final"]["planes"][11]
            a["final"] = R["kv"]["mark"]("k32",V["PROMPT"],N,N+63,planes)
        self.assertIn("missing_final_contrast",self.finish(change=change)["first_failure"]["codes"])

    def test_no_credit_for_forced_tail_after_wrong_stop(self):
        result = self.finish(self.s.target[:28]+[151645]+self.s.target[29:]+[198]*8)
        self.assertFalse(result["decision"]["birch_with_space"])
        self.assertFalse(result["decision"]["elm_with_stop"])
        self.assertEqual(result["decision"]["status"],"scored_failure")

    def test_first_42_and_both_last_fields_required(self):
        self.emit(0,None,None)
        self.emit(1,None,None)
        self.replay(partial=True)
        target = self.s.target
        job = self.plan["jobs"][2]
        proc = dict(elapsed_s=2,sampled_below_12_gib=True,sampled_peak_bytes=120,samples=2,
                    possible_exit_polls=0,power="AC Power",before={},swapouts=0)
        for ids in (BASE,target[:48]+[151645]+[198]*15,target[:55]+[151643]+[198]*8,
                    target[:48]+[198]+target[49:]+[198]*8,
                    target[:3]+[target[3]+1]+target[4:]+[198]*8,target[:55]+[198]*9):
            out = self.s.describe(job,mock(self.s,2,ids),proc)
            self.assertEqual(out["decision"]["status"],"scored_failure")
            self.assertIn("required_two_fields_and_stop",out["failures"])

    def test_no_gain_seals_as_failure(self):
        doc = self.finish(BASE)
        self.assertFalse(doc["complete"])
        self.assertEqual(doc["first_failure"]["index"],2)
        self.assertEqual(doc["decision"]["status"],"scored_failure")
        self.assertEqual(doc,self.s.seal(self.root,self.pin,self.root.parent/"failed"))

    def test_memory_hold(self):
        doc = self.finish(change=lambda r,t:r["layer_history"].update(mlx_peak_bytes=12<<30))
        self.assertIn("high_water",doc["decision"]["integrity_holds"])
        self.assertEqual(doc["decision"]["status"],"unverified")

    def test_power(self):
        self.emit(0,None,lambda r,t:t.update(power_end="Battery Power"))
        with self.assertRaises(ValueError):
            self.replay(partial=True)

    def test_source(self):
        if SOURCE is None:
            self.skipTest("optional in-memory source reconstruction")
        stager = O["trusted"](HERE/"stage.py",S["STAGER"])
        src,raw = stager["render"](SOURCE)
        old,oldraw = stager["base"]["render"](SOURCE)
        self.assertEqual(digest(raw),S["STAGE"])
        self.assertEqual(digest(oldraw),S["S"]["STAGE"])
        command = stager["layer"]["order"]["COMMAND"]
        self.assertEqual(set(old),set(src))
        self.assertEqual([p for p in src if src[p]!=old[p]],[command])
        self.assertEqual(S["parse"](raw)["prompts"],{"32704/sham":V["PROMPT"]})
        self.assertIn(b'["reference","rounded","value"].contains(mode)',src[command])
        self.assertNotIn(R["PROMPTS"][V["D"]].encode(),src[command])
        reader, = [b for p,b in src.items() if p.endswith("/PromptReader.swift")]
        self.assertIn(b'operand == "key" ? rawK : rk, sv = operand == "value" ? rawV : rv',reader)
        self.assertIn(b'if start == 0 { return (keys, values) }',reader)


if __name__=="__main__":
    p = ArgumentParser(add_help=False)
    p.add_argument("--source",type=Path)
    a,argv = p.parse_known_args()
    SOURCE = a.source
    unittest.main(argv=[__file__,*argv])
