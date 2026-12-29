"""CPU-only fixtures. Optional composition reads only the sibling's pinned source files."""
import argparse
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
s = runpy.run_path(str(HERE/"study.py"))
R,E,O,V = (s[k] for k in ("R","E","O","V"))
build = runpy.run_path(str(HERE/"stage.py"))
F = O["trusted"](HERE.parent/"ProjectTailValues/test_study.py",
                "ce34540050b29b2705c6d34f48956ba3d198c93f2f14bb882464be7afeb9d65b")
encode,digest,write = (s[k] for k in ("encode","digest","write"))
SOURCE = None


def h(*parts):
    return digest(encode(parts))


class Synthetic(s["Study"]):
    correct = F["F"]["FixtureStudy"].correct

    def __init__(self):
        self.__dict__.update(vars(F["F"]["FixtureStudy"]()))
        self.anchor,self.active = R["anchors"]()
        holds = ["birch_not_recovered","no_positional_gain"]
        prior = dict(holds=holds,prefill=self.active["prefill"]["sha256"],final=self.active["final"]["sha256"])
        pin,stamp = R["KEY_PINS"]
        self.keys = dict(prior,pin=pin,evidence=stamp,binary=h("key"),stage=V["STAGE"])
        self.values = dict(prior,pin=h("value plan"),evidence=h("value result"),binary=h("value"),
                           stage=s["Q"]["T"]["STAGE"])

    def describe(self,job,row,proc):
        # Synthetic input IDs stand in only for registration/reconstruction.
        return super().describe(job,dict(row,prompt_ids=None,text=None),proc)


def evidence(row,trace,i,study):
    trace["before"] = {"cpu_idle_pct":[21,24],"gpu_busy_pct":15}
    row.pop("early_keys")
    row["callback_ns"] = [500000000+round(k*1e9/63) for k in range(64)]
    active = row["active_kv"] = deepcopy(study.active)
    mode = s["SCHEDULE"][i][1]
    b = R["budget"](mode)
    def change(j):
        return i==2 and j>=24
    if i==2:
        planes = [h("end",j) if change(j) else p for j,p in enumerate(active["final"]["planes"])]
        active["final"] = R["kv"]["mark"]("k32",R["PROMPT"],32704,32767,planes)
    cut = R["cut_mark"]([h("cut",j,change(j)) for j in range(240)])
    row["older_keys"] = dict(schema=1,mode=mode,cut=cut,prompt_sha256=R["PROMPT"],chunks=V["CHUNKS"].copy(),
        layers=R["LAYERS"].copy(),copies=96 if i else 0,sidecar_bytes=b["sidecar_bytes"],
        witness_bytes=b["witness_bytes"],mapping_bytes=b["sidecar_bytes"]+b["witness_bytes"],
        sidecar_sha256=h("side") if i else None, inputs_sha256=h("source") if i else None,
        samples_sha256=h("sample",i) if i else None,differences=[[100]*63 for _ in range(6)] if i else [],
        visits=R["VISITS"] if i else 0,changed=37800 if i==2 else 0,ready_active_bytes=8<<30,
        first_decode=32704,last_decode=32766,mlx_peak_bytes=11<<30)


class Suite(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.study = Synthetic()

    def chain(self,name="run"):
        return F["Chain"](self.root/name,self.study)

    def emit(self,c,i,ids=None,edit=None):
        def change(r,t):
            evidence(r,t,i,self.study)
            if edit:
                edit(r,t)
        c.emit(i,ids,change)

    def test_complete(self):
        c = self.chain()
        self.assertEqual(len(c.plan["jobs"]),3)
        for i in range(3):
            self.emit(c,i)
        r = self.study.seal(c.root,c.pin,self.root/"copy")
        self.assertTrue(r["complete"])
        self.assertFalse(r["release_qualified"] or r["eligible_for_unseen"] or r["timing_eligible"])
        self.assertEqual([a["correct_positions"] for a in r["cases"]],[6,6,8])
        self.assertEqual(r["cases"][2]["comparison"]["first_difference"],42)
        self.assertEqual(r["cases"][2]["comparison"]["first_changed_cut_plane"],24)
        self.assertEqual(r["cases"][2]["quality"]["changes"]["official"]["gained"],["Birch","Elm"])
        with self.assertRaises(ValueError):
            self.study.replay(c.root,c.pin,"c"*64)

    def test_no_gain_and_separate_loss(self):
        for i,ids in enumerate((self.study.anchor,self.study.correct("sham",7))):
            c = self.chain(str(i))
            self.emit(c,0)
            self.emit(c,1)
            self.emit(c,2,ids)
            r = self.study.seal(c.root,c.pin,self.root/("copy"+str(i)))
            self.assertFalse(r["complete"])
            self.assertIn("missing_full_recovery",r["first_failure"]["codes"])
            self.assertIn(("supplemental_retention_hold" if i else "birch_not_recovered"),
                          r["first_failure"]["codes"])

    def test_hidden_earlier_change(self):
        c = self.chain()
        self.emit(c,0)
        self.emit(c,1)
        ids = self.study.correct("sham")
        ids[41] = 220 if ids[41]!=220 else 198
        self.emit(c,2,ids)
        r = c.replay()
        self.assertIn("changed_earlier_history",r["first_failure"]["codes"])
        self.assertFalse(r["cases"][2]["comparison"]["comparable_cut"])

    def test_post_stop_drift_spends_control(self):
        c = self.chain()
        self.emit(c,0)
        ids = self.study.anchor.copy()
        ids[63] += 1
        self.emit(c,1,ids)
        self.assertIn("anchor_drift",c.replay()["first_failure"]["codes"])
        self.emit(c,2)
        with self.assertRaisesRegex(ValueError,"continued after failure"):
            c.replay()

    def test_active_checks(self):
        def drift(r,t):
            m = r["older_keys"]
            x = m["cut"]["planes"]
            x[23] = h("falsified")
            m["cut"] = R["cut_mark"](x)
        for i,(edit,reason) in enumerate((
                (drift,"missing_or_unexplained_fixed_history_effect"),
                (lambda r,t:r["older_keys"].update(ready_active_bytes=9<<30),"active_allowance_exceeded"),
                (lambda r,t:r["older_keys"].update(inputs_sha256=h("changed")),"sample_mismatch"),
                (lambda r,t:r["older_keys"].update(samples_sha256=h("sample",1)),"sample_mismatch"),
                (lambda r,t:r["older_keys"].update(mlx_peak_bytes=12<<30),"high_water"),
                (lambda r,t:r["active_kv"].update(final=self.study.active["final"]),"cut_disagrees_with_final_planes"),
                (lambda r,t:F["F"]["helpers"]["change_plane"](r,"prefill",4),"archived_prefill_drift"))):
            c = self.chain(str(i))
            self.emit(c,0)
            self.emit(c,1)
            self.emit(c,2,edit=edit)
            self.assertIn(reason,c.replay()["first_failure"]["codes"])

    def test_witness_and_timing(self):
        for i,edit in enumerate((
            lambda r,t:r["older_keys"].update(visits=R["VISITS"]-1),
            lambda r,t:r["older_keys"]["differences"][2].__setitem__(41,0),
            lambda r,t:r["older_keys"]["layers"].reverse(),
            lambda r,t:r["older_keys"].update(changed=1),
            lambda r,t:r["older_keys"]["cut"].update(active_tokens=32747),
            lambda r,t:r["callback_ns"].reverse(),
            lambda r,t:t["before"].update(gpu_busy_pct=16),
            lambda r,t:t.update(swapouts=1))):
            c = self.chain(str(i))
            self.emit(c,0)
            self.emit(c,1,edit=edit)
            with self.subTest(i=i),self.assertRaises(ValueError):
                c.replay()

    def test_spent_incomplete_attempt(self):
        c = self.chain()
        write(c.root/"00.attempt.json",encode(dict(index=0,plan=c.pin,previous=c.pin)))
        r = c.replay()
        self.assertEqual(r["first_failure"]["codes"],["interrupted"])
        self.assertEqual(r["pending"],[1,2])

    def test_negative_requirement(self):
        for k,h0 in (("stage",h(0)),("holds",[]),("final",h(1)),("evidence","0"*64)):
            bad = dict(self.study.values,**{k:h0})
            with self.assertRaises(ValueError):
                s["qualify"](self.study.keys,bad,self.study.active)
        # The actual negative verifier must reject an incomplete or drifted parent.
        k = F["Chain"](self.root/"key",F["F"]["FixtureStudy"]())
        k.emit(0)
        k.emit(1)
        k.emit(2,self.study.anchor)
        c = k.child(self.root/"value")
        c.emit(0)
        c.emit(1)
        with self.assertRaises(ValueError):
            s["Q"]["negative"](c.study,c.root,c.pin,h("incomplete"))
        c.emit(2,self.study.anchor)
        proof,_ = s["Q"]["negative"](c.study,c.root,c.pin,c.replay()["evidence_sha256"])
        self.assertIn("birch_not_recovered",proof["holds"])
        with self.assertRaises(ValueError):
            s["Q"]["negative"](c.study,c.root,c.pin,h("drift"))

    def test_selector(self):
        with patch("subprocess.Popen",return_value=None) as proc:
            s["invoke"](["synthetic"],env={"OS_LAYER_HISTORY":"shadow","OS_REQUIRE_POWER":"1"})
            self.assertEqual(proc.call_args.kwargs["env"],{"OS_OLDER_KEYS":"shadow","OS_REQUIRE_POWER":"1"})
            with self.assertRaises(ValueError):
                s["invoke"]([],env={"OS_LAYER_HISTORY":"bf16","OS_OLDER_KEYS":"reference","OS_REQUIRE_POWER":"1"})
            self.assertEqual(proc.call_count,1)

    def test_layout(self):
        self.assertEqual(R["LAYERS"],build["LAYERS"])
        b = R["budget"]("bf16")
        self.assertEqual(b["required_bytes"],2489.03125*2**20)
        self.assertLess(b["required_bytes"],b["cap_bytes"])
        self.assertEqual(sum(min(2044,32640-j*2044) for j in range(16)),32640)
        self.assertEqual([l*6//40 for l in R["LAYERS"]],list(range(6)))
        for step in range(63):
            for stripe in range(128):
                t = 255*stripe+4*step+2
                ch = (stripe+step)%32*4+(stripe+step//32)%4
                self.assertEqual(divmod(t,255),(stripe,4*step+2))
                self.assertLess(((7*32640+t)*128+ch),2**25)
                self.assertLess(t,32640)
        self.assertEqual(6*63*8*128,387072)

    def test_composition(self):
        if SOURCE is None:
            self.skipTest("optional --source sibling")
        with patch("subprocess.Popen",side_effect=AssertionError):
            f,b = build["render"](SOURCE)
            self.assertEqual(digest(b),s["STAGE"])
            base = build["E"]["BASE"]
            kit = build["E"]["KIT"]
            old,_ = build["P"]["original"](SOURCE.resolve())
            metal = f[base+"Metal/MetalBackend.mm"].decode()
            shader = f[base+"Metal/LongContext.hpp"].decode()
            host = f[kit+"PromptReader.swift"].decode()
            cli = f[build["P"]["order"]["COMMAND"]].decode()
            self.assertIn("i == 3u || i == 10u || i == 16u || i == 23u || i == 30u || i == 36u",metal)
            self.assertIn("i * 6u / 40u",metal)
            self.assertIn("dispatch(share ? attention4GQA5 : attention4",metal)
            self.assertIn("if (t < 32640u && applyKeys)",shader)
            self.assertIn("as_type<uint>(key[j])",shader)
            self.assertIn("rows: 32746",host)
            self.assertIn("OS_OLDER_KEYS",cli)
            self.assertIn(R["PROMPT"],cli)
            self.assertNotIn(V["PROMPTS"]["original"],cli)
            self.assertNotIn(V["PROMPTS"]["exchange"],cli)
            self.assertEqual(old[base+"Metal/LongContext.hpp"].decode().split(')metal";')[0],
                             shader.split("kernel void osc_cache_attention4_tail(")[0])
            self.assertEqual(shader.count("simd_sum(dot(q[i], key))"),
                             old[base+"Metal/LongContext.hpp"].decode().count("simd_sum(dot(q[i], key))")+1)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source",type=Path)
    args,other = p.parse_known_args()
    SOURCE = args.source
    unittest.main(argv=[__file__,*other])
