"""Synthetic CPU receipts only. No process, checkpoints, real prompts or device APIs."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
s = runpy.run_path(str(HERE/"study.py"))
R,V,S = (s[k] for k in ("R","V","S"))
digest,encode,write = (s[k] for k in ("digest","encode","write"))
T = s["O"]["trusted"](HERE.parent/"ProjectTailValues/test_study.py",
                "ce34540050b29b2705c6d34f48956ba3d198c93f2f14bb882464be7afeb9d65b")
F = T["F"]
PARENT = None


def h(*items):
    return digest(encode(items))


def receipt(case,mode,change=2):
    layers = []
    cand = mode=="bf16"
    for i in range(40):
        def pair(tag):
            return [h(case,i,tag,k) for k in (0,1)]
        affected = cand and change is not None and i>=change
        packed = pair("packed")
        source = [] if mode=="reference" else pair("raw")
        prior = affected and i>change
        layers.append(dict(layer=i,query=h("query",i,prior),current=pair(("last",prior)),packed=packed,
                           selected=list(source if cand else packed),captured=source,output=h("sdpa",i,affected)))
    p = V["PROMPTS"][case]
    leading = V["kv"]["mark"]("k32",p,32703,32703,[h("prefix",case,i) for i in range(240)])
    return dict(schema=1,mode=mode,prompt_sha256=p,chunks=list(V["CHUNKS"]),query_row=32703,
                history=[32640,32703],owned_peak_bytes=R["CARRY"] if mode!="reference" else 0,
                owned_at_decode_bytes=0,mlx_prefill_peak_bytes=3<<30,boundary_mlx_active_bytes=2<<30,
                prefix=leading,layers=layers)


def change_plane(row,stage,j):
    p = row["active_kv"]
    planes = list(p[stage]["planes"])
    planes[j] = h(stage,j,"changed")
    p[stage] = V["kv"]["mark"]("k32",p["prompt_sha256"],32704,p[stage]["active_tokens"],planes)
    p["prefix_after_decode"] = p["prefill"]["sha256"]


def convert(row,case,mode,change=2):
    del row["early_keys"]
    row["question_precision"] = receipt(case,mode,change)
    if mode=="bf16" and change is not None and change<39:
        for stage in ("prefill","final"):
            change_plane(row,stage,239)
    return row


class Fixture(s["Study"]):
    correct = F["FixtureStudy"].correct

    def __init__(self,prior,values,end):
        self.__dict__.update(vars(prior))
        self.values,self.after = values,end

    def describe(self,job,row,proc):
        # Synthetic alphabet can't recreate a real 32K prompt SHA. Raw identity
        # is covered separately and trace reconstruction is still mandatory.
        return super().describe(job,dict(row,prompt_ids=None,text=None),proc)


class Chain(T["Chain"]):
    def __init__(self,folder,values):
        v,end = s["negative"](values.study,values.root,values.pin,values.replay()["evidence_sha256"])
        self.study,self.root = Fixture(values.study,v,end),folder
        self.root.mkdir()
        self.plan = self.study.plan({"k32":"b"*64})
        self.pin = self.previous = digest(encode(self.plan))
        write(folder/"plan.json",encode(self.plan))

    def emit(self,i,ids=None,edit=None,change=2):
        def patch(row,t):
            t.update(binary_sha256="b"*64,spawn_ns=t["spawn_ns"]+60*10**9)
            convert(row,*s["E"]["SCHEDULE"][i],change=change)
            if edit:
                edit(row,t)
        F["Records"].emit(self,i,ids,patch)


class Evidence(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        keys = T["Chain"](self.root/"k",F["FixtureStudy"]())
        for i in range(3):
            keys.emit(i,V["anchors"]("sham"))
        self.values = keys.child(self.root/"v")
        for i in (0,1):
            self.values.emit(i)

    def start(self):
        self.values.emit(2,V["anchors"]("sham"))
        return Chain(self.root/"q",self.values)

    def test_complete_and_redacted(self):
        q = self.start()
        for i in range(9):
            q.emit(i)
        report = q.study.seal(q.root,q.pin,self.root/"copy")
        self.assertEqual(report,q.study.replay(self.root/"copy",q.pin,report["evidence_sha256"]))
        self.assertTrue(report["complete"])
        self.assertFalse(report["assisted"] or report["timing_eligible"] or report["release_qualified"]
                         or report["eligible_for_unseen"] or report["hardware_visits_measured"])
        self.assertEqual([r["correct_positions"] for r in report["cases"]],[6,6,8,7,7,8,8,8,8])
        self.assertEqual([t["comparison"]["first_difference"] for t in report["triplets"]],[42,48,57])
        self.assertEqual(report["triplets"][0]["comparison"]["first_attention_difference"],2)
        self.assertEqual(report["triplets"][0]["resource_observations"][2]["carry_owned"],10321920)
        self.assertEqual(report["parent_pin"],self.values.pin)
        for i in range(9):
            row = s["parse"]((self.root/f"copy/{i:02}.result.json").read_bytes())
            self.assertIsNone(row["prompt_ids"])
            self.assertIsNone(row["text"])
        with self.assertRaises(ValueError):
            q.study.replay(q.root,q.pin,"8"*64)

    def test_parent_restrictions(self):
        with self.assertRaises(ValueError):
            Chain(self.root/"no",self.values)
        self.values.emit(2)
        for i in range(3,9):
            self.values.emit(i)
        with self.assertRaises(ValueError):
            Chain(self.root/"no",self.values)

    def test_resource_negative_is_not_mechanistic(self):
        def unsafe(row,t):
            t["samples"][0]["rows"]["TOTAL"]["wired_bytes"] = t["sampled_peak_bytes"] = 12<<30
        self.values.emit(2,V["anchors"]("sham"),unsafe)
        with self.assertRaises(ValueError):
            Chain(self.root/"no",self.values)

    def test_stale_earlier_branch(self):
        q = self.start()
        q.emit(0,edit=lambda row,t:change_plane(row,"final",18))
        self.assertEqual(q.replay()["failures"][0]["codes"],["prior_state_drift"])

    def test_post_stop_control_change(self):
        q = self.start()
        q.emit(0)
        q.emit(1,edit=lambda row,t:row["token_ids"].__setitem__(63,23))
        self.assertEqual(q.replay()["failures"][0]["codes"],["anchor_drift"])

    def test_negative_seals_and_stops(self):
        q = self.start()
        q.emit(0)
        q.emit(1)
        q.emit(2,V["anchors"]("sham"),change=None)
        r = q.study.seal(q.root,q.pin,self.root/"stop")
        self.assertTrue({"no_attention_effect","birch_not_recovered","incomplete_answer"}
                        <= set(r["failures"][0]["codes"]))
        self.assertEqual(r["pending"],list(range(3,9)))
        self.assertEqual(r["cases"][2]["token_ids"],V["anchors"]("sham"))
        q.emit(3)
        with self.assertRaisesRegex(ValueError,"continued after failure"):
            q.replay()

    def test_unaccounted_retention(self):
        q = self.start()
        q.emit(0)
        q.emit(1,edit=lambda row,t:row["question_precision"].update(
                boundary_mlx_active_bytes=(2<<30)+R["PLANE"]))
        self.assertEqual(q.replay()["failures"][0]["codes"],["possible_retained_plane"])

    def test_peak(self):
        q = self.start()
        q.emit(0,edit=lambda row,t:row["question_precision"].update(mlx_prefill_peak_bytes=12<<30))
        self.assertEqual(q.replay()["failures"][0]["codes"],["high_water"])

    def test_losing_elm(self):
        q = self.start()
        q.emit(0)
        q.emit(1)
        q.emit(2,q.study.correct("sham",7))
        r = q.replay()
        self.assertEqual(r["cases"][2]["correct_positions"],7)
        self.assertIn("supplemental_retention_hold",r["cases"][2]["failures"])

    def test_selector(self):
        def observe(command,env,stdin):
            return env
        fake = SimpleNamespace(Popen=observe)
        wrapped = s["bind"](s["invoke"],subprocess=fake)
        for mode in V["MODES"]:
            self.assertEqual(wrapped([],env=dict(OS_EARLY_KEYS=mode),stdin=-1),dict(OS_QUESTION_PRECISION=mode))
        for env in ({},dict(OS_EARLY_KEYS="x"),dict(OS_EARLY_KEYS="shadow",OS_TAIL_VALUES="shadow"),
                    dict(OS_EARLY_KEYS="reference",OS_QUESTION_PRECISION="bf16")):
            with self.assertRaises(ValueError):
                wrapped([],env=env,stdin=-1)


class Layout(unittest.TestCase):
    def setUp(self):
        self.rows = [convert(F["helpers"]["fixture"]("sham",mode),"sham",mode) for mode in V["MODES"]]

    def test_extent_and_no_lookahead(self):
        self.assertEqual(R["CARRY"],10321920)
        self.assertEqual(R["PLANE"],4184064)
        self.assertEqual((sum(V["CHUNKS"][:-2]),sum(V["CHUNKS"][:-1])),(30660,32703))
        self.assertTrue(R["compare"]("sham",*self.rows)["same_prefix_to_48"])
        self.assertFalse(R["compare"]("sham",*self.rows[:2])["candidate_checked"])
        with self.assertRaises(ValueError):
            R["compare"]("exchange",*self.rows)
        with self.assertRaises(ValueError):
            V["authorize"]("sham",b"[]")

    def test_false_witness_or_drift(self):
        for i,path,x in [
            (2,("query_row",),32704),(1,("history",),[32641,32704]),(2,("owned_at_decode_bytes",),1),
            (2,("owned_peak_bytes",),40*2*R["PLANE"]),(0,("prefix","active_tokens"),32704),
            (0,("layers",0,"selected",0),h("missing")),(1,("layers",1,"output"),h("drift")),
            (2,("layers",0,"query"),h("query")),(2,("layers",2,"current",1),h("bad")),
            (2,("layers",4,"captured",1),h("miss")),(2,("layers",10,"layer"),False),
            (2,("layers",39,"packed",0),h("last")),(2,("layers",5,"selected",1),h("missing"))]:
            with self.subTest(path=path),self.assertRaises(ValueError):
                rows = deepcopy(self.rows)
                p = rows[i]["question_precision"]
                for key in path[:-1]:
                    p = p[key]
                p[path[-1]] = x
                R["compare"]("sham",*rows)

    def test_rehashed_negative(self):
        for i,stage,j in ((1,"final",24),(2,"prefill",5),(2,"prefill",17),(2,"final",5)):
            with self.subTest(index=i,plane=j),self.assertRaises(ValueError):
                rows = deepcopy(self.rows)
                change_plane(rows[i],stage,j)
                R["compare"]("sham",*rows)
        x = self.rows[-1]["question_precision"]
        x["prefix"]["planes"][239] = h("edited prefix")
        x["prefix"] = V["kv"]["mark"]("k32",V["PROMPTS"]["sham"],32703,32703,x["prefix"]["planes"])
        with self.assertRaisesRegex(ValueError,"earlier prompt cache"):
            R["compare"]("sham",*self.rows)

    def test_no_covert_retry_or_protected_inputs(self):
        helper = (HERE/"Carry.swift.in").read_text()
        self.assertIn("asData(access: .copy)",helper)
        self.assertIn("saved[index] = nil",helper)
        self.assertIn("Memory.activeMemory",helper)
        self.assertEqual(helper.count("MLXFast.scaledDotProductAttention("),1)
        self.assertNotIn("[MLXArray",helper)
        self.assertFalse(any(word in helper for word in ("Birch","Elm","Hazel","sham","151645","151643","token_ids")))
        self.assertIn("x[.ellipsis, history, 0...] = MLXArray(payload",helper)
        self.assertIn("let selected = [k,v].map",helper)

    def test_optional_stage(self):
        if PARENT is None:
            self.skipTest("optional --parent with original K32 source")
        orig,raw = s["O"]["stage"]["render"]("k32",PARENT)
        self.assertEqual(digest(raw),S["base"]["ORDER"])
        new,receipt = S["render"](PARENT)
        self.assertEqual(digest(receipt),s["STAGE"])
        self.assertEqual(s["parse"](receipt)["prompts"],{"32704/"+k:v for k,v in V["PROMPTS"].items()})
        allowed = {S["READER"],S["SESSION"],s["O"]["stage"]["COMMAND"]}
        self.assertEqual({k for k in orig if orig[k]!=new[k]},allowed)
        before,after = [p[S["READER"]].decode() for p in (orig,new)]
        for text in (before,after):
            self.assertIn("write(keys, 0, 32)\n        write(values, 3, 64)",text)
        self.assertEqual(before.split("override func update(keys:")[1].split("final class PromptReader")[0],
                         after.split("override func update(keys:")[1].split("final class PromptReader")[0])
        self.assertIn("if start == 32703 { return question.attend",after)
        self.assertIn("try carry.boundary()",after)
        with self.assertRaises(ValueError):
            S["reader"](before.replace("packed.map","changed.map"),runpy.run_path(
                str(HERE.parent/"ProjectActiveKV/stage.py")))


if __name__=="__main__":
    p = ArgumentParser(add_help=False)
    p.add_argument("--parent",type=Path)
    a,rest = p.parse_known_args()
    PARENT = a.parent
    unittest.main(argv=[__file__,*rest])
