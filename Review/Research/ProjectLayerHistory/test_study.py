"""Portable layer-history checks. A local tokenizer enables the registered input check."""
import argparse
from copy import deepcopy
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"study.py"))
R,O,V,D,G,N = (S[k] for k in ("R","O","V","D","g","N"))
encode,write,digest = (S[k] for k in ("encode","write","digest"))
SOURCE = None
TOKENIZER = None
PIN = {"k32":"f"*64}


class Digits:
    def decode(self,ids,skip_special_tokens=True):
        return "".join(str(t-15) if 15<=t<=24 else " " if t==220 else
                       "" if t in (151643,151645) and skip_special_tokens else "_" for t in ids)


class Synthetic(S["Study"]):
    def __init__(self):
        self.lib,self.tok,self.after = O["lib"],Digits(),0
        self.data = {(N,k):(encode([i]*N)[:-1],None,None,None) for i,k in enumerate(S["CASES"])}
        self.codes,self.orders = {},{}
        codes,ids = O["prior"]["records_for_seed"](O["SEED"])
        for name,j in zip(("original","exchange","sham"),(1,7,4),strict=True):
            seq = list(ids)
            seq[1],seq[j] = seq[j],seq[1]
            self.orders[name],self.codes[name] = seq,codes
        self.codes[D],self.orders[D] = O["prior"]["records_for_seed"](R["SEED"])
        self.old = self.order_plan = dict(objects=["2"*64]*20,inputs={},registered_cli={},
            host=self.lib["classic"]["HOST"],checkpoint=R["kv"]["CHECKPOINT"])

    def describe(self,job,row,proc):
        # The capture checks the tiny stand-in against reconstructed IDs in
        # validate(). Here skip only the second check against the real file hash.
        return super().describe(job,dict(row,prompt_ids=None,text=None),proc)

    def perfect(self,case):
        text = " ".join(self.codes[case][j] for j in self.orders[case])
        return [220 if t==" " else int(t)+15 for t in text]+[151645]+[198]*8


def h(*items):
    return digest(encode(items))


def fixture(s,i,ids=None):
    name,mode = S["SCHEDULE"][i]
    changed,enabled = mode=="bf16",mode!="reference"
    prompt = R["PROMPTS"][name]
    if ids is None:
        ids = s.perfect(name) if changed else R["anchor"](name)
    def mark(n):
        planes = [h(n,name,k,changed and k>=6,ids[:-1] if n>N else None) for k in range(240)]
        return R["kv"]["mark"]("k32",prompt,N,n,planes)
    pre = mark(N)
    proof = dict(schema=1,profile="k32",key=32,value=64,checkpoint=R["kv"]["CHECKPOINT"],pitch=33792,
                 prompt_sha256=prompt,prefill=pre,final=mark(N+63),prefix_after_decode=pre["sha256"])
    seam,visits = {},[]
    if enabled:
        visits = [[j,k,1,2] if changed else [j,k,0,0] for j,k in R["BOUNDARIES"]]
        seam = {k:h(name,k) for k in R["SEAM"]}
        for role in ("k","v"):
            seam["selected_"+role] = seam[("raw_" if changed else "rounded_")+role]
        seam["output"] = h(name,mode,"output")
    receipt = dict(schema=1,mode=mode,prompt_sha256=prompt,visits=visits,seam=seam,
            layer_appends=640 if enabled else 0,largest_query=2044 if enabled else 0,
            max_source_bytes=R["LAYER"] if enabled else 0,active_after_prepare=8<<30,mlx_peak_bytes=11<<30)
    return dict(deepcopy(V["ROUTE"]),native_active_rows=N+63,active_kv=proof,layer_history=receipt,
                prompt_ids=None,token_ids=ids,text=None,ttft_s=.5,first_text_s=.501,decode_tps=63,
                callback_ns=[500000000+round(k*1e9/63) for k in range(64)],
                resident_bytes=100,phys_footprint_peak_bytes=120)


def change_plane(row,phase,k):
    proof = row["active_kv"]
    p = proof[phase]
    p["planes"][k] = "3"*64
    proof[phase] = R["kv"]["mark"]("k32",proof["prompt_sha256"],N,p["active_tokens"],p["planes"])
    proof["prefix_after_decode"] = proof["prefill"]["sha256"]


class Results(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.root = self.tmp/"mock"
        self.root.mkdir()
        self.s = Synthetic()
        self.plan = self.s.plan(PIN)
        self.pin = self.previous = digest(encode(self.plan))
        write(self.root/"plan.json",encode(self.plan))

    def attempt(self,i):
        write(self.root/f"{i:02}.attempt.json",encode(dict(plan=self.pin,index=i,previous=self.previous)))

    def emit(self,i,ids=None,change=None):
        job = self.plan["jobs"][i]
        row = fixture(self.s,i,ids)
        row.update(prompt_ids=S["parse"](self.s.data[N,job["name"]][0]))
        meter = dict(dirty_bytes=0,swapped_or_compressed_bytes=0,clean_bytes=100,
                     reclaimable_bytes=0,resident_bytes=100,wired_bytes=0)
        trace = dict(index=i,previous_sha256=self.previous,command=job["command"],binary_sha256=PIN["k32"],
                     checkpoint_sha256=R["kv"]["CHECKPOINT"],preflight_swapouts=0,
                     spawn_ns=(10*i+1)*10**9,power_start="AC Power",power_end="AC Power",
                     elapsed_s=2,wall_s=2,swapouts=0,attempted=2,sampled_peak_bytes=100,missed=[],exit_poll=False,
                     before=dict(cpu_idle_pct=[11,12],gpu_busy_pct=15),
                     samples=[dict(rows={"TOTAL":meter,"mapped file":meter},seconds=t) for t in (.75,1.5)])
        if change:
            change(row,trace)
        row["text"] = self.s.tok.decode(row["token_ids"])
        raw = G["swift"](row)
        trace["result_sha256"] = digest(raw)
        self.attempt(i)
        write(self.root/f"{i:02}.result.json",G["substitute"](raw,row,G["EMPTY"]))
        write(self.root/f"{i:02}.trace.json",encode(trace))
        self.previous = digest(encode(trace))

    def through(self,n):
        for i in range(n):
            self.emit(i)

    def replay(self,**kwargs):
        return self.s.replay(self.root,self.pin,**kwargs)

    def test_second_dictionary_filler_matches_frozen_generator(self):
        from types import SimpleNamespace
        quality = O["lib"]["quality"]
        generate = S["bind"](quality["generate"],PAIRS=(("held_out","dictionary",R["SEED"],True),))
        first = "\n".join(["early"]*(N//2))
        later = "\n".join(["later"]*(N//2))
        seen = []
        class Tokens:
            def encode(self,text,*,add_special_tokens):
                if text in (first,later):
                    seen.append(text==later)
                    ids = [11 if text==first else 22]*N
                elif text.endswith(quality["BASELINE"]+quality["END"]):
                    ids = [1]*11+[9]
                elif text.endswith(quality["REVISION"]+quality["END"]):
                    ids = [2]*11+[9]
                elif text==quality["END"]:
                    ids = [9]
                else:
                    ids = [8]*55 if text[0].isdigit() else [7]
                return SimpleNamespace(ids=ids)
        tok = Tokens()
        records = O["prior"]["records_for_seed"](R["SEED"])
        with patch.object(Path,"read_text",return_value=first+"\n"+later):
            frozen,inputs = generate(tok)
            ids,pos = S["second_document"](tok,records)
            old_ids,old_pos = O["prior"]["prompt"](tok,N,R["SEED"],records=records)
            self.assertEqual(encode(ids)[:-1],inputs["01.ids.json"])
            self.assertEqual(pos,frozen["jobs"][1]["record_starts"])
            self.assertEqual(pos,old_pos)
            self.assertNotEqual(ids,old_ids)
            # Exercise the real call site as well. Synthetic IDs cannot pass the file pin.
            with self.assertRaisesRegex(ValueError,"dictionary drift"):
                S["dictionary"](SimpleNamespace(tok=tok))
        self.assertEqual(seen,[True,True,False,True])
        with patch.object(Path,"read_text",return_value=first+"\n"+first):
            with self.assertRaisesRegex(ValueError,"vocabulary overlap"):
                S["second_document"](tok,records)

    def test_complete_chain_and_real_control_scores(self):
        self.through(12)
        report = self.replay()
        self.assertTrue(report["complete"])
        self.assertFalse(report["release_qualified"] or report["timing_eligible"] or report["eligible_for_unseen"])
        self.assertEqual([r["correct_positions"] for r in report["cases"]],[8,8,8,6,6,8,7,7,8,8,8,8])
        self.assertEqual([r["state"]["stop_index"] for r in report["cases"]],[55]*3+[48,48,55]*2+[55]*3)
        self.assertEqual([r["first_difference_through_stop"] for r in report["cases"][2::3]],
                         [None,42,48,None])
        self.assertTrue(all(t["accepted"] and t["controls_match"] for t in report["triplets"]))
        self.assertEqual(report["triplets"][1]["quality"]["changes"]["official"]["gained"],["Birch","Elm"])
        self.assertEqual(report["triplets"][2]["quality"]["changes"]["official"]["gained"],["Elm"])
        with self.assertRaises(ValueError):
            self.replay(evidence="0"*64)

    def test_dictionary_regression_retained(self):
        self.through(2)
        x = self.s.perfect(D)
        x[21] -= 1
        self.emit(2,x)
        report = self.s.seal(self.root,self.pin,self.tmp/"export")
        self.assertEqual(report["first_failure"]["index"],2)
        self.assertIn("official_loss",report["first_failure"]["codes"])
        self.assertIn("strict_loss",report["first_failure"]["codes"])
        self.assertEqual(report["pending"],list(range(3,12)))
        self.assertEqual([r["correct_positions"] for r in report["cases"]],[8,8,7])
        self.assertEqual(report["stage"],S["STAGE"])
        self.assertTrue(report["triplets"][0]["controls_match"])
        for f in (self.tmp/"export").glob("*.result.json"):
            row = S["parse"](f.read_bytes())
            self.assertIsNone(row["prompt_ids"])
            self.assertIsNone(row["text"])
        self.assertNotIn(str(self.tmp),encode(report).decode())
        self.emit(3)
        with self.assertRaisesRegex(ValueError,"continued after failure"):
            self.replay()

    def test_preserve_control_misses_but_reject_no_gain(self):
        self.through(5)
        self.emit(5,R["anchor"]("sham"))
        result = self.replay()
        self.assertEqual(result["first_failure"]["index"],5)
        self.assertIn("no_positional_gain",result["first_failure"]["codes"])
        self.assertEqual(result["cases"][4]["state"]["stop_index"],48)

    def test_no_lost_original_field_on_net_gain(self):
        x = self.s.perfect("original")
        x[0] -= 1
        q = R["quality"]("original",self.s.grade("original",R["anchor"]("original")),
                          self.s.grade("original",x),x)
        self.assertIn("official_loss",q["quality_holds"])
        self.assertIn("supplemental_retention_hold",q["quality_holds"])
        self.assertIn("correct_prefix_changed",q["quality_holds"])
        x = self.s.perfect("original")
        x[55] = 198
        q = R["quality"]("original",self.s.grade("original",R["anchor"]("original")),
                          self.s.grade("original",x),x)
        self.assertIn("ordinary_stop_changed",q["quality_holds"])

    def test_forced_post_stop_drift(self):
        self.emit(0)
        x = R["anchor"](D)
        x[-1] += 1
        self.emit(1,x)
        result = self.replay()
        self.assertTrue(result["cases"][1]["exact"])
        self.assertIn("anchor_drift",result["first_failure"]["codes"])
        self.assertEqual(result["pending"][0],2)

    def test_rounded_active_drift_after_rehash(self):
        self.emit(0)
        self.emit(1,change=lambda row,t:change_plane(row,"final",239))
        result = self.replay()
        self.assertIn("rounded_active_planes",result["first_failure"]["codes"])
        self.assertEqual(result["cases"][1]["comparison"]["final"]["first"],[39,"VB"])
        self.assertFalse(result["triplets"][0]["controls_match"])

    def test_all_planes_and_earliest_seam(self):
        rows = [fixture(self.s,i) for i in range(3)]
        for phase in ("prefill","final"):
            for k in (0,5,117,239):
                x = deepcopy(rows[1])
                change_plane(x,phase,k)
                R["verify"](x,D,"rounded")
                self.assertTrue(R["compare"](rows[0],x)["state_holds"])
        x = deepcopy(rows[2])
        change_plane(x,"prefill",3)
        self.assertIn("layer_zero_drift",R["compare"](rows[0],x,True)["state_holds"])
        x["layer_history"]["seam"]["query"] = h("different")
        self.assertFalse(R["seam_match"](rows[1],x))
        same = R["compare"](rows[0],rows[0],True)
        self.assertIn("no_state_contrast",same["state_holds"])

    def test_layout_mutations(self):
        for path,value in ((("visits",0,1),2043),(("visits",584,0),39),(("visits",1,3),False),
                           (("visits",0,2),0),(("visits",1,2),4090*1024),(("seam","selected_v"),h("bad")),
                           (("mode",),"rounded"),(("layer_appends",),624),(("largest_query",),32703),
                           (("max_source_bytes",),0),(("active_after_prepare",),15<<30)):
            row = fixture(self.s,2)
            obj = row["layer_history"]
            for p in path[:-1]:
                obj = obj[p]
            obj[path[-1]] = value
            with self.subTest(path=path),self.assertRaises(ValueError):
                R["verify"](row,D,"bf16")
        for k,v in (("reused_tokens",1),("native_active_rows",N+64),("prompt_ids",[]),("kv_group_size",64),
                    ("callback_ns",[5]*64),("first_text_s",1.4)):
            with self.subTest(k=k),self.assertRaises(ValueError):
                R["verify"](dict(fixture(self.s,0),**{k:v}),D,"reference")
        with self.assertRaises(ValueError):
            R["verify"](fixture(self.s,2),"exchange","bf16")

    def test_no_rerun_and_trace_integrity(self):
        self.assertEqual(self.replay(partial=True)["pending"],list(range(12)))
        with self.assertRaises(ValueError):
            self.s.seal(self.root,self.pin,self.tmp/"unfinished")
        self.attempt(0)
        self.assertEqual(self.replay()["first_failure"]["codes"],["interrupted"])
        write(self.root/"00.failure.json",encode(dict(phase="collect",code="resource")))
        self.assertEqual(self.replay()["first_failure"]["codes"],["resource"])
        self.attempt(1)
        with self.assertRaises(ValueError):
            self.replay()

    def test_resource_boundaries(self):
        for mode in S["MODES"]:
            self.assertLessEqual(R["budget"](mode)["required_bytes"],2560<<20)
        self.assertEqual(R["WORDS"],9795502080)
        self.emit(0,change=lambda row,t:row.update(phys_footprint_peak_bytes=12<<30))
        self.assertIn("high_water",self.replay()["first_failure"]["codes"])
        for key,value in (("swapouts",1),("before",dict(cpu_idle_pct=[99,100],gpu_busy_pct=16)),
                          ("power_end","Battery Power"),("preflight_swapouts",1),("index",1)):
            trace = S["parse"]((self.root/"00.trace.json").read_bytes())
            trace[key] = value
            (self.root/"00.trace.json").write_bytes(encode(trace))
            with self.subTest(key=key),self.assertRaises(ValueError):
                self.replay()
            trace = dict(trace,swapouts=0,before=dict(cpu_idle_pct=[11,12],gpu_busy_pct=15),
                         power_end="AC Power",preflight_swapouts=0,index=0)
            (self.root/"00.trace.json").write_bytes(encode(trace))

    def test_registered_public_documents(self):
        if not TOKENIZER:
            self.skipTest("requires the registered tokenizer only")
        with patch("subprocess.Popen",side_effect=AssertionError("external command")):
            study=S["Study"](TOKENIZER)
            plan=study.plan(PIN)
        self.assertEqual(len(plan["jobs"]),12)
        for j,(name,mode) in zip(plan["jobs"],R["SCHEDULE"],strict=True):
            self.assertEqual((j["name"],j["mode"]),(name,mode))
            self.assertEqual(j["prompt_file_sha256"],digest(study.data[N,name][0]))
            self.assertEqual(j["prompt_file_sha256"],R["PROMPTS"][name])
            self.assertEqual(j["anchor_sha256"],O["stamp"](R["anchor"](name)))

    def test_in_memory_source(self):
        if not SOURCE:
            self.skipTest("optional pinned public source sibling")
        stage = runpy.run_path(str(HERE/"stage.py"))
        with patch("subprocess.Popen",side_effect=AssertionError("external command")):
            files,receipt = stage["render"](SOURCE)
            base,_ = stage["original"](SOURCE.resolve())
        self.assertEqual(digest(receipt),S["STAGE"])
        self.assertEqual(S["parse"](receipt)["prompts"],{"32704/"+k:v for k,v in R["PROMPTS"].items()})
        self.assertEqual({Path(k).name for k in files if files[k]!=base[k]},
                         {"Oscilla.swift","Command.swift","PromptReader.swift"})
        code = next(v.decode() for k,v in files.items() if k.endswith("/PromptReader.swift"))
        for fragment in ("let sk = full ? rawK : rk, sv = full ? rawV : rv",
                         "eval([out,k,v] + cache.innerState())","for j in hidden.indices",
                         "for i in blocks.indices","return input.text[32703...]",
                         "let (rk,rv) = cache.update(keys: k, values: v)",
                         "model.nextTokenLogits(rem[text: .newAxis]","guard case .tokens(let tail) = try model.prepare("):
            self.assertEqual(code.count(fragment),1)


if __name__=="__main__":
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--source",type=Path)
    p.add_argument("--tokenizer",type=Path)
    opts,rest = p.parse_known_args()
    SOURCE = opts.source
    TOKENIZER = opts.tokenizer
    unittest.main(argv=["test_study.py",*rest])
