"""CPU rehearsal of disjoint registrations and negative replay checks. No device calls."""
from argparse import ArgumentParser
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
p = runpy.run_path(str(HERE/"panel_check.py"))
s,g,stage,enc,sha = (p[k] for k in ("s","g","stage","encode","digest"))
prior = runpy.run_path(str(HERE/"screen_test.py"))
sample = runpy.run_path(str(HERE.parent/"ProjectG32Check/g32_test.py"))["sample"]
native = runpy.run_path(str(HERE.parent/"ProjectNativeRange/range_test.py"))


def first(root,arm="k32",loss=False):
    root.mkdir()
    if arm=="native":
        study = native["a"]["Study"](TOKENIZER)
        pin = native["fixture"](root,study,{3:"format"} if loss else {})
    else:
        study = s["Screen"](TOKENIZER,arm)
        pin = prior["synthetic"](root,study,{3:"labels"} if loss else {})
    return root,pin,study.replay(root,pin)["evidence_sha256"]


def fill(root,study,count=None,change=None):
    pins = {k:("a" if k=="g64" else "b")*64 for k in study.groups}
    plan = study.plan(pins)
    root.mkdir()
    raw = enc(plan)
    previous = pin = sha(raw)
    (root/"plan.json").write_bytes(raw)
    for j in plan["jobs"][:count]:
        i,key = j["index"],j["group"]
        stimulus,case,_,_ = study.data[j["n"],j["name"]]
        answer = " ".join(case["expected"])
        if i==1 and change=="format":
            answer = "Answer: "+answer
        ids = study.tok.encode(answer,add_special_tokens=False).ids
        ids += [151645]*(64-len(ids))
        if i==0 and change=="tail":
            ids[-1] = 13
        row = dict(engine="oscilla-cpp-metal",prefill="mlx",kv_bits=4,
                   kv_group_size=s["WIDTHS"].get(key,64),kv_allocated_bytes=j["allocated"],
                   dense_prefill=False,split_prefill=False,grouped_prefill=False,
                   prefill_step=2048,reused_tokens=0,split_projections=0,overlapped_attention=0,
                   prompt_ids=json.loads(stimulus),token_ids=ids,text=study.tok.decode(ids),
                   ttft_s=1,first_text_s=1.01,decode_tps=63,phys_footprint_peak_bytes=1<<30,resident_bytes=1<<30)
        if i==0 and change=="prompt":
            row["prompt_ids"][14050] += 1
        if key=="native":
            row.update(position_scope=study.scope,cache_identity=study.scope+"/"+j["prompt_file_sha256"])
        raw = g["swift"](row)+b"\n"
        trace = dict(index=i,command=j["command"],binary_sha256=pins[key],previous_sha256=previous,
                     checkpoint_sha256=j["checkpoint"],preflight_swapouts=0,
                     power_start="AC Power",power_end="AC Power",swapouts=0,elapsed_s=3.1,wall_s=3.1,
                     attempted=3,samples=[sample(t,11<<30) for t in (1,2,3)],missed=[],exit_poll=False,
                     result_sha256=sha(raw),sampled_peak_bytes=11<<30,
                     spawn_ns=study.after+(i+1)*4_000_000_000)
        (root/f"{i:02}.attempt.json").write_bytes(enc(dict(plan=pin,index=i,previous=previous)))
        (root/f"{i:02}.result.json").write_bytes(g["substitute"](raw,row,g["EMPTY"]))
        (root/f"{i:02}.trace.json").write_bytes(enc(trace))
        previous = sha(enc(trace))
    return root,pin


class Reserved(unittest.TestCase):
    def test_stage(self):
        for key in stage["BINS"]:
            seen=set()
            for confirm in (False,True):
                files,raw=stage["render"](key,confirm)
                meta=json.loads(raw)
                prompts=set(meta["prompts"].values())
                self.assertEqual(len(prompts),4 if confirm else 16)
                self.assertFalse(prompts&seen)
                seen.update(prompts)
                self.assertEqual(sha(raw),p["STAGES"][key][confirm])
                if key=="native":
                    self.assertEqual(meta["position_scope"],p["NATIVE_SCOPES"][confirm])
                if key=="g64":
                    base = runpy.run_path(str(HERE.parent/"ProjectG32Host/stage.py"))
                    original=base["render"](64)[0]
                    self.assertEqual({k for k in files if files[k]!=original[k]},{base["COMMAND"]})

    def test_controls(self):
        study = p["Study"](TOKENIZER)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path,pin=fill(root/"control",study)
            r=study.replay(path,pin)
            self.assertEqual(r["totals"]["g64"]["exact"],16)
            self.assertEqual(len(r["documents"]["g64"]),4)
            self.assertFalse(r["paired_quality_preserved"])
            self.assertFalse(r["release_qualified"])
            bad,pin=fill(root/"bad",study,1,"prompt")
            with self.assertRaises(ValueError):
                study.replay(bad,pin,True)

    def test_eligibility(self):
        with self.assertRaises(ValueError):
            p["Study"](TOKENIZER,confirmation=True)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            loss = first(root/"fail",loss=True)
            with self.assertRaisesRegex(ValueError,"nine-pair"):
                p["Study"](TOKENIZER,loss,confirmation=True)
            ok = first(root/"ok")
            with self.assertRaises(ValueError):
                p["Study"](TOKENIZER,ok)
            with self.assertRaises(ValueError):
                p["Study"](TOKENIZER,(*ok[:2],"c"*64),confirmation=True)

    def test_repeat_controls(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            controls=p["Study"](TOKENIZER)
            folder,pin=fill(root/"control",controls)
            receipt = controls.replay(folder,pin)["evidence_sha256"]
            run=p["Study"](TOKENIZER,first(root/"ok"),(folder,pin,receipt))
            path,pin=fill(root/"paired",run)
            review=run.replay(path,pin)
            self.assertEqual(review["processes"],32)
            self.assertTrue(review["paired_quality_preserved"])
            path,pin=fill(root/"change",run,2,"tail")
            with self.assertRaisesRegex(ValueError,"control IDs"):
                run.replay(path,pin,True)

    def test_native_confirmation(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            run=p["Study"](TOKENIZER,first(root/"seen","native"),confirmation=True)
            path,pin=fill(root/"pass",run)
            review=run.replay(path,pin)
            self.assertEqual(review["totals"]["native"]["fields"],24)
            self.assertTrue(review["paired_quality_preserved"])
            path,pin=fill(root/"failure",run,change="format")
            review=run.replay(path,pin)
            self.assertEqual(review["totals"]["native"]["correct"],24)
            self.assertFalse(review["paired_quality_preserved"])
            self.assertEqual(review["failures"],[dict(name="reserved_16",quality_loss=True)])


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--tokenizer",required=True,type=Path)
    TOKENIZER = cli.parse_args().tokenizer
    unittest.main(argv=["panel_test"])
