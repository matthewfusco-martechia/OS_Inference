"""Offline verification of the position policy and a simulated full trial. No hardware calls."""
from argparse import ArgumentParser
from pathlib import Path
import json
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
a = runpy.run_path(str(HERE/"range_check.py"))
s,g,st = (a[k] for k in ("s","g","st"))
enc,sha = a["encode"],a["digest"]


def fixture(root,study,changes=None,count=18):
    pins = {64:study.parent["registered_cli"]["64"],"native":"d"*64}
    plan = study.plan(pins,study.parent["objects"])
    raw = enc(plan)
    pin = previous = sha(raw)
    (root/"plan.json").write_bytes(raw)
    for j in plan["jobs"][:count]:
        i,n,name,key = (j[k] for k in ("index","n","name","group"))
        change = (changes or {}).get(i)
        k, = [item["index"] for item in study.parent["jobs"]
              if (item["n"],item["name"],item["group"])==(n,name,64)]
        row,t = [json.loads((s["EVIDENCE"]/f"{k:02}.{m}.json").read_bytes()) for m in ("result","trace")]
        row["prompt_ids"] = json.loads(study.data[n,name][0])
        if key=="native":
            row.update(position_scope=st["SCOPE"],cache_identity=st["SCOPE"]+"/"+j["prompt_file_sha256"])
            case = study.data[n,name][1]
            if name in study.lib["NAMES"]:
                values = case["expected"]
            else:
                codes,order = study.lib["quality"]["prior"]["records_for_seed"](case["seed"])
                values = [codes[t] for t in order]
            ids = study.tok.encode(("ACTIVE " if change=="format" else "")+" ".join(values),
                                   add_special_tokens=False).ids
            row["token_ids"] = ids+[151645]*(64-len(ids))
            row["ttft_s"] -= .01
        t.update(index=i,previous_sha256=previous,command=j["command"],checkpoint_sha256=j["checkpoint"],
                 spawn_ns=(i+1)*100_000_000_000,binary_sha256=pins[key])
        if change=="profile":
            t["checkpoint_sha256"] = plan["checkpoint"]
        if change=="flag":
            t["command"] = t["command"][:-2]
        if change=="scope":
            row["position_scope"] = "0"*64
        if change=="cache":
            row["cache_identity"] = plan["jobs"][-1]["prompt_file_sha256"]
        if change=="reuse":
            row["reused_tokens"] = 2048
        if change=="tail":
            row["token_ids"][-1] = 12 if row["token_ids"][-1]!=12 else 13
        row["text"] = study.tok.decode(row["token_ids"])
        raw = g["swift"](row)+b"\n"
        t["result_sha256"] = sha(raw)
        (root/f"{i:02}.attempt.json").write_bytes(enc(dict(plan=pin,index=i,previous=previous)))
        (root/f"{i:02}.result.json").write_bytes(g["substitute"](raw,row,g["EMPTY"]))
        (root/f"{i:02}.trace.json").write_bytes(enc(t))
        previous = sha(enc(t))
    return pin


class Range(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = a["Study"](TOKENIZER)

    def test_scoped(self):
        h = runpy.run_path(str(st["ROOT"]/"Research/ProjectG32Host/stage.py"))
        control,old = h["render"](64)
        native,new = st["render"]()
        self.assertEqual(sha(new),a["RECEIPT"])
        self.assertEqual(sha(old),st["CONTROL"])
        cpp = h["CORE"]+"Engine.cpp"
        self.assertEqual({k for k in native if native[k]!=control[k]},
                         {cpp,h["PROMPT"],h["COMMAND"],h["CORE"]+"include/OscillaEngine.h"})
        self.assertEqual(json.loads(new)["model"],self.study.native_assets["inputs_sha256"])
        self.assertEqual(json.loads(new)["prompts"],json.loads(old)["prompts"])
        for f in (cpp,h["PROMPT"],h["COMMAND"]):
            self.assertIn(st["SCOPE"],native[f].decode())
        text = native[h["PROMPT"]].decode()
        self.assertIn("prompt.count + limit <= 32768",text)
        self.assertIn("let extended = true",text)
        self.assertIn("promptCache = packed.map { ChunkKVCache($0) }",text)
        self.assertIn("guard reused == 0",text)
        native_cpp = native[cpp].decode()
        for part in ("m->consumed","c.yarn_factor == 1.0f","count + limit <= 32768",
                     "std::equal(permitted.begin(), permitted.end(), prompt)","permitted.swap(m->authorized)"):
            self.assertIn(part,native_cpp)
        self.assertIn("m->authorized.clear()",native_cpp)
        self.assertIn("--native-range",native[h["COMMAND"]].decode())

    def test_full(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pin = fixture(root,self.study)
            review = self.study.replay(root,pin)
            self.assertTrue(review["passed_both_screens"])
            self.assertEqual(review["archive_long_control_ids_verified"],512)
            self.assertEqual(review["long"]["control"]["correct"],28)
            self.assertEqual(review["long"]["candidate"]["correct"],48)
            self.assertFalse(review["release_qualified"])
            self.assertFalse(self.study.replay(root,pin,True)["eligible_for_unseen"])
            plan = self.study.registered(root,pin)
            plan["native_inputs"]["config.json"] = plan["inputs"]["config.json"]
            raw = enc(plan)
            (root/"plan.json").write_bytes(raw)
            with self.assertRaises(ValueError):
                self.study.registered(root,sha(raw))

    def test_invalid(self):
        for mode in ("profile","flag","scope","cache","reuse"):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                root = Path(tmp)
                pin = fixture(root,self.study,{1:mode},2)
                with self.assertRaises(ValueError):
                    self.study.replay(root,pin,True)

    def test_preserve_failures(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pin = fixture(root,self.study,{0:"tail",3:"format"},4)
            review = self.study.replay(root,pin,True)
            self.assertEqual([r["failures"] for r in review["failures"]],[["control_id_drift"],["quality_loss"]])
            self.assertEqual(review["pairs"][1]["lost"],[])
            self.assertTrue(review["pairs"][1]["strict_loss"])
            self.assertFalse(review["eligible_for_unseen"])


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer",type=Path,required=True)
    TOKENIZER=parser.parse_args().tokenizer
    unittest.main(argv=["range_test"])
