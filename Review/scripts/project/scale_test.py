"""Replay positive and negative cases for each synthetic capacity wave."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

here = Path(__file__).resolve().parent
api = runpy.run_path(str(here/"scale.py"))
emit = api["emit"]
counters = runpy.run_path(str(here/"report_test.py"))["counters"]
binary = "a"*64


def setUpModule():
    global tok, prompts, meta, pin
    tok = api["work"]["tokenizer"](TOKENIZER)
    prompts, meta, pin = api["make"](tok)


def fake(root,wave):
    plan = api["layout"](wave,binary,pin)
    (root/"plan.json").write_bytes(emit(plan))
    for i,(n,turns,mode) in enumerate(api["WAVES"][wave]):
        stem = f"trial-{i:02}"
        out = root/stem
        out.mkdir()
        rows, slots = [], {}
        for j in range(n*turns):
            name = f"s{j%n}r{j//n}"
            case = meta[name]
            budget = api["geometry"](n,mode,j)
            reject = budget["status"]=="deferred"
            digest = None if reject else sha256(name.encode()).hexdigest()
            answer = tok.encode(" ".join(case["expected"]),add_special_tokens=False).ids
            if not reject and mode!="serial":
                slots[str(j%n)] = digest
            row = dict(run=f"{stem}-{j}", case=name, route="scale-"+mode, size=8192,
                       slot=j%n, slots=n, sequence=j, round=j//n, rounds=turns, audit=True,
                       prompt_sha256=case["sha256"], cache_sha256=digest, initialize_s=.7,
                       ids=[] if reject else answer+[151645]*(64-len(answer)),
                       entry_from_spawn_s=.1,request_from_spawn_s=1+j*2,wall_s=1.9,
                       ttft_s=None if reject else .28,visible_s=None if reject else .32,
                       total_s=None if reject else 1.7,peak_mlx_bytes=400,
                       retained_sha256=None,**budget)
            rows.append(row)
            if reject:
                break
        rows[-1]["retained_sha256"] = slots
        sample = dict(seconds=1.1, rows={"TOTAL":counters(101,90),"mapped file":counters(11,80)})
        clock = len(rows)*2+1.1
        trace = dict(command=plan["schedule"][i],power_start="AC Power",power_end="AC Power",
                     samples=[sample],attempted=1,missed=[],swapouts=0,elapsed_s=clock,
                     wall_s=clock,binary_sha256=binary,sampled_peak_bytes=170)
        (out/"trace.json").write_bytes(emit(trace))
        (out/"results.jsonl").write_bytes(b"".join(map(emit,rows)))
    return sha256(emit(plan)).hexdigest()


class Scale(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        swap = patch.dict(api["replay"].__globals__,{"make":lambda t:(prompts,meta,pin)})
        swap.start()
        self.addCleanup(swap.stop)

    def test_input(self):
        self.assertEqual(pin,"bce7b45471fe27c4464baaa05fe7ca56150e1248d7bce315b02bfd872cb901e0")
        self.assertEqual(len(meta),16)
        seq = [json.loads(prompts[v["path"]]) for v in meta.values()]
        for i,a in enumerate(seq):
            self.assertEqual(len(a),8192)
            for b in seq[:i]:
                self.assertEqual(api["work"]["common"](a,b),6144)

    def test_budget(self):
        f = api["geometry"]
        self.assertEqual(f(8,"independent",6)["held_bytes"],2406481920)
        self.assertEqual(f(8,"independent",6)["required_bytes"],2925527040)
        self.assertEqual(f(8,"shared",7)["retained_bytes"],(6144+8*2560)*46080)
        self.assertEqual(f(8,"shared",8)["required_bytes"],(6144+10*2560)*46080)
        self.assertEqual(f(8,"provisioned",15)["retained_bytes"],8*8704*46080)
        self.assertEqual(f(8,"serial",15)["retained_bytes"],0)

    def test_full_first(self):
        h = fake(self.root,"first")
        r = api["replay"](self.root,h,tok)
        self.assertEqual((r["correct"],r["completed"]),(51,51))
        self.assertEqual(r["matched_ids"],36*64)
        self.assertEqual(r["matching_caches"],36)
        self.assertEqual([t["completed"] for t in r["trials"] if t["deferred"]],[6])
        self.assertEqual(r["comparisons"][-1]["fraction_prefix_saved"],.875)
        self.assertEqual(r["comparisons"][-1]["storage_saved_bytes"],1890<<20)
        self.assertEqual(r,api["replay"](self.root,h,tok,r["evidence_sha256"]))
        with self.assertRaises(ValueError):
            api["replay"](self.root,h,tok,"0"*64)
        with self.assertRaises(ValueError):
            api["replay"](self.root,"f"*64,tok)
        (self.root/"trial-33").mkdir()
        with self.assertRaises(ValueError):
            api["replay"](self.root,h,tok)

    def test_replacements_and_rejections(self):
        h = fake(self.root,"replace")
        out = api["replay"](self.root,h,tok)
        self.assertEqual((out["correct"],out["completed"]),(90,90))
        self.assertEqual(out["matched_ids"],60*64)
        data = self.root/"trial-00/results.jsonl"
        original = data.read_bytes()
        for idx,key,v in ((0,"sequence",False),(0,"round",1),(0,"required_bytes",0),
                          (1,"held_bytes",0),(1,"reused",0),(1,"retained_bytes",0),
                          (2,"prefix_used",0),(3,"ttft_s",True),(4,"request_from_spawn_s",1),
                          (5,"slot",0),(6,"audit",False),(7,"status","deferred"),
                          (8,"budget_bytes",4096<<20),(8,"cache_bytes",1),
                          (9,"cache_sha256","7"*64),(10,"visible_s",None),
                          (11,"entry_from_spawn_s",.3),(15,"retained_sha256",{})):
            with self.subTest(idx=idx,key=key), self.assertRaises(ValueError):
                rows = [json.loads(line) for line in original.splitlines()]
                rows[idx][key] = v
                data.write_bytes(b"".join(map(emit,rows)))
                api["replay"](self.root,h,tok)
        for bad in ([90]*6,tok.encode(api["tickets"][-1],add_special_tokens=False).ids):
            rows = [json.loads(line) for line in original.splitlines()]
            rows[0]["ids"][-6:] = bad
            data.write_bytes(b"".join(map(emit,rows)))
            with self.assertRaises(ValueError):
                api["replay"](self.root,h,tok)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer",required=True,type=Path)
    TOKENIZER = ap.parse_args().tokenizer
    unittest.main(argv=[__file__])
