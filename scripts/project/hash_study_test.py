"""CPU-only order, publication extent, cache and timing tests for the restart pairs."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import runpy
import tempfile
import unittest
from unittest.mock import patch

here = Path(__file__).resolve().parent
api = runpy.run_path(str(here/"hash_study.py"))
emit = api["work"]["encoded"]
binaries = {"serial":"9"*64,"parallel":"2"*64}


def setUpModule():
    global tok, index, fixture
    tok = api["work"]["tokenizer"](TOKENIZER)
    index = api["verify"]["fixture"](tok,api["work"]["FROZEN"])
    fixture = runpy.run_path(str(here/"report_test.py"),init_globals=dict(tok=tok,index=index))


def build(root,n):
    plan = api["layout"](n,binaries)
    raw = api["encode"](plan)
    (root/"plan.json").write_bytes(raw)
    for writer,steps in plan["blocks"].items():
        path = root/writer
        path.mkdir()
        with patch.dict(fixture["api"]["PHASES"],{"hash":[s[1:] for s in steps]}):
            rows,traces = fixture["synthetic"](n,"hash")
        for i,(r,t,s) in enumerate(zip(rows,traces,steps,strict=True)):
            kind,mode,_ = s
            stem = f"{writer}-{i:02}"
            r["run"] = stem+"-0"
            if mode=="restored":
                v = 1.10 if kind=="serial" else .96
                r.update(visible_s=v,ttft_s=v-.03,spawn_visible_s=v+.5)
            t.update(binary_sha256=binaries[kind],power_start="AC Power",power_end="AC Power",
                     attempted=1,missed=[])
            (path/(stem+".trace.json")).write_bytes(emit(t))
        (path/"results.jsonl").write_bytes(b"".join(map(emit,rows)))
    return sha256(raw).hexdigest()


class Study(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        swap = patch.dict(api["verify"],{"fixture":lambda *args:index})
        swap.start()
        self.addCleanup(swap.stop)

    def test_both_sizes(self):
        for n in (8192,32704):
            path = self.root/str(n)
            path.mkdir()
            pin = build(path,n)
            result = api["replay"](path,pin,tok)
            self.assertEqual(result["matched_ids"],14*64)
            self.assertEqual(result["correct_tasks"],20)
            self.assertEqual(result["parallel_wins"],6)
            self.assertTrue(result["eligible_for_next_screen"])
            self.assertFalse(result["release_qualified"])
            self.assertEqual(result,api["replay"](path,pin,tok,result["evidence_sha256"]))
            with self.assertRaises(ValueError):
                api["replay"](path,pin,tok,"0"*64)
            with self.assertRaises(ValueError):
                api["replay"](path,"0"*64,tok)

    def test_profile_order(self):
        pin = build(self.root,8192)
        with self.assertRaises(ValueError):
            api["layout"](8192,dict.fromkeys(binaries,"a"*64))
        p = self.root/"parallel/parallel-00.trace.json"
        original = p.read_bytes()
        for changes in (dict(command=["fresh","baseline"]),dict(binary_sha256=binaries["serial"]),
                        dict(power_start="Battery Power"),dict(power_end="Battery Power"),
                        dict(samples=[]),dict(swapouts=1)):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                p.write_bytes(emit(dict(json.loads(original),**changes)))
                api["replay"](self.root,pin,tok)
        p.write_bytes(original)
        (self.root/"serial/serial-10.trace.json").write_bytes(original)
        with self.assertRaises(ValueError):
            api["replay"](self.root,pin,tok)

    def test_failed_proof(self):
        pin = build(self.root,8192)
        p = self.root/"serial/results.jsonl"
        original = p.read_bytes()
        for i,k,v in ((0,"archive_write_bytes",100),(1,"prompt_sha256","1"*64),(2,"cache_sha256","1"*64),
                      (3,"restored_tokens",1),(3,"fingerprint_s",0),(3,"restore_s",.83),
                      (4,"route","fallback"),(5,"reused",0),(6,"sequence",False),
                      (7,"archive_read_bytes",52),(8,"wall_s",0),(9,"cache_bytes",60)):
            with self.subTest(i=i,k=k),self.assertRaises(ValueError):
                rows = [json.loads(a) for a in original.splitlines()]
                rows[i][k] = v
                p.write_bytes(b"".join(map(emit,rows)))
                api["replay"](self.root,pin,tok)
        rows = [json.loads(a) for a in original.splitlines()]
        rows[3]["ids"][-1] = 99
        p.write_bytes(b"".join(map(emit,rows)))
        with self.assertRaises(ValueError):
            api["replay"](self.root,pin,tok)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer",type=Path,required=True)
    TOKENIZER = p.parse_args().tokenizer
    unittest.main(argv=[__file__])
