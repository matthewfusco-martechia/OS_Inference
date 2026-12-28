"""Exercise every one-ID tail, forced continuation, layout miss and receipt."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

here = Path(__file__).resolve().parent
api = runpy.run_path(str(here/"boundary_run.py"))
emit = api["work"]["encoded"]
binary = "7"*64


def setUpModule():
    global tok,index,fixture
    tok = api["work"]["tokenizer"](TOKENIZER)
    index = api["inputs"](tok)
    fixture = runpy.run_path(str(here/"report_test.py"),init_globals=dict(tok=tok,index=index))


def create(root,n):
    raw = api["encode"](api["layout"](n,binary))
    (root/"plan.json").write_bytes(raw)
    for phase,specs in api["schedules"].items():
        out = root/phase
        out.mkdir()
        with patch.dict(fixture["api"]["PHASES"],{phase:specs}):
            rows,traces = fixture["synthetic"](n,phase)
        for r in rows:
            r["run"] = r["run"].removeprefix(f"{n}-")
        (out/"results.jsonl").write_bytes(b"".join(map(emit,rows)))
        for i,t in enumerate(traces):
            t.update(binary_sha256=binary,power_start="AC Power",power_end="AC Power",
                     attempted=1,missed=[])
            (out/f"{phase}-{i:02}.trace.json").write_bytes(emit(t))
    return sha256(raw).hexdigest()


class Study(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        fake = patch.dict(api["replay"].__globals__,dict(inputs=lambda *args:index))
        fake.start()
        self.addCleanup(fake.stop)

    def test_coverage(self):
        for n in api["SIZES"]:
            out = self.root/str(n)
            out.mkdir()
            h = create(out,n)
            result = api["replay"](out,h,tok)
            self.assertEqual(result["matching_caches"],10)
            self.assertEqual(result["matched_ids"],640)
            self.assertEqual(result["correct"],13)
            self.assertEqual(len([t for t in result["trials"] if t["processed"]==1]),4)
            self.assertEqual(result,api["replay"](out,h,tok,result["evidence_sha256"]))
            with self.assertRaises(ValueError):
                api["replay"](out,h,tok,"0"*64)
            with self.assertRaises(ValueError):
                api["replay"](out,"1"*64,tok)

    def test_misleading_reuse(self):
        h = create(self.root,8192)
        for phase,j,key,value in (("disk",3,"reused",8192),("disk",3,"archive_read_bytes",50),
                                  ("disk",1,"cache_bytes",8192*46080),("disk",1,"fingerprint_s",0),
                                  ("loaded",1,"processed",2),("loaded",4,"processed",0),
                                  ("loaded",4,"allocated_bytes",1),("controls",1,"length",8192),
                                  ("controls",2,"prompt_sha256","1"*64)):
            f = self.root/phase/"results.jsonl"
            raw = f.read_bytes()
            with self.subTest(j=j,key=key),self.assertRaises(ValueError):
                rows = [json.loads(line) for line in raw.splitlines()]
                rows[j][key] = value
                f.write_bytes(b"".join(map(emit,rows)))
                api["replay"](self.root,h,tok)
            f.write_bytes(raw)

    def test_after_stop_and_kv(self):
        h = create(self.root,32768)
        f = self.root/"disk/results.jsonl"
        rows = [json.loads(line) for line in f.read_bytes().splitlines()]
        rows[2]["ids"][-1] = 99
        rows[1]["cache_sha256"] = "9"*64
        f.write_bytes(b"".join(map(emit,rows)))
        result = api["replay"](self.root,h,tok)
        self.assertEqual(len(result["differences"]),2)
        self.assertEqual(result["matched_ids"],639)
        self.assertEqual(result["matching_caches"],9)
        self.assertFalse(result["release_qualified"])


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer",required=True,type=Path)
    TOKENIZER = ap.parse_args().tokenizer
    unittest.main(argv=[__file__])
