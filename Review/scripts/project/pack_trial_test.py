"""Adversarial offline export tests. No host measurements."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import runpy
import tempfile
import unittest
from unittest.mock import patch

here = Path(__file__).resolve().parent
p = runpy.run_path(str(here/"pack_trial.py"))
views = runpy.run_path(str(here/"scorecard.py"))


class Bundle(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.src = self.folder/"source"
        self.out = self.folder/"evidence"
        self.src.mkdir()
        (self.src/"private.stderr").write_text("private diagnostic\n")

    def data(self,name):
        trial = runpy.run_path(str(here/(name+"_test.py")),init_globals=dict(TOKENIZER=TOKENIZER))
        trial["setUpModule"]()
        return trial

    def check(self,kind,names,plan=None):
        pin = p["freeze"](kind,self.src,self.out,"b"*40,names,TOKENIZER,plan)
        report = p["verify"](self.out,pin,TOKENIZER)
        self.assertFalse(report["release_qualified"])
        view = {"ceiling":"accounting","restart":"reopens","scaling":"waves","layers":"layer_yields",
                "interruption":"decoder","arrivals":"staggered","boundary":"boundaries"}[kind]
        table = "\n".join(views[view](report))
        self.assertIn("| ---",table)
        self.assertNotIn("NaN",table)
        self.assertNotIn("None",table)
        if kind=="arrivals":
            self.assertIn("—",table)
        self.assertFalse((self.out/"private.stderr").exists())
        with self.assertRaises(ValueError):
            p["verify"](self.out,"1"*64,TOKENIZER)
        extra = self.out/"key"
        extra.write_bytes(b"synthetic")
        with self.assertRaises(ValueError):
            p["verify"](self.out,pin,TOKENIZER)
        extra.unlink()
        changed = self.out/"verified.json"
        old = json.loads(changed.read_bytes())
        old["matched_ids"] += 64
        changed.write_bytes(p["encode"](old))
        with self.assertRaises(ValueError):
            p["verify"](self.out,pin,TOKENIZER)

    def test_ceiling(self):
        for n in (8192,32704):
            with self.subTest(size=n):
                self.out = self.folder/("budget"+str(n))
                pin,_,_ = self.data("ceiling")["mock"](self.src,n)
                self.check("ceiling",[str(n)],pin)

    def test_scale(self):
        plan = self.data("scale")["fake"](self.src,"first")
        self.check("scaling",["first"],plan)

    def test_both_writers(self):
        plan = self.data("hash_study")["build"](self.src,8192)
        self.check("restart",["8192"],plan)

    def test_boundary(self):
        plan = self.data("boundary_run")["create"](self.src,16384)
        self.check("boundary",["16384"],plan)

    def test_layers(self):
        _,folders = self.data("layer_chat")["create"](self.src)
        self.check("layers",[f.name for f in folders])

    def test_screen(self):
        _,folders = self.data("arrivals")["fake"](self.src,[f"screen-{j}" for j in range(6)])
        self.check("arrivals",[f.name for f in folders])

    def test_decode_interruption(self):
        case = runpy.run_path(str(here/"decode_chat_test.py"))
        folder = self.src/"8192-decode"
        folder.mkdir()
        files,rows = case["dataset"]()
        for name,val in files.items():
            (folder/name).write_bytes(p["encode"](val))
        (folder/"results.jsonl").write_bytes(b"".join(map(case["work"]["encoded"],rows)))
        plan = sha256((folder/"plan.json").read_bytes()).hexdigest()
        self.assertEqual(len(p["allow"]("interruption",[folder.name])),11)
        for bad in (["8192-controls"],["8192-decode","8192-decode"],[]):
            with self.assertRaises(ValueError):
                p["allow"]("interruption",bad)
        with self.assertRaises(ValueError):
            p["freeze"]("interruption",self.src,self.out,"b"*40,[folder.name],TOKENIZER,"0"*64)
        with patch.object(runpy, "run_path", return_value=case["api"]), \
                patch.dict(case["work"],tokenizer=lambda _:case["Tokens"]()), \
                patch.dict(case["verify"],fixture=lambda *_:case["index"]):
            self.check("interruption",[folder.name],plan)

    def test_containment(self):
        (self.src/"bad").write_text("/Users/" "test/file")
        (self.src/"other").symlink_to(self.src/"private.stderr")
        for name in ("..","/denied","bad","other"):
            with self.assertRaises(ValueError):
                p["read"](self.src,name)
        for name in ("8192-../secret","../../secret","8192-changed","/tmp"):
            with self.assertRaises(ValueError):
                p["allow"]("layers",[name])

    def test_bad_trace(self):
        plan = self.data("scale")["fake"](self.src,"first")
        trace = self.src/"trial-01/trace.json"
        trace.write_bytes(p["encode"](dict(json.loads(trace.read_bytes()),path="synthetic")))
        with self.assertRaises(ValueError):
            p["freeze"]("scaling",self.src,self.out,"b"*40,["first"],TOKENIZER,plan)
        self.assertFalse(self.out.exists())


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer",type=Path,required=True)
    TOKENIZER = ap.parse_args().tokenizer
    unittest.main(argv=[__file__])
