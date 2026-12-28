"""Synthetic export checks. No model execution."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
import tempfile
import unittest

here = Path(__file__).resolve().parent
lib = runpy.run_path(str(here/"study_exports.py"))


class StudyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root/"raw"
        self.src.mkdir()
        self.out = self.root/"public"
        (self.src/"unregistered.stderr").write_bytes(b"private debug text")

    def prepare(self):
        a = runpy.run_path(str(here/"heldout_test.py"), init_globals=dict(tok=tok))
        for label in ("stock","candidate"):
            rows = a["records"](None if label=="stock" else a["candidate"])
            digest = a["save"](self.src/(label+".jsonl"),rows)
            (self.src/(label+".pin")).write_text(digest)
        (self.src/"new.sha").write_text(a["candidate"]+"\n")

    def freeze(self,kind="heldout"):
        return lib["seal"](self.src,self.out,kind,tokenizer,"a"*40)

    def test_complete(self):
        self.prepare()
        pin = self.freeze()
        result = lib["verify"](self.out,tokenizer,pin)
        self.assertEqual(result["comparison"]["matching_ids"],576)
        self.assertFalse((self.out/"unregistered.stderr").exists())
        self.assertEqual({p.name for p in self.out.iterdir()},
                         {"study.json","verified.json","candidate.jsonl","stock.jsonl"})
        with self.assertRaises(ValueError):
            self.freeze()
        with self.assertRaises(ValueError):
            lib["verify"](self.out,tokenizer,"d"*64)

    def test_secret_or_link(self):
        self.prepare()
        f = self.src/"stock.jsonl"
        with f.open("ab") as stream:
            stream.write(b"/Users/" b"synthetic/hidden")
        with self.assertRaises(ValueError):
            self.freeze()
        self.assertFalse(self.out.exists())
        f.rename(self.src/"other")
        f.symlink_to(self.src/"other")
        with self.assertRaises(ValueError):
            self.freeze()

    def test_unexpected_file(self):
        self.prepare()
        pin = self.freeze()
        (self.out/"private.log").write_bytes(b"private")
        with self.assertRaises(ValueError):
            lib["verify"](self.out,tokenizer,pin)

    def test_post_seal_edit(self):
        self.prepare()
        pin = self.freeze()
        (self.out/"verified.json").write_text("{}")
        with self.assertRaises(ValueError):
            lib["verify"](self.out,tokenizer,pin)

    def test_aligned(self):
        api = runpy.run_path(str(here/"milestone_test.py"),init_globals=dict(TOKENIZER=tokenizer))
        path,rows = api["mocked_measurement"](self.src)
        path.rename(self.src/"report.json")
        api["raw_file"](self.src,rows).rename(self.src/"streams.jsonl")
        pin = self.freeze("aligned")
        result = lib["verify"](self.out,tokenizer,pin)
        self.assertEqual(result["streams"]["compared_pair_ids"],2890)

    def test_rebuild_without_prompt_or_visible_text(self):
        ids = (tok.encode("Some / text and a blank line.\n\n",add_special_tokens=False).ids*64)[:64]
        prompt = [102,101,200,400]
        example = dict.fromkeys(lib["RESULT"],False)
        example.update(ttft_s=10.005,token_ids=ids,prompt_ids=prompt,text=tok.decode(ids))
        data = lib["swift_value"](example)+b"\n"
        small = lib["hide_prompt"](data)
        self.assertTrue(all(lib["parse"](small)[k] is None for k in ["text","prompt_ids"]))
        restore = lib["reconstruct"]
        pin = lib["digest"](data)
        self.assertEqual(restore(small,prompt,tok,pin),data)
        for row,tokens,sha in ((data,prompt,pin),(small,prompt[::-1],pin),(small,prompt,"0"*64),
                               (small.replace(b"10.005",b"10.006"),prompt,pin)):
            with self.assertRaises(ValueError):
                restore(row,tokens,tok,sha)

    def test_frozen_diagnostics(self):
        for name in ("precision","wording"):
            study = lib["lib"]("kv_quality" if name=="precision" else "quality_run")
            self.assertEqual(lib["digest"](study["encode"](study["plan"]())),lib["PINS"][name])
            self.assertEqual(len(lib["sources"](name)),33 if name=="precision" else 26)
            with self.assertRaises(ValueError):
                self.freeze(name)
            self.assertFalse(self.out.exists())


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--tokenizer",type=Path,required=True)
    tokenizer = p.parse_args().tokenizer
    tok = lib["lib"]("evidence")["classic"]["work"]["tokenizer"](tokenizer)
    unittest.main(argv=["study_exports_test"])
