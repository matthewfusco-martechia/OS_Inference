"""Exercise the public evidence path with synthetic clocks and the registered tokenizer."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
F = runpy.run_path(str(HERE/"test_natural.py"))
C = runpy.run_path(str(HERE.parent/"ProjectOutcomes/catalog.py"))


class Archive(unittest.TestCase):
    def compare(self, count, code, valid):
        case = F["Cases"]()
        case.setUp()
        self.addCleanup(case.doCleanups)
        # The portable synthetic fixture uses a digit-only decoder. Build and
        # replay its text receipts with the same real decoder used by the CLI.
        with patch.dict(F["event"].__globals__, decode=F["N"]["decoder"](tokenizer)[1]):
            case.write(count,last_code=code)
            expected = case.doc()
        root = case.base/"evidence"
        parent = root/"forced"
        parent.mkdir(parents=True)
        case.parent.rename(parent/"data")
        source = dict(kind="timed-state",pin=case.p["pin"],evidence=case.p["evidence"],stopped=False)
        for key,raw in C["generate"](parent/"data",source,tokenizer).items():
            (parent/key).write_bytes(raw)
        meta = dict(kind="natural-state",pin=case.pin,evidence=expected["evidence"],stopped=valid!=16)
        with patch.dict(C["replay"].__globals__, EVIDENCE=root):
            out=C["generate"](case.root,meta,tokenizer)
            self.assertEqual(C["parse"](out["verified.json"]),expected)
            self.assertEqual(expected["verified"],valid)
            self.assertEqual(C["parse"](out["summary.json"])["groups"],expected["groups"])
            (parent/"index.json").unlink()
            with self.assertRaisesRegex(ValueError,"linked study"):
                C["generate"](case.root,meta,tokenizer)

    def test_natural(self):
        self.compare(16,0,16)

    def test_failed_outer(self):
        self.compare(4,3,3)

    def test_missing_outer(self):
        self.compare(2,None,1)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--tokenizer",required=True,type=Path)
    args,rest=parser.parse_known_args()
    tokenizer=args.tokenizer.resolve(strict=True)
    unittest.main(argv=["test_archive.py",*rest])
