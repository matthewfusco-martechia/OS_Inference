"""Pair accounting checks against synthetic captures."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
d = runpy.run_path(str(HERE/"diagnose.py"))
t = runpy.run_path(str(HERE/"screen_test.py"))


class Effects(unittest.TestCase):
    def test_decisions(self):
        self.assertEqual(d["classify"]({}),"incomplete")
        self.assertEqual(d["classify"](dict(g64=1,g32=1,k32=1,v32=1)),"unchanged")
        self.assertEqual(d["classify"](dict(g64=1,g32=2,k32=2,v32=1)),"tracks_key_width")
        self.assertEqual(d["classify"](dict(g64=1,g32=2,k32=1,v32=2)),"tracks_value_width")
        self.assertEqual(d["classify"](dict(g64=1,g32=2,k32=1,v32=1)),"both_changes_required_here")
        self.assertEqual(d["classify"](dict(g64=1,g32=2,k32=3,v32=4)),"mixed")

    def test_partial(self):
        with TemporaryDirectory() as tmp:
            arms=[]
            for profile,count in (("k32",5),("v32",6)):
                root = Path(tmp)/profile
                root.mkdir()
                study = d["s"]["Screen"](TOKENIZER,profile)
                pin = t["synthetic"](root,study,count=count)
                report = study.replay(root,pin,True)
                arms.append((root,pin,report["evidence_sha256"]))
            review = d["analyze"](TOKENIZER,arms)
            self.assertEqual(review["cases"][1]["first_id_pattern"],"both_changes_required_here")
            self.assertEqual(review["cases"][2]["first_id_pattern"],"incomplete")
            self.assertNotIn("k32",review["cases"][2]["samples"])
            with self.assertRaises(ValueError):
                d["analyze"](TOKENIZER,[(root,pin,"a"*64)])


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer",type=Path,required=True)
    TOKENIZER=p.parse_args().tokenizer
    unittest.main(argv=["diagnose_test"])
