"""Exercise the public catalog for synthetic successes and terminal outcomes."""
from argparse import ArgumentParser
from pathlib import Path
from copy import deepcopy
import json
import runpy
import unittest

HERE=Path(__file__).resolve().parent
C=runpy.run_path(str(HERE.parent/"ProjectOutcomes/catalog.py"))
R=runpy.run_path(str(HERE.parent/"ProjectOutcomes/report.py"))
L=runpy.run_path(str(HERE/"link.py"))


class Link(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture=runpy.run_path(str(HERE/"test_study.py"),init_globals=dict(TOKENIZER=TOKENIZER))
        cls.fixture=fixture["TestStudy"]
        cls.fixture.setUpClass()
        cls.driver=fixture["m"]

    def setUp(self):
        self.x=self.fixture()
        self.addCleanup(self.x.doCleanups)
        self.x.setUp()

    def check(self,failed=False):
        x=self.x
        doc=self.driver["seal"](x.ctx,x.source,x.pin,x.out)
        meta=dict(kind="shared-k32",pin=x.pin,evidence=doc["stamp"],stopped=failed)
        results=C["generate"](x.out,meta,TOKENIZER)
        self.assertEqual(doc,json.loads(results["verified.json"]))
        self.assertEqual(len(json.loads(results["index.json"])["files"]),
                         1+2*(len(doc["runs"])+int(failed)))
        view=R["shared_keys_check"]("example",doc)
        self.assertNotIn("tok/s",view)
        self.assertNotIn("faster",view)
        self.assertFalse(doc["release_qualified"] or doc["timing_eligible"])
        with self.assertRaises(ValueError):
            L["verify"](x.out,dict(meta,stopped=not failed),doc)
        with self.assertRaises(ValueError):
            R["shared_keys_check"]("example",dict(doc,release_qualified=True))
        return doc,meta,view

    def test_positive(self):
        self.x.populate()
        doc,meta,view=self.check()
        self.assertIn("1,017",view)
        self.assertIn("1,686.25",view)
        self.assertIn("762",view)
        for field in ("retained","required","count","cancelled_prefix_ids"):
            other=deepcopy(doc)
            other["runs"][8][field]+=1
            with self.assertRaises(ValueError):
                L["verify"](self.x.out,meta,other)
        (self.x.out/"14.started").write_bytes(b"{}\n")
        with self.assertRaises(ValueError):
            C["entries"](self.x.out,"shared-k32")

    def test_first_failure(self):
        self.x.step(0,error=True)
        doc,meta,view=self.check(True)
        self.assertFalse(doc["controls_verified"])
        self.assertIn("Hold at process 1.",view)
        self.assertNotIn("1,017",view)
        self.assertNotIn("private exception",view)

    def test_wrong_loaded_digest(self):
        self.x.populate(6)
        def corrupt(row):
            row["events"][1]["cache_sha256"]="f"*64
        self.x.step(6,corrupt)
        doc,_,view=self.check(True)
        self.assertTrue(doc["controls_verified"])
        self.assertEqual(len(doc["runs"]),6)
        self.assertIn("Hold at process 7.",view)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--tokenizer",type=Path,required=True)
    args,other=parser.parse_known_args()
    TOKENIZER=args.tokenizer
    unittest.main(argv=[__file__,*other])
