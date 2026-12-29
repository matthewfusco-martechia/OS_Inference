"""Model-free observer handoff through the real tokenizer and the catalog CLI."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
CAT=runpy.run_path(str(HERE.parent/"ProjectOutcomes/catalog.py"))
SOURCE=runpy.run_path(str(HERE.parent/"ProjectClockAccuracy/test_score.py"))
T=SOURCE["T"]
R=SOURCE["R"]
PIN=T["PIN"]


class Archive(unittest.TestCase):
    def panel(self,limit):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            home=Path(tmp)
            root=home/"clock"
            root.mkdir()
            prior=T["archive"](root,limit)
            if limit<48:
                mark=R["ticket"](PIN,prior,T["J"][limit])
                T["O"]["put"](root/f"{limit:02}.started",R["encode"](mark))
            _,q=R["review"](root,PIN,decode,allow_torn=True)
            T["O"]["put"](root/"seal.json",R["encode"]({k:q[k] for k in ("pin","evidence","observed","terminal")}))
            meta=dict(kind="backend-clocks",pin=PIN,evidence=q["evidence"],stopped=limit<48)
            out=CAT["generate"](root,meta,tokenizer)
            verified=CAT["parse"](out["verified.json"])
            summary=CAT["parse"](out["summary.json"])
            self.assertEqual({**q,"scorecard":SOURCE["review"](q)},verified)
            self.assertEqual(summary["scorecard"],verified["scorecard"])
            self.assertNotIn("rows",summary)
            self.assertEqual(len(CAT["parse"](out["index.json"])["files"]),2*limit+2+int(limit<48))
            self.assertEqual(q["terminal"],limit if limit<48 else None)
            # A private diagnostic or one record outside the schedule cannot be published.
            for name in ("48.json","00.stderr","note.txt"):
                f=root/name
                f.write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError,"inventory"):
                    CAT["entries"](root,"backend-clocks",True)
                f.unlink()
            (root/"00.started").write_bytes(b"not json")
            with self.assertRaises(ValueError):
                CAT["entries"](root,"backend-clocks",True)

    def test_forty_children_and_eight_exclusions(self):
        with patch.dict(T["sample"].__globals__,render=decode):
            self.panel(48)

    def test_interrupted_before_delivery(self):
        self.panel(0)

    def test_interrupted_at_first_blocked_position(self):
        with patch.dict(T["sample"].__globals__,render=decode):
            self.panel(26)


if __name__=="__main__":
    args=ArgumentParser()
    args.add_argument("--tokenizer",type=Path,required=True)
    options,other=args.parse_known_args()
    tokenizer=options.tokenizer.resolve(strict=True)
    _,decode=R["tokenizer"](tokenizer)
    unittest.main(argv=["test_catalog.py",*other])
