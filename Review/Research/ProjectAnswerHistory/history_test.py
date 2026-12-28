"""Pinned K32-02 answer-history checks, standard library only."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
import unittest

H=runpy.run_path(str(Path(__file__).with_name("history.py")))
ARCHIVE=Path(__file__).resolve().parents[2]/"docs/prefill/project-cycle2/evidence/k32-02"


class History(unittest.TestCase):
    def test_published(self):
        result=H["review"](ARCHIVE)
        self.assertEqual((result["pairs"],result["fields"],result["gains"],result["replies_with_gains"]),
                         (8,48,19,4))
        self.assertEqual(result["history"],dict(after_divergence=15,digit_vs_digit=2,non_digit_vs_digit=2))
        self.assertEqual(result["distinct_targets"],dict(requested=39,g64=34,k32=38,new=4,lost=0))
        self.assertEqual(result["g64_target_seen"],dict(same_reply=12,another_reply=3,absent=4))
        self.assertEqual(result["cross_counts"]["digit_vs_digit"]["absent"],0)
        direct=[(r["name"],g["field"],g["slot"],r["first_changed_index"])
                for r in result["cases"] for g in r["gains"] if g["history"]=="digit_vs_digit"]
        self.assertEqual(direct,[("archive_dictionary","Elm",1,4),("agent_a","early",1,4)])
        newly_printed=[(r["name"],g["field"]) for r in result["cases"] for g in r["gains"]
                       if g["g64_target_seen"]=="absent"]
        self.assertEqual(newly_printed,[("archive_dictionary","Maple"),("archive_logbook","Hazel"),
                                        ("archive_logbook","Alder"),("archive_logbook","Birch")])

    def test_branch_boundary(self):
        b=H["boundary"]
        right=[18]*6+[220]+[19]*6
        self.assertEqual(b(7,1,right[:7]+[15]*6,right),"digit_vs_digit")
        self.assertEqual(b(0,0,[121],right),"non_digit_vs_digit")
        self.assertEqual(b(4,1,right[:4]+[19],right),"after_divergence")
        # No position credit for a stop, missing digit or a branch after this code.
        for first,left in ((6,right[:6]+[151645]),(0,[]),(4,right[:4]+[220])):
            with self.assertRaises(ValueError):
                b(first,0,left,right)

    def test_pins(self):
        with self.assertRaises(ValueError):
            H["read"](ARCHIVE/"index.json","0"*64)
        with self.assertRaises(ValueError):
            H["visible"]([15]*63,{},())


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,default=ARCHIVE)
    args,extra=parser.parse_known_args()
    ARCHIVE=args.archive
    unittest.main(argv=["history_test.py",*extra])
