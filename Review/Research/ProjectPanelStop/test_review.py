"""Offline exclusion integrity. Never score or execute the failed process."""
from pathlib import Path
import json
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE=Path(__file__).resolve().parent
M=runpy.run_path(str(HERE/"review.py"))
ROOT=HERE.parents[1]/"docs/prefill/project-cycle2"
SOURCE=ROOT/"excluded/diag-k32-01"


class Retain(unittest.TestCase):
    def test_index(self):
        receipt,counts=M["verify_files"](SOURCE)
        self.assertEqual(len(receipt),73)
        self.assertNotIn("24.attempt.json",receipt)
        self.assertEqual(counts,dict(first_interval=56,intervals_over_limit=2,
                                     worst_gap_ns=2468518000,limit_ns=1500000000))
        index=json.loads((ROOT/"exclusions.json").read_bytes())["diag-k32-01"]
        self.assertEqual(index["completed"],24)
        self.assertEqual(index["attempted"],25)
        self.assertEqual(index["unattempted"],7)
        self.assertEqual(index["prefix_strict"],{"g64":9,"k32":11})
        for k in ("qualification","scored","timing_eligible","confirmation_eligible","complete"):
            self.assertIs(index[k],False)
        self.assertNotIn("diag-k32-01",json.loads((ROOT/"catalog.json").read_bytes())["studies"])

    def test_failed_is_preserved(self):
        with TemporaryDirectory() as temp:
            dest=Path(temp).resolve()
            for file in SOURCE.iterdir():
                (dest/file.name).write_bytes(file.read_bytes())
            verify=lambda:M["verify_files"](dest)
            verify()
            for name in ("00.result.json","23.trace.json","24.attempt.json","24.trace.json","24.result.json"):
                f=dest/name
                v=f.read_bytes()
                f.write_bytes(v+b" ")
                with self.assertRaisesRegex(ValueError,"changed stopped evidence"):
                    verify()
                f.write_bytes(v)
            (dest/"25.attempt.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError,"diagnostic attempts"):
                verify()

    def test_both_gaps_required(self):
        d=json.loads((SOURCE/"24.trace.json").read_bytes())
        for i in (56,70):
            q=json.loads(json.dumps(d))
            q["samples"][i]["seconds"]-=.01
            with self.assertRaisesRegex(ValueError,"observation gap"):
                M["intervals"](q)

    def test_order(self):
        d=json.loads((SOURCE/"24.trace.json").read_bytes())
        d["samples"][6]["seconds"]=d["samples"][4]["seconds"]
        with self.assertRaisesRegex(ValueError,"timestamp order"):
            M["intervals"](d)


if __name__=="__main__":
    unittest.main()
