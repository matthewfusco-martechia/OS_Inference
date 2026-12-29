"""Keep a rejected control, an unstarted candidate and a missing sample distinct."""
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE=Path(__file__).resolve().parent
R=runpy.run_path(str(HERE/"refusal.py"))
M=R["M"]
ROOT=HERE.parents[1]/"docs/prefill/project-cycle2/excluded/recvdrain-32704-01"
PIN=R["PLAN"]


class Refusal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent=M["parent"]()
        cls.plan=R["D"]["registered"](ROOT,PIN,cls.parent)
        cls.row=M["parse"]((ROOT/"00.json").read_bytes())

    def test_specific_overrun(self):
        v=R["rejected"](self.parent,self.plan,self.row,None)
        self.assertEqual((v["over_limit"],v["excess_bytes"],v["complete_pairs"]),(1,7965168,0))
        self.assertEqual(v["pending"],[1,2,3])
        self.assertTrue(v["within_private_chunk"] and v["original_veto"] and v["unscored"])
        self.assertFalse(v["candidate_started"] or v["release_qualified"])

    def test_missing_or_reused_trace(self):
        samples=self.row["trace"]["samples"]
        altered=deepcopy(self.row)
        altered["trace"]["samples"]=[]
        with self.assertRaises(ValueError):
            R["rejected"](self.parent,self.plan,altered,None)
        seen=set(self.parent["samples"])
        seen.add(M["digest"](M["encode"](samples)))
        with self.assertRaisesRegex(ValueError,"reused"):
            R["rejected"](dict(self.parent,samples=seen),self.plan,self.row,None)

    def test_other_failures_cannot_be_called_a_cap(self):
        for k,v in (("swap_after",self.row["swap_after"]+1),("index",1),("pin","0"*64)):
            with self.subTest(change=k),self.assertRaises(ValueError):
                R["rejected"](self.parent,self.plan,dict(self.row,**{k:v}),None)
        altered=deepcopy(self.row)
        altered["trace"]["sampled_peak_bytes"]-=1
        with self.assertRaises(ValueError):
            R["rejected"](self.parent,self.plan,altered,None)

    def test_strict_index_and_clock_identity(self):
        with TemporaryDirectory() as tmp:
            dst=Path(tmp).resolve()
            for src in ROOT.iterdir():
                (dst/src.name).write_bytes(src.read_bytes())
            extra=dst/"01.started"
            extra.write_bytes((PIN+"\n").encode())
            with self.assertRaisesRegex(ValueError,"exclusion set"):
                R["review"](dst,PIN,None)
            extra.unlink()
            (dst/"00.json").write_bytes(M["encode"](dict(self.row,elapsed_ns=self.row["elapsed_ns"]+1)))
            with self.assertRaisesRegex(ValueError,"changed rejected record"):
                R["review"](dst,PIN,None)


if __name__=="__main__":
    unittest.main()
