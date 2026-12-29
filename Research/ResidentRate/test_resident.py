"""Only public source, archived aggregates and symbolic service times."""
import argparse
from itertools import product
from pathlib import Path
import runpy
import unittest

R=runpy.run_path(str(Path(__file__).with_name("resident.py")))
cli=argparse.ArgumentParser(add_help=False)
cli.add_argument("--repo",type=Path,default=R["BASE"])
args,rest=cli.parse_known_args()
ROOT=args.repo.resolve(strict=True)


class Test(unittest.TestCase):
    def test_sources(self):
        self.assertRaises(ValueError,R["pin"],ROOT/"Research/BlockCost/plan.py","0"*64)

    def test_causal(self):
        for n,tail in [(8192,2047),(32704,2043)]:
            jobs=R["geometry"](n)
            self.assertEqual(jobs[-1][0],tail)
            done=0
            for m,valid,issued in jobs:
                self.assertEqual(valid,sum(range(done+1,done+m+1)))
                self.assertEqual(issued,64*32*sum(1 for end in range(64,2049,64)
                    for j in range(0,done+min(m,end),32)))
                done+=m
            self.assertEqual(done,n-1)
        for bad in (8192.0,8191,32768,True):
            self.assertRaises(ValueError,R["geometry"],bad)

    def test_cut_identity(self):
        # In a fixed sequence the critical path crosses lanes exactly once.
        for seq in product(((1,1),(1,3),(3,1),(3,4)),repeat=4):
            longest=max(sum(a for a,_ in seq[:i+1])+sum(g for _,g in seq[i:]) for i in range(4))
            self.assertEqual(R["path"](seq,4)[0],longest)
            self.assertEqual(R["path"](seq,1)[0],sum(a+g for a,g in seq))
            self.assertGreaterEqual(R["path"](seq,2)[0],longest)
        self.assertEqual(R["path"]([(1,5)]*4,4),(21,4))
        self.assertEqual(R["path"]([(5,1)]*4,4),(21,1))
        for w in (0,3,False,8):
            self.assertRaises(ValueError,R["path"],[(1,1)]*4,w)
        self.assertRaises(ValueError,R["path"],[(1,0)],1)

    def test_accounting(self):
        self.assertGreater(R["L"]*R["PAIR"],R["CAP"])
        for n,w in ((8192,4),(32704,16)):
            one,all_=(R["payload"](n,x,1) for x in (1,w))
            self.assertEqual(all_["expansion_count"],39)
            self.assertEqual(one["prep_bytes"],w*all_["prep_bytes"])
            self.assertEqual(all_["prep_bytes"],17814650880)
            self.assertEqual(one["dense_rhs_bytes"],all_["dense_rhs_bytes"])
            self.assertEqual(one["dense_rhs_bytes"]*9,32*one["old_packed_rhs_bytes"])
            self.assertRaises(ValueError,R["payload"],n,w,w+1)

    def test_decision(self):
        report=R["report"](ROOT)
        self.assertFalse(report["dispatch"] or report["measured_reader"])
        for n,w in ((8192,4),(32704,16)):
            d=report["lengths"][n]["conditional"]
            full=d["windows"][w]
            self.assertGreater(min(d["required_useful_tops_30"]),36)
            self.assertLess(max(full["hot"]["saved_pct_single"]),9)
            self.assertGreater(min(full["hot"]["needed_overlap_pct_30"]),24)
            self.assertEqual(full["hot"]["saved_pct_single"],d["windows"][1]["hot"]["saved_pct_single"])
            if n==8192:
                self.assertLess(min(full["prior_dense"]["margin_ms_30"]),0)
                self.assertGreater(full["prior_dense"]["exposed_prep_GBs_30"][0],1390)
                self.assertGreater(min(d["windows"][2]["hot"]["needed_overlap_pct_30"]),100)
            else:
                self.assertLess(full["hot"]["remaining_after_sample_stress_MiB"]-340,16)


if __name__=="__main__":
    unittest.main(argv=[__file__,*rest])
