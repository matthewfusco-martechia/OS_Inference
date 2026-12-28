"""CPU checks of operation counts, interval ownership and speedup limits."""
from pathlib import Path
import runpy
import unittest


t = runpy.run_path(str(Path(__file__).with_name("project_throughput.py")))


class UsefulWork(unittest.TestCase):
    def test_operation_counts(self):
        for n,width in ((8192,2048),(32704,2044)):
            rows = [[chunk,layer,stage,min(width,n-1-chunk*width)]
                    for layer in range(39) for chunk in range(n//width)
                    for stage in (1,4,5,7,9)]
            ops,pairs = t["operations"](rows,n)
            # Independently count all valid history lengths, then all seven
            # projected channel widths across the 39 active layers.
            self.assertEqual(pairs,sum(range(1,n))*40*39)
            self.assertEqual(ops[4],pairs*128*4)
            projection_weights = 5120*(5120+1024+1024+5120+17408+17408)+17408*5120
            self.assertEqual(sum(ops)-ops[4],(n-1)*39*2*projection_weights)
            self.assertEqual(ops[7],2*ops[9])
            with self.assertRaises(ValueError):
                t["operations"](rows[:-1],n)
            rows[-1][3] += 1
            with self.assertRaises(ValueError):
                t["operations"](rows,n)

    def test_overlap(self):
        # Two projection intervals overlap. Attention overlaps one of them,
        # and a third command type overlaps both groups' union.
        rows = [[0,0,k,0,0,0,0,a,b] for k,a,b in (
            (4,12,20),(7,3,14),(5,1,5),(2,17,23))]
        span = t["union_ns"]
        self.assertEqual(span(rows,t["PROJ"]),13)
        self.assertEqual(span(rows,t["ATTN"]),8)
        self.assertEqual(span(rows,t["PROJ"]|t["ATTN"]),19)
        self.assertEqual(span(rows,set(range(10))) - span(rows,{2}),16)
        self.assertEqual(span(rows,set()),0)

    def test_fixed_cost(self):
        # Six of ten seconds can be accelerated. At 2x the four fixed
        # seconds remain and the six others fall to three.
        result = t["scenario"](10,7,6,12*10**12)
        self.assertEqual(result["doubled_rate_s"],7)
        self.assertEqual(result["required_speedup"],2)
        self.assertEqual(result["required_useful_tops"],4)
        for goal in (4,3):
            got = t["scenario"](10,goal,6,12*10**12)
            self.assertIsNone(got["required_speedup"])
            self.assertIsNone(got["required_useful_tops"])


if __name__=="__main__":
    unittest.main()
