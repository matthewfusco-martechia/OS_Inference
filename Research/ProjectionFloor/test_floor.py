from copy import deepcopy
from fractions import Fraction as F
from itertools import permutations, product
from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).with_name("floor.py")))


def oracle(jobs):
    """Try every pre/post order. Attention takes input chunks in causal order."""
    n = len(jobs)
    best = sum(map(sum,jobs))
    for schedule in permutations(range(2*n)):
        ready = [None]*n
        matrix = attention = j = 0
        for code in schedule:
            i = code%n
            if code<n:
                matrix += jobs[i][0]
                ready[i] = matrix
                while j<n and ready[j] is not None:
                    attention = max(attention,ready[j])+jobs[j][1]
                    ready[j] = attention
                    j += 1
            elif i<j:
                matrix = max(matrix,ready[i])+jobs[i][2]
            else:
                break
        else:
            best = min(best,matrix)
    return best


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = V["inputs"]()
        cls.short,cls.long = [V["report"](cls.data,n) for n in (8192,32704)]

    def test_all_three_chunk_orders(self):
        for jobs in product(((1,0,8),(2,5,1),(6,1,4),(3,11,3)),repeat=3):
            self.assertEqual(V["span"](jobs),oracle(jobs))

    def test_infinite_buffer_is_not_infinite_overlap(self):
        jobs = [(2,4,3)]*2
        self.assertEqual(V["span"](jobs),13)
        self.assertGreater(V["span"](jobs),max(2*5,2*4))
        # Halving matrix times shortens the period available to hide the same attention.
        before = V["span"]([(4,4,6)]*2)
        old_credit = 28-before
        self.assertGreater(V["span"](jobs),18-old_credit)

    def test_partition_recurrence(self):
        n=7
        segments = {(i,j):(j-i)**2+i%3+3 for i in range(n) for j in range(i+1,n+1)}
        cuts=[]
        for mask in range(1<<(n-1)):
            ends = [0]+[i+1 for i in range(n-1) if (mask>>i)&1]+[n]
            pairs = list(zip(ends,ends[1:]))
            cuts.append((sum(segments[k] for k in pairs),tuple(j-i for i,j in pairs)))
        for limit in range(1,n+1):
            self.assertEqual(V["partition"](n,segments,limit),min(c for c in cuts if max(c[1])<=limit))

    def test_disjoint_prices(self):
        def row(chunk,stage,start,end):
            return [chunk,0,stage,1,0,0,0,start,end]
        p,a,total=V["sweep"]([row(0,1,0,9),row(0,5,1,7),row(0,4,8,16),row(0,2,13,15)])
        self.assertEqual((p,a[0,0],total),(8,5,16))
        # The covered projection pair gets one charge. The two cross-class overlaps get none.
        self.assertEqual(total-p-sum(a.values()),3)

    def test_shapes_and_numerator(self):
        for b,count in [(self.short,211028929413120),(self.long,842544143400960)]:
            self.assertEqual(sum(b["useful_ops"].values()),count)
            self.assertEqual(b["packed_bulk_bytes"],7245987840)
            g = b["ac_seconds"]["goal"]
            self.assertAlmostEqual(g,b["ac_seconds"]["original"]*0.4)
            self.assertNotAlmostEqual(g,b["ac_seconds"]["current"]*0.4)
            fixed = b["scaled_s"]["unchanged"]+b["scaled_s"]["attention"]
            self.assertAlmostEqual(count/((g-fixed)*10**12),b["scenarios"][0]["ideal_tops_min"],delta=.001)
            for row in b["scenarios"]:
                self.assertLessEqual(row["ideal_tops_min"],row["half_overlap_tops_min"])
                self.assertLess(row["ideal_tops_min"],row["stressed_ideal_tops_min"])

    def test_equal_windows_can_reverse_stress_decision(self):
        rows={r["plan"]:r for r in self.long["scenarios"]}
        self.assertEqual(rows[4,4,4,4]["ideal_tops_min"],79.762)
        self.assertLess(rows[8,8]["stressed_margin_ms_at_64_443"],0)
        self.assertGreater(rows[2,8,6]["stressed_margin_ms_at_64_443"],0)
        self.assertEqual(rows[8,8]["extra_hidden_QKV_context_bytes"],rows[2,8,6]["extra_hidden_QKV_context_bytes"])
        best=self.long["hindsight_at_64_443"]
        self.assertLess(best[6]["ideal_margin_ms"],0)
        self.assertEqual(best[7]["cuts"],(2,7,7))
        self.assertGreater(best[7]["ideal_margin_ms"],0)

    def test_unit_and_identity_mutations(self):
        for which in ("missing","bad_target","host","seconds","tail","scaled","primed"):
            data=deepcopy(self.data)
            ac=data[V["AC"]]["lengths"]["8192"]
            profile=data[V["TAIL"].format(8192)]
            rows=data[V["TRACE"].format(8192)]["rows"]
            if which=="missing": ac["per_document_s"]["current"].pop("dictionary-8192-2")
            if which=="bad_target": ac["target60_s"]=ac["mean_s"]["current"]*F(2,5)
            if which=="host": rows[1][7:9]=rows[1][5:7]
            if which=="seconds": profile["profile_s"]/=1000
            if which=="tail": rows[-1][3]+=1
            if which=="scaled": ac["mean_s"]["current"]*=1000
            if which=="primed": data[V["AC"]]["plan"]="other"
            with self.subTest(which=which),self.assertRaises(ValueError):
                V["report"](data,8192)


if __name__=="__main__":
    unittest.main()
