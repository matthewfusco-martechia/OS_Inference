"""Only synthetic tiles and public, pinned evidence."""
import itertools
import json
from pathlib import Path
import runpy
import unittest


D = Path(__file__).resolve().parent
S = runpy.run_path(str(D/"schedule.py"))


class Schedule(unittest.TestCase):
    def test_jobs(self):
        # All legal adjacent cut triples. Check independently against rectangles.
        for n, c in ((8192,3), (32704,15)):
            cols = (("paired", 544),) if n == 32704 else (("gate",272), ("up",272))
            for a,b,d in itertools.combinations(range(0,33,4),3):
                pending = {("attention", y,h) for y in range(b,d) for h in range(40)}
                pending.update((role,y,x) for role,w in cols for y in range(a,b) for x in range(w))
                seen = count = 0
                for job in S["jobs"](n,c,a,b,d):
                    pending.remove(job)  # catches duplicate, wrong slot or tail escape
                    count += 1
                    seen += int(job[0] == "attention")
                    self.assertEqual(seen, count*(d-b)*40//((d-b)*40 + (b-a)*544))
                self.assertFalse(pending)

    def test_dag(self):
        for n,w in S["WIDTH"].items():
            for c in range(1,n//w):
                state = [0]*32
                transitions = {"attention":0, "o_add_norm":1, "gate_up":2, "finish":3}
                for name, edge in S["order"](n,c):
                    if name == "join":
                        self.assertEqual(state,[4]*32)
                        continue
                    actions = [(name,*edge)]
                    if name == "mixed":
                        a,b,d = edge
                        actions = [("attention",b,d), ("gate_up",a,b)]
                    for role,start,end in actions:
                        for y in range(start,end):
                            self.assertEqual(state[y], transitions[role])
                            state[y] += 1
                self.assertEqual(state,[4]*32)
                past,m = S["shape"](n,c)
                self.assertEqual(past,c*w)
                self.assertEqual(m, w - int(c == n//w-1))
                self.assertEqual(len(S["panels"](n,c)),32)
                for a,b,d in S["FIXED"]:
                    _,_,padded,gate,live = S["amount"](n,c,a,b,d)
                    causal = sum(past+r+1 for r in range(64*b,min(m,64*d)))
                    self.assertEqual(live,causal*4*40*128)
                    self.assertGreaterEqual(padded, live)
                    self.assertEqual(gate, 2*512*5120*34816)
                    for y in range(b,d):
                        last = min(m,64*y+64)-1
                        self.assertEqual(S["panels"](n,c)[y], (past+last)//32+1)

    def test_seam(self):
        # qL_off = kL-qL. Shortening qL alone lets a 512-row slice see future K/V.
        past,m = S["shape"](32704,1)
        self.assertEqual(past%32,28)
        self.assertEqual((past+m)-m+512,2556)
        self.assertGreater((past+m)-512,past+512)
        # Even moving kL too leaves a mixed live and masked K32 slab at the cut.
        self.assertEqual((past+512)%32,28)
        # One-coordinate witness: unit step affine4 group with min 0 and max 15.
        # The past/live choice changes a representable BF16 word.
        live = 1.25
        self.assertNotEqual(round(live), live)

    def test_guards(self):
        for n,c in ((8192,0),(8192,4),(32704,16),(32704,True),(8192.,1),(2048,1)):
            with self.assertRaises(ValueError):
                list(S["order"](n,c))
        for cuts in ((0,1,32),(0,64,32),(4,4,24),(8,16,36),(0,4,8.)):
            with self.assertRaises(ValueError):
                list(S["jobs"](32704,1,*cuts))
        with self.assertRaisesRegex(ValueError,"source drift"):
            S["checked"](S["FRONTIER"],b"replaced")

    def test_clock(self):
        def event(i,a,b):
            return [1,0,i,2048,0,0,0,a,b]
        clocks = [event(4,0,8), event(7,8,22), event(5,7,10)]
        paid = S["stage_costs"](clocks)
        self.assertEqual(paid[(1,0,4)], (8e-9,7e-9))
        self.assertEqual(paid[(1,0,7)], (14e-9,12e-9))
        with self.assertRaisesRegex(ValueError,"overlapping"):
            S["stage_costs"]([event(4,0,8), event(7,7,22)])
        with self.assertRaisesRegex(ValueError,"duplicate"):
            S["stage_costs"](clocks*2)

    def test_replay(self):
        self.assertEqual(len(set(S["partitions"]())),128)
        record = S["report"]()
        self.assertEqual(record,json.loads((D/"report.json").read_text()))
        self.assertIs(record["dispatch"], False)
        for i,row in enumerate(record["rows"]):
            oracle, fixed = row["oracle_saved_pct_current"],row["fixed_512"]
            self.assertLess(oracle["dual"],3)
            self.assertLess(oracle["hot_raw"],row["needed_pct_current_for_original"]["30"])
            self.assertLess(oracle["independent_raw"],row["needed_pct_current_for_original"]["60"])
            if not i:
                self.assertLess(oracle["independent_raw"],row["needed_pct_current_for_original"]["30"])
            for k, val in fixed["saved_pct_current"].items():
                self.assertGreaterEqual(oracle[k], val)
            self.assertGreater(fixed["min_useful_tops_raw_100us"],fixed["min_useful_tops_raw"])
            self.assertGreater(fixed["min_useful_tops_raw"],row["prior_dual_useful_tops"])


if __name__ == "__main__":
    unittest.main()
