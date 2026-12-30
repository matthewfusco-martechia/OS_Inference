import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import relay as r


class Tests(unittest.TestCase):
    def test_order(self):
        for barrier in (True, False):
            for a in ([[2,7],[8,1],[9,9]], [[99,7],[1,80]], [[1,1]]):
                pre, post = [3,2], [11,9]
                events = r.schedule(pre,post,a,barrier)
                done = {}
                owners = {True:0,False:0}
                for role,l,j,t,end in events:
                    self.assertNotIn((role,l,j),done)
                    self.assertGreaterEqual(t,owners[role=="a"])
                    owners[role=="a"] = end
                    self.assertEqual(end-t,dict(q=pre,a=a[l],p=post)[role][j])
                    if role=="q" and l:
                        self.assertGreaterEqual(t,done["p",l-1,j])
                    if role=="a":
                        self.assertGreaterEqual(t,done["q",l,j])
                        if j:
                            self.assertGreaterEqual(t,done["a",l,0])
                    if role=="p":
                        self.assertGreaterEqual(t,done["a",l,j])
                    done[role,l,j] = end
                self.assertEqual(len(done),6*len(a))
                if barrier:
                    self.assertEqual(events[-1][-1],sum(r.f.span(zip(pre,row,post)) for row in a))

    def test_missing_tail(self):
        with self.assertRaises(ValueError):
            r.schedule([1,2],[3,4],[[5]],False)

    def test_frozen(self):
        data = r.f.inputs()
        for n,target in [(8192,"41281894083/10"),(32704,"108511012938/5")]:
            result = r.evaluate(data,n)
            self.assertFalse(result["eligible"])
            self.assertEqual(result["targets_ns"]["60"],target)
            one,two = result["scenarios"].values()
            self.assertGreater(one["perfect_overlap_floor_s"],result["controls_s"]["goal"])
            self.assertEqual(one["clears_model"],{"30":True,"60":False})
            self.assertEqual(one["clears_stress"]["30"],True)
            self.assertTrue(two["clears_stress"]["60"])
            self.assertGreater(one["barrier_saving_ms"],0)
            self.assertAlmostEqual(one["paired_relay_s"],7.063378 if n==8192 else 29.070160,6)


if __name__ == "__main__":
    unittest.main()
