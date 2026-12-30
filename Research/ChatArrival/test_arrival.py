from pathlib import Path
import hashlib,json,random,runpy,unittest

mod=runpy.run_path(str(Path(__file__).resolve().with_name('audit.py')))
ceiling=mod["ceiling"]

def item(work,queued,late=0):
    return None,dict(submitted=dict(visible=work+queued),intended=dict(visible=work+queued+late),queue=queued)

class Arrival(unittest.TestCase):
    def test_fixed_replay(self):
        root=mod["HOME"].parents[1]/"Review/docs/prefill/project-cycle2/evidence"
        data={k:mod["analyze"](mod["panel"](root,k),k) for k in mod["PINS"]}
        raw=(json.dumps(data,sort_keys=True,separators=(",",":"))+"\n").encode()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),"fda49901779ed9b2b7d9e4f886ab265b3894bfb4f06f7f8291e21b81bd00314e")
        self.assertNotIn("ages",data["generation"])
        self.assertEqual(data["prompt"]["slow_by_order"],[19,16])
        self.assertEqual(data["prompt"]["ages"]["at_least_1200"]["over_80ms"],34)
        self.assertEqual(data["prompt"]["arrival_budget"]["cap_ns"],2967457)
        self.assertEqual(data["generation"]["arrival_budget"]["cap_ns"],20267533)

    def test_sixth_miss_ties(self):
        self.assertEqual(ceiling([item(80,12,10)]*100,100),
            dict(status="diagnostic_only",cap_ns=20,clipped=100,at_cap=0,one_ns_above=100))
    def test_cannot_remove_work(self):
        self.assertEqual(ceiling([item(101,0)]*6+[item(1,0)]*94,100)["status"],"unreachable")
    def test_five_allowed(self):
        self.assertEqual(ceiling([item(101,0)]*5+[item(100,0)]*95,100)["status"],"already_within_limit")
    def test_unknown_clock(self):
        for row in (item(10,-1,2),item(7,4,-1),item(11,True)):
            with self.assertRaises(ValueError):ceiling([row]*100,100)
        with self.assertRaises(ValueError):ceiling([item(10,0)]*99,100)
    def test_unchanged_fast_rows(self):
        rows=[item(99,0)]*94+[item(70,11,20)]*6
        self.assertEqual(ceiling(rows,100)["cap_ns"],30)
        self.assertEqual(ceiling(rows,100)["clipped"],6)
    def test_independent_sweep(self):
        rng=random.Random(804)
        for _ in range(100):
            samples=[(rng.randrange(3,100),rng.randrange(30),rng.randrange(12)) for _ in range(100)]
            cap=rng.randrange(85,143)
            passing=[t for t in range(41) if sorted(w+min(t,q+l) for w,q,l in samples)[94]<=cap]
            result=ceiling([item(*r) for r in samples],cap)
            if not passing:self.assertEqual(result["status"],"unreachable")
            elif passing[-1]==40:self.assertEqual(result["status"],"already_within_limit")
            else:self.assertEqual(result["cap_ns"],passing[-1])

if __name__=="__main__":unittest.main()
