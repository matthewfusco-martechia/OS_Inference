from pathlib import Path
import runpy
import unittest

O = runpy.run_path(str(Path(__file__).resolve().with_name("opportunities.py")))


class Waits(unittest.TestCase):
    def test_exact_ties(self):
        self.assertEqual(O["waiting"]([5,15,16],[16,3,5,0,6]),[0,2,0,5,9])
        for polls,when in (([0],[0]),([7,7],[1]),([3],[4]),([3],[True]),([],[0])):
            with self.assertRaises(ValueError):
                O["waiting"](polls,when)

    def test_random_arrival(self):
        go=O["uniform"]
        self.assertEqual(go([100]*5),dict(mean_ns=50,p95_ns=95,worst_ns=100))
        # A single long interval contains half of all arrivals.
        self.assertEqual(go([1]*100+[100]),dict(mean_ns=25.25,p95_ns=90,worst_ns=100))
        with self.assertRaises(ValueError):
            go([1,0,2])

    def test_archived(self):
        import json
        d=Path(__file__).resolve().parents[2]/"docs/prefill/project-cycle2/evidence/i-pilot-32704-01/data"
        event,=json.loads((d/"02.json").read_bytes())["events"]
        r=O["examine"](event)
        self.assertEqual((r["agent_a"]["polls"],r["agent_b"]["polls"]),(625,40))
        self.assertAlmostEqual(r["agent_a"]["registered_p95_ns"]/1e6,49.8,places=1)
        event["agent_a"]["polls"].pop(0)
        with self.assertRaises(ValueError):
            O["examine"](event)


if __name__=="__main__":
    unittest.main()
