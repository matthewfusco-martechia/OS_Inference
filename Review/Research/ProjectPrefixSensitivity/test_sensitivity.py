from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import runpy
import unittest

H=runpy.run_path(str(Path(__file__).with_name("sensitivity.py")))


class Sensitivity(unittest.TestCase):
    def test_host_only(self):
        example=[dict(stock=dict(a=100,b=5),resident=dict(a=80,b=4)),
                 dict(stock=dict(a=60,b=8),resident=dict(a=90,b=12))]
        stats=H["combine"](example)
        self.assertAlmostEqual(stats["scaled_pct"],0)
        self.assertNotEqual(stats["pooled_ratio_pct"],0)
        for row in example:
            row["resident"]["b"]*=.95
        self.assertAlmostEqual(H["combine"](example)["scaled_pct"],5)

    def test_real(self):
        x=H["review"](ROOT)
        self.assertTrue(x["advance"])
        self.assertEqual(x["overall"]["b_wins"],6)
        self.assertEqual(x["overall"]["scaled_wins"],5)
        self.assertAlmostEqual(x["overall"]["scaled_pct"],.014091483)
        self.assertAlmostEqual(x["overall"]["within_trigger_r"],.955565637)
        self.assertGreater(x["by_first"]["stock"]["scaled_pct"],0)
        self.assertLess(x["by_first"]["resident"]["scaled_pct"],0)
        self.assertEqual(x["by_trigger"]["8"]["pairs"],2)
        self.assertLess(x["omitted"]["1"]["log_ratio_r"],0)
        self.assertTrue(all(q["b_pct"]>3 for q in x["omitted"].values()))
        self.assertEqual(sum(q["scaled_pct"]<0 for q in x["omitted"].values()),5)

    def test_reject(self):
        with self.assertRaises(ValueError):
            H["read"](ROOT/"index.json","f"*64)
        def get(name):
            return json.loads((ROOT/name).read_bytes())
        plan=get("data/plan.json")
        records=[get(f"data/{i:02}.json") for i in range(12)]
        report=get("verified.json")
        for change in (lambda x:x.update(arm="stock"),lambda x:x["events"][0].update(value=8),
                       lambda x:x["events"][0]["agent_b"].update(first_ns=1),
                       lambda x:x["events"][0]["agent_a"].update(cache_sha256="f"*64),
                       lambda x:x["marker"]["b"].update(calls=[0,0,0])):
            modified=deepcopy(records[0])
            change(modified)
            with self.assertRaises(ValueError):
                H["recover"](plan,[modified,*records[1:]],report)
        rows=H["recover"](plan,records,report)
        with self.assertRaises(ValueError):
            H["analyze"](rows,dict(report["summary"],advance=False))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("folder",type=Path)
    opts,rest=parser.parse_known_args()
    ROOT=opts.folder
    unittest.main(argv=["test_sensitivity.py",*rest])
