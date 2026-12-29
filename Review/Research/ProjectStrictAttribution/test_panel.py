"""Protect the paired denominator and independently check decoded answers when a tokenizer is supplied."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import re
import runpy
import unittest

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"panel.py"))
Q = S["Q"]
ap = ArgumentParser(add_help=False)
ap.add_argument("--tokenizer",type=Path)
args,rest = ap.parse_known_args()


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = S["snapshot"]()

    def test_denominators(self):
        def table(header,rows,caption):
            self.assertTrue(all(len(row)==len(header) for row in rows))
            return str(rows)
        text = S["display"](self.r,table)
        for label in ("12 requests","70 fixed-length","28 natural","4/10","8/10","36/64","61/64",
                      "7 failed","4 of those","Only 1 ended","two edits","10 failed combinations"):
            self.assertIn(label,text)
        self.assertNotIn("4/12",text)

    def test_no_reassignment(self):
        for key,value in [("release_qualified",True),("natural_replies",98),("excluded",[]),
                          ("paired",self.r["observed"]),("unique_demands",98)]:
            with self.assertRaises(ValueError):
                S["verify"](dict(self.r,**{key:value}))
        x = deepcopy(self.r)
        x["failures"][0]["raw"] += 1
        with self.assertRaises(ValueError):
            S["verify"](x)

    @unittest.skipUnless(args.tokenizer,"supply --tokenizer for independent decoded checks")
    def test_tokenized_grades(self):
        base = HERE.parents[1]/"scripts/project"
        for file,pin in {"verify.py":"f9bc231eddc25c3961ede3b296646b96e2eeaf078a12aabd38272bfe3257c64b",
                         "workload.py":"b13f8c72861114dcdb6981be78320d0639d35be4460ed08f3558431a69b90841"}.items():
            path=base/file
            self.assertEqual(path.resolve(),path)
            self.assertEqual(sha256(path.read_bytes()).hexdigest(),pin)
        h = runpy.run_path(str(base/"verify.py"))
        t = h["workload"]["tokenizer"](args.tokenizer)
        checks = replies = 0
        for case in Q["gather"](Q["BANK"]).cases.values():
            g=case["gold"]
            name=case["name"].removeprefix("edited_")
            seed=dict(field_names=list(g),expected=list(g.values()),session="owner" if name=="baseline" else name)
            for _,(ids,grade,counts) in case["arms"].items():
                for natural in set(x for _,x in counts):
                    sub=ids[:grade["stop_index"]+1] if natural else ids
                    out=h["score"](t,sub,seed)
                    self.assertFalse(out["foreign_visible"] or out["foreign_anywhere"])
                    self.assertEqual(out["correct"],grade["fields"])
                    self.assertEqual(out["exact"],grade["strict"])
                    self.assertEqual(out["stopped"],grade["stopped"])
                    self.assertEqual(out["malformed_runs"],len(grade["malformed"]))
                    answer=t.decode(sub[:grade["stop_index"]],skip_special_tokens=True)
                    self.assertEqual(re.findall(r"\d+",answer),grade["runs"])
                    checks += 1
                    replies += sum(n for (_,y),n in counts.items() if natural==y)
        self.assertEqual((checks,replies),(26,98))


if __name__=="__main__":
    unittest.main(argv=["test_panel.py",*rest])
