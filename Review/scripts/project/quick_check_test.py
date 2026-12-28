"""Cross-check the warm command ledger against the verified full suite."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import runpy
import unittest

here = Path(__file__).resolve().parent
qc = runpy.run_path(str(here/"quick_check.py"))
parse,encode,replay = (qc[k] for k in ("parse","encode","replay"))
full = parse((here.parents[1]/"docs/prefill/project-cycle/evidence/stock-v7.json").read_bytes())


class Quick(unittest.TestCase):
    def setUp(self):
        names = qc["test_index"](full["first"],True)
        first = {s:{k:r for k,r in g.items() if s+"/"+k in names}
                 for s,g in full["first"].items()}
        self.data = dict(schema=1,revision=full["revision"],script=qc["RUNNER"],
                         command=["bash","scripts/check.sh","--strict"],warm=True,
                         summary="7 passed, 0 failed, 0 not run",power=["AC Power"]*2,swapouts=0,
                         steps={s:10 for s in qc["SUITES"]},elapsed_ns=70_000_000_000,
                         wall_ns=70_000_000_000,first=first,
                         outputs_sha256=sha256(encode([full["direct"],full["quick"]])).hexdigest(),
                         stock_sha256=sha256(encode(full)).hexdigest())

    def test_counts_and_timing(self):
        d = replay(self.data,full)
        self.assertEqual([d[k] for k in ("quick_passed","quick_skipped","omitted_slow")],[76,25,43])
        self.assertTrue(d["within_budget"])
        self.data.update(elapsed_ns=600_000_000_000,wall_ns=600_000_000_000)
        self.data["steps"]["unit-tests"] += 530
        self.assertFalse(replay(self.data,full)["within_budget"])

    def test_corruption(self):
        for key,v in [("power",["AC Power","Battery Power"]),("wall_ns",1),("swapouts",2),
                      ("stock_sha256","1"*64),("outputs_sha256","1"*64),("warm",False),
                      ("command",["bash","scripts/check.sh"]),("steps",{}),("revision","0"*40),
                      ("schema",2),("local_secret",1)]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                replay(dict(self.data,**{key:v}),full)

    def test_missing_unit(self):
        d = deepcopy(self.data)
        del d["first"]["OscillaEngineTests"]
        with self.assertRaises(ValueError):
            replay(d,full)


if __name__=="__main__":
    unittest.main()
