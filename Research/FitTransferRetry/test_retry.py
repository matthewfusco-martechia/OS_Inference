from copy import deepcopy
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE/"retry.py"))
T = runpy.run_path(str(HERE.parent/"FitTransfer/test_review.py"))
X = R["X"]


class Retry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = X["_parents"]()[0]

    def test_design(self):
        plan = R["register"](self.ctx)
        self.assertEqual(sum(j["transfer"] for j in plan["jobs"]), 6)
        self.assertEqual(len(set(j["prompt"] for j in plan["jobs"])), 7)
        self.assertFalse(plan["launch_allowed"])

    def test_panel(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=HERE) as tmp:
            auth, plan, report = T["panel"](Path(tmp))
            ctx = X["_accept"](plan, report, auth)
            w = T["writer"](Path(tmp)/"data",ctx)
            rows = []
            for i, (name,mode) in enumerate(X["SCHEDULE"]):
                w.add(i)
                raw = R["json"].loads((w.root/f"{i:02}.result.json").read_bytes())
                ids = raw["token_ids"]
                end = ids.index(151645)
                kv = raw["active_kv"]
                final = kv["final"]
                n = 32704 + end
                header = R["V"]["header"]("k32",kv["prompt_sha256"],32704,32767)
                header = header.replace(b"|32767|", f"|{n}|".encode())
                root = R["sha256"](header + ("root\n"+"\n".join(final["planes"])+"\n").encode())
                final.update(active_tokens=n, active_bytes=n*48640, sha256=root.hexdigest())
                rows.append(dict(index=i, name=name, mode=mode, assisted=False, reuse=0,
                                 finish="eos", token_ids=ids[:end+1], forced_ids=ids, active_kv=kv))
            doc = w.s.replay(w.root,w.pin,w.evidence())
            def check(data):
                return R["check_panel"](ctx,T["TOK"],doc,data)
            grades = check(rows)
            self.assertEqual(sum(g["correct"] for g in grades[5::3]),32)
            for change in (dict(finish="limit"),dict(reuse=1),dict(assisted=True),
                           dict(token_ids=rows[0]["forced_ids"]),dict(forced_ids=[0]*64)):
                bad = deepcopy(rows)
                bad[0].update(change)
                with self.assertRaises(ValueError):
                    check(bad)
            bad = deepcopy(rows)
            bad[1]["active_kv"]["final"]["planes"].reverse()
            with self.assertRaises(ValueError):
                check(bad)
            with self.assertRaises(ValueError):
                check(rows[:-1])


if __name__ == "__main__":
    unittest.main()
