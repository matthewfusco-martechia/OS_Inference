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

    def receipts(self,ctx,doc,results,rows):
        C = runpy.run_path(str(HERE/"receipts.py"))
        def chain():
            return C["_Chain"](ctx,T["TOK"],doc,[r["forced_ids"] for r in rows],"a"*64,"b"*64,"c"*64)
        c = chain()
        trace = dict(before=dict(cpu_idle_pct=[82,83],gpu_busy_pct=5),power="AC Power",swapins=0,swapouts=0,
                     exit=0,elapsed_ns=3000000000,startup_observed=True,
                     samples=[dict(ns=i*1000000000,bytes=5000) for i in (1,2)])
        for raw,row in zip(results,rows,strict=True):
            ids = row["token_ids"]
            raw.update(prompt_ids=None,text=None,token_ids=ids,callback_ns=list(range(1,len(ids)+1)),
                       forced_evidence=doc["evidence"],native_active_rows=32703+len(ids),finish="eos")
            receipt = dict(attempt=c.next_attempt(),trace=trace,result=raw)
            if not row["index"]:
                first = deepcopy(receipt)
            summary = c.collect(receipt,C["pin"](receipt))
            self.assertEqual(summary["transfer_correct"],6 if row["index"]==20 else None)
        self.assertTrue(summary["complete"])
        with self.assertRaises(ValueError):
            c.next_attempt()
        for section,key,value in (("attempt","index",1),("attempt","binary","f"*64),
                ("result","forced_evidence","e"*64),("trace","startup_observed",False),
                ("trace","swapins",1),("trace","swapins",None),("trace","swapouts",1),
                ("trace","before",dict(cpu_idle_pct=[64,90],gpu_busy_pct=0)),
                ("trace","before",dict(cpu_idle_pct=[90,90],gpu_busy_pct=16)),
                ("result","resident_bytes",12<<30),
                ("result","reused_tokens",1),("result","token_ids",[151645])):
            bad = deepcopy(first)
            bad[section][key] = value
            c = chain()
            with self.assertRaises(ValueError):
                c.collect(bad,C["pin"](bad))
            self.assertEqual(c.summary()["spent"],1)
            with self.assertRaises(ValueError):
                c.next_attempt()
        c = chain()
        fail = dict(attempt=c.next_attempt(),failure="load")
        self.assertEqual(c.collect(fail,C["pin"](fail))["first_failure"]["reason"],"load")
        with self.assertRaises(ValueError):
            c.collect(first,C["pin"](first))

    def test_panel(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=HERE) as tmp:
            auth, plan, report = T["panel"](Path(tmp))
            ctx = X["_accept"](plan, report, auth)
            w = T["writer"](Path(tmp)/"data",ctx)
            rows = []
            results = []
            for i, (name,mode) in enumerate(X["SCHEDULE"]):
                w.add(i)
                raw = R["json"].loads((w.root/f"{i:02}.result.json").read_bytes())
                results.append(raw)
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
            self.receipts(ctx,doc,results,rows)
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
