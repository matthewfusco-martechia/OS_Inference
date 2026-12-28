"""Exercise capture-side checks with model-free examples and a local tokenizer."""
from copy import deepcopy
from pathlib import Path
import runpy
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
C = runpy.run_path(str(HERE/"contract.py"))
T = runpy.run_path(str(HERE/"check_live_test.py"))
encode = C["encode"]


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = C["S"]["context"](C["ROOT"],TOKENIZER)
        cls.plan = C["plan"](cls.ctx,"a"*64,C["DIGEST"])

    def data(self):
        rows = T["example"]()
        for row in rows:
            row["run"] = C["CMD"][1]
            for k in ("agent","chat"):
                job = row[k]
                ref = self.plan["original"]["forced-"+C["SLOTS"][job["slot"]]]
                job["ids"] = ref["ids"][:len(job["ids"])]
                job["prompt_sha256"] = ref["prompt_sha256"]
                if job["status"]=="served":
                    job.update({x:ref[x] for x in ("cache_sha256","active_tokens")})
            for key in ("before","after"):
                for slot,entry in row[key].items():
                    ref = self.plan["original"]["forced-"+C["SLOTS"][int(slot)]]
                    entry.update({x:ref[x] for x in ("cache_sha256","active_tokens")})
        return rows

    def test_offset(self):
        rows = self.data()
        shifted = [C["relative"](r,20) for r in rows]
        self.assertEqual(shifted[0]["agent"]["ids"],rows[0]["agent"]["ids"])
        self.assertEqual(shifted[0]["agent"]["token_times_ns"][3],rows[0]["agent"]["token_times_ns"][3]-20)
        self.assertEqual(shifted[1]["agent"]["admission"],rows[1]["agent"]["admission"])
        with self.assertRaises(ValueError):
            C["relative"](rows[1],rows[1]["chat"]["received_ns"])

    def test_actions(self):
        rows = self.data()
        check = lambda: C["service"](self.ctx,self.plan,rows,10000)
        out = check()
        self.assertEqual(out["matched_ids"],668)
        self.assertEqual(out["exact_commits"],10)
        self.assertEqual(out["reused_tokens"],4*6144)
        self.assertEqual(out["nonpublications"],8)
        self.assertEqual(out["revoked_retries_denied"],6)
        for bad in (lambda r:r[1]["chat"]["ids"].pop(),
                    lambda r:r[7]["agent"].update(cache_sha256="f"*64),
                    lambda r:r[3].update(phase="cancel_foreground"),
                    lambda r:r[4]["agent"]["admission"].update(accepted=True),
                    lambda r:r[6]["chat"].update(reused=0),
                    lambda r:r[0]["chat"].update(prompt_sha256="d"*64),
                    lambda r:r[8]["actions"][0].update(external=False),
                    lambda r:r[2].update(audited_ns=9001)):
            rows = self.data()
            bad(rows)
            with self.assertRaises(ValueError):
                check()

    def test_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            raw = encode(self.plan)
            pin = C["digest"](raw)
            (root/"plan.json").write_bytes(raw)
            for p in (None,pin[:-1],"b"*64):
                with self.assertRaises(ValueError):
                    C["validate"](self.ctx,root,p)
            self.assertEqual(C["validate"](self.ctx,root,pin)["revision"],C["REV"])
            for obj in (dict(self.plan,deadline_s=4000),dict(self.plan,secondary="0"*64),
                        dict(self.plan,sources="a"*64),dict(self.plan,hold_until_ack=False)):
                raw = encode(obj)
                (root/"plan.json").write_bytes(raw)
                with self.assertRaises(ValueError):
                    C["validate"](self.ctx,root,C["digest"](raw))

    def test_replay(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            raw = encode(self.plan)
            pin = C["digest"](raw)
            (root/"plan.json").write_bytes(raw)
            (root/"started").write_text(pin+"\n")
            (root/"events.jsonl").write_bytes(b"".join(encode(row) for row in self.data()))
            counter = dict(resident_bytes=1000,dirty_bytes=650,swapped_or_compressed_bytes=50,
                           reclaimable_bytes=0,clean_bytes=400,wired_bytes=1050)
            obs = dict(rows={"mapped file":counter,"TOTAL":counter},seconds=1.0)
            trace = dict(command=C["CMD"],binary_sha256=self.plan["binary"],power_start="AC Power",
                         power_end="AC Power",attempted=1,samples=[obs],missed=[],swapouts=0,
                         sampled_peak_bytes=1050,elapsed_s=2.,wall_s=2.)
            meta = dict(trace=trace,started_ns=1000,ended_ns=2_000_001_000,elapsed_ns=2_000_000_000,
                        ack_ns=1_600_000_000,swap_before=15,swap_after=15,pin=pin)

            def verify(m):
                (root/"trace.json").write_bytes(encode(m))
                return C["review"](self.ctx,root,pin)

            self.assertTrue(verify(meta)["signal_eligible"])
            for k,v in (("swap_after",16),("elapsed_ns",1000),("pin","b"*64),("ack_ns",500_000)):
                with self.assertRaises(ValueError):
                    verify(dict(meta,**{k:v}))
            other = deepcopy(meta)
            other["trace"].update(missed=[1.8],attempted=2)
            self.assertFalse(verify(other)["signal_eligible"])
            (root/"started").write_text("1"*64+"\n")
            with self.assertRaises(ValueError):
                verify(meta)


if __name__=="__main__":
    TOKENIZER = Path(sys.argv.pop(1))
    unittest.main()
