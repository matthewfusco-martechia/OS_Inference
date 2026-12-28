"""CPU-only invariants and rejection tests. Pass the same local tokenizer used for the study."""
from copy import deepcopy
from pathlib import Path
import runpy
import sys
import unittest

M = runpy.run_path(str(Path(__file__).resolve().with_name("study.py")))
S,D,A = (M[k] for k in ("S","D","A"))
ROOT = M["ROOT"]
BIN = "1"*64


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = S["context"](ROOT,TOKENIZER)

    def test_coverage_and_rollback(self):
        for n in (8192,32704):
            plan = M["make_plan"](self.ctx,n,"screen",BIN)
            self.assertEqual(len(plan["commands"]),42)
            seen = {}
            for job in plan["commands"][10:]:
                seen.setdefault(tuple(job[5:]),set()).add("".join(job[3:5]))
            self.assertEqual(len(seen),8)
            for modes in seen.values():
                self.assertEqual(modes,{"00","10","01","11"})
            for p in D["PROFILES"]:
                all_jobs = M["make_plan"](self.ctx,n,p,BIN)["commands"]
                self.assertEqual(len(all_jobs),len({j[1] for j in all_jobs}))
                self.assertTrue(all(len(j[1])<64 for j in all_jobs))

    def test_grants_and_width(self):
        for n in (8192,32704):
            cases = D["inputs"](self.ctx,n)
            self.assertEqual(cases["chat_long"]["length"],1024)
            for b,reason in D["B_REASON"].items():
                cmd = ["combined","xyz","natural","1","1","read-250","agent_a",b,"chat_long"]
                self.assertEqual(D["mode"](cmd)["sharing"],reason)
                ledger,reject = D["account"](cases,cmd)
                cap = D["CAP"][n] if b=="agent_b" else 0
                self.assertEqual(ledger["agent_a"][0]["shared_rows"],cap)
                self.assertEqual(ledger[b][0]["shared_rows"],cap)
                self.assertEqual(ledger["chat_long"][0]["shared_rows"],0)
                self.assertEqual(ledger["chat_long"][0]["paused"],ledger["agent_a"][0]["extra"])
                self.assertEqual(ledger["chat_long"][1],int(67.5*2**20))
                self.assertEqual(bool(reject),n==32704 and cap==0)

    def test_overflow_and_retry(self):
        data = D["inputs"](self.ctx,32704)
        jobs = D["commands"](32704,"smoke")
        ledger,deny = D["account"](data,jobs[9])
        self.assertEqual(deny["required"],int(2992.5*2**20))
        self.assertEqual(ledger["agent_b"][0]["held"],0)
        self.assertEqual(ledger["chat_short"][1],int(1462.5*2**20))
        ledger,deny = D["account"](data,jobs[12])
        self.assertEqual(deny["required"],int(3015*2**20))
        self.assertEqual(ledger["agent_b"][0]["held"],int(22.5*2**20))
        self.assertEqual(ledger["chat_short"][1],int(22.5*2**20))
        self.assertEqual(ledger["agent_b"][1],int(1462.5*2**20))

    def test_membership(self):
        for n in (8192,32704):
            anchors = M["anchors"](self.ctx,n)
            self.assertEqual(len(anchors),6)
            for name in S["NAMES"]:
                forced,natural = (anchors[tag+"-"+name] for tag in ("forced","natural"))
                self.assertEqual(len(forced["ids"]),64)
                self.assertEqual(S["stopped"](forced["ids"]),natural["ids"])
                self.assertNotEqual(forced["cache_sha256"],natural["cache_sha256"])
        with self.assertRaises(ValueError):
            D["mode"](["combined","xyz","natural","1","1","read-250","agent_a","foreign_scope","chat_short"])

    def test_predictions_and_kv(self):
        anchor = M["anchors"](self.ctx,8192)["forced-agent_a"]
        refs,owners = {},{}
        def submit(r,solo):
            A["compare_answer"](r,{}, "agent_a",solo,True,refs,owners)
        submit(anchor,True)
        submit(anchor,False)
        for k in ("ids","cache_sha256"):
            row = deepcopy(anchor)
            if k=="ids":
                row[k][-1] ^= 1
            else:
                row[k] = "a"*64
            with self.assertRaises(ValueError):
                submit(row,False)

    def test_preemption(self):
        a = dict(layer_events_ns=[200_000_000,251_000_000],clock_ns=1_000_000,begin_ns=2_000_000,
                 first_ns=600_000_000,end_ns=700_000_000,resume_ns=520_000_000)
        b = dict(start_ns=710_000_000,end_ns=900_000_000)
        t = dict(arrival_ns=251_000_000,start_ns=251_000_000,end_ns=510_000_000)
        expected = dict(priority=True,service="layer",trigger="read-250")
        A["interruption"]([a,b,t],expected,None)
        for bad in (dict(resume_ns=None),dict(resume_ns=490_000_000),
                    dict(layer_events_ns=[251_000_000,252_000_000]),dict(layer_events_ns=[])):
            with self.assertRaises(ValueError):
                A["interruption"]([dict(a,**bad),b,t],expected,None)
        a.update(layer_events_ns=[],ids=[1]*9,token_times_ns=[i*30_000_000+41_000_000 for i in range(8)]+[650_000_000])
        expected.update(service="decode",trigger="decode-8")
        A["interruption"]([a,b,t],expected,None)
        with self.assertRaises(ValueError):
            A["interruption"]([a,b,dict(t,arrival_ns=250_000_000)],expected,None)

    def test_cancel_and_revoke(self):
        snap = {"0":{"cache_sha256":"a"*64},"1":{"cache_sha256":"b"*64},"2":{"cache_sha256":"c"*64}}
        prior = {k:snap[k] for k in ("0","2")}
        b = dict(ids=[1,2,3,4,5],start_ns=20,end_ns=30,admission={})
        contract = dict(start_ns=10,end_ns=17,token_times_ns=[11,12,13,14],before=prior,after=prior,
                        ids=[1,2,3,4],admission={},revoke_ns=35,revoked_ns=36,revoked_calls=3,removals=1)
        def confirm(c):
            a = dict(deferral=None,contract=c,done_ns=31,final_audit_ns=2)
            return A["snapshots"]([a,b,{}],dict(trigger="contract",priority=True),None,deepcopy(snap),40)
        self.assertEqual(confirm(contract),36)
        for bad in (dict(after=snap),dict(revoke_ns=14),dict(ids=[1,2,3]),dict(removals=0),
                    dict(token_times_ns=[11,12,13,21]),dict(revoked_calls=2)):
            with self.assertRaises(ValueError):
                confirm(dict(contract,**bad))

    def test_threshold_order_and_counts(self):
        for profile in D["PROFILES"][3:]:
            rounds = D["commands"](8192,profile)[6:]
            self.assertEqual(len(rounds),200)
            self.assertEqual(sum(r[5]!="alone" for r in rounds[::2]),50)
            self.assertTrue(all(sum(r[5]=="alone" for r in rounds[i:i+2])==1 for i in range(0,200,2)))
            arrivals = [r[5] for r in rounds if r[5]!="alone"]
            self.assertEqual(len(set(arrivals)),100 if profile.endswith("read") else 2)
            self.assertEqual(sum(x.startswith("decode-8") for x in arrivals),
                             50 if profile.endswith("decode") else 0)

    def test_p95(self):
        def trial(loaded,ms):
            return dict(loaded=loaded,ticket_ns=int(ms*1e6),ticket_ok=True,all_visible=True,exact=1,
                        count=1,elapsed_s=1.0,agents_end_ns=5000,sampled_peak_bytes=8<<30,missed_polls=0,
                        sampled_below_12_gib=True,swapouts=0,deferred=False,contract=False,required=1)
        rows = [trial(False,100)]*6
        for i in range(100):
            rows += [trial(False,100), trial(True,600 if i>=95 else 110)]
        report = D["summarize"](rows,"short-read")
        self.assertEqual(report["loaded"]["max_ms"],600)
        self.assertEqual(report["loaded"]["p95_ms"],110)
        self.assertTrue(report["p95_pass"])
        rows[-11]["ticket_ns"]=111_000_000
        self.assertFalse(D["summarize"](rows,"short-read")["p95_pass"])
        with self.assertRaises(ValueError):
            D["summarize"](rows[:-1],"short-read")


if __name__=="__main__":
    TOKENIZER = Path(sys.argv.pop(1))
    unittest.main()
