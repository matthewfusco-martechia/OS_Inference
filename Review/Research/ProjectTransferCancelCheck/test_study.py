"""CPU-only mutations over the sealed transfer parent and fabricated cancel receipts."""
from argparse import ArgumentParser, Namespace
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

HERE = Path(__file__).resolve().parent
m = runpy.run_path(str(HERE/"study.py"))
encode,digest = m["encode"],m["digest"]
BINARY = "a"*64


def sample(ctx,pin,i):
    # Borrow the shape of three different late arrivals. No claim about how
    # long cancellations take. Callback and sampler clocks are synthetic.
    src = m["EDGE"]/f"{(1,2,9)[i]:02}.json"
    row = ctx[0]["parse"](src.read_bytes())
    del row["marker"],row["arm"]
    cmd = m["CMD"][i]
    e, = row["events"]
    a,b,c = (e[k] for k in ("agent_a","agent_b","chat"))
    row.update(index=i,pin=pin)
    row["started_ns"] += 5_000_000_000_000
    row["ended_ns"] += 5_000_000_000_000
    row["trace"].update(command=cmd,binary_sha256=BINARY)
    row["trace"]["samples"][0]["seconds"] += .001
    for job in (a,b,c):
        job["callback_times_ns"][1] += 1
    joined = e["reply_ns"]+2
    proof = dict(fault=cmd[2],wait_start_ns=e["signal_ns"]+1,joined_ns=joined,
                 wait_limit_ms=5000,queued_ns=joined+2,cancel_ns=None,transfer=deepcopy(e["between"]),
                 separate=True,same_receipt=True,queued_in_gap=True,request_count=1,direct_retries=0,
                 resolution="delivered" if not i else "refused",idle=True,published=i==0)
    e.update(run=cmd[1],probe=proof)
    assert proof["queued_ns"]+100 < b["received_ns"]
    if not i:
        return row
    e.update(disposition="cancelled",between=None)
    del e["final"]["2"]
    b["allocated_bytes"] -= 512*46080
    c.update(status="cancelled",gate_ns=None,reused=None,allocated_bytes=None,
             active_tokens=None,cache_sha256=None)
    if i==1:
        e.update(route="gap")
        proof.update(transfer=None,cancel_ns=proof["queued_ns"]+5)
        c.update(ids=[],token_times_ns=[],callback_times_ns=[],begin_ns=None,first_ns=None,
                 last_ns=None,visible_ns=None,return_ns=None,admission=None,first_callback_ns=None)
        b["resume_ns"]=None
        b["polls"]=[dict(layer=k,rows=32703 if k<40 else 32704,at_ns=b["opened_ns"]+k*10_000)
                    for k in range(1,41)]+[dict(layer=0,rows=32704,at_ns=b["drained_ns"]+1)]
    else:
        for k in ("ids","token_times_ns","callback_times_ns"):
            c[k] = c[k][:4]
        c["last_ns"] = c["token_times_ns"][-1]
        proof["cancel_ns"] = c["callback_times_ns"][-1]+4
    e["outcome_ns"] = c["end_ns"] = proof["cancel_ns"]+3
    return row


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = m["S"]["context"](m["ROOT"],TOKENIZER)
        cls.study = m["Study"](cls.ctx)
        cls.plan = cls.study.plan(BINARY)
        cls.pin = digest(encode(cls.plan))
        cls.rows = [sample(cls.ctx,cls.pin,i) for i in range(3)]

    def setUp(self):
        tmp = TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.runroot = Path(tmp.name)/"local"
        self.out = Path(tmp.name)/"data"
        self.runroot.mkdir()
        (self.runroot/"plan.json").write_bytes(encode(self.plan))

    def drive(self,i,edit=None,error=False):
        seen = []
        def capture(ctx,args,p):
            seen.append(args.index)
            (args.root/f"{i:02}.stderr").write_bytes(b"")
            if error:
                raise ValueError("never archive arbitrary text")
            row = deepcopy(self.rows[i])
            if edit:
                edit(row)
            return row
        args = Namespace(index=i,root=self.runroot,pin=self.pin)
        f = self.study.step.__func__
        def temp(**kwargs):
            return TemporaryDirectory(dir=HERE,**kwargs)
        with patch.dict(f.__globals__,dict(capture=capture,attest=lambda *_:BINARY,TemporaryDirectory=temp)):
            result = self.study.step(args)
        self.assertEqual(seen,[i])
        return result

    def adverse(self,i,*edits):
        for edit in edits:
            with self.subTest(i=i,edit=edit):
                rows=deepcopy(self.rows[:i+1])
                v=rows[-1]
                for key in edit[:-2]:
                    v=v[key]
                v[edit[-2]]=edit[-1]
                with self.assertRaises(ValueError):
                    self.study.analyze(self.plan,self.pin,rows)

    def mutate(self,i,*edits):
        self.adverse(i,*(("events",0,*v) for v in edits))

    def test_seal_and_replay(self):
        for i in range(3):
            r=self.drive(i)
            self.assertEqual(r["verified"],i+1)
            self.assertEqual(r["complete"],i==2)
        self.assertFalse(r["failures"] or r["timing_eligible"] or r["release_qualified"])
        self.assertTrue(r["contract_verified"] and r["prior_32k_a_miss"])
        self.assertEqual((r["matched_agent_ids"],r["committed_chat_ids"],r["cancelled_prefix_ids"],
                          r["total_delivered_ids"],r["matched_active_states"]),(147,7,4,158,7))
        self.assertEqual([v["retained"] for v in r["runs"]],[1675100160,1651507200,1651507200])
        self.assertEqual([v["transferred"] for v in r["runs"]],[True,False,True])
        self.assertTrue(all(not v["agent_a_exact"] and v["agent_b_exact"] for v in r["runs"]))
        self.assertEqual(r,self.study.seal(self.runroot,self.pin,self.out))
        self.assertEqual(r,m["replay"](self.out,self.pin,r["stamp"],TOKENIZER))
        with self.assertRaises(ValueError):
            m["replay"](self.out,self.pin,"f"*64,TOKENIZER)
        (self.out/"02.started").write_bytes((self.out/"01.started").read_bytes())
        with self.assertRaises(ValueError):
            self.study.collect(self.out,self.pin)

    def test_catalog_and_public_report(self):
        view=runpy.run_path(str(HERE.parent/"ProjectOutcomes/report.py"))
        for i in range(3):
            r=self.drive(i)
        check=view["B"]["transfer_check"]
        def validate(result):
            check(result,self.pin,r["stamp"],False,r["parent"])
        validate(r)
        html=view["transfer_check"]("synthetic",r)
        self.assertIn("four before cancellation",html)
        self.assertIn("A still failed",html)
        for field,value in (("matched_agent_ids",146),("total_delivered_ids",154),
                            ("prior_32k_a_miss",False),("timing_eligible",True),
                            ("parent",{}),("verified",2)):
            with self.subTest(field=field),self.assertRaises(ValueError):
                validate(dict(r,**{field:value}))
        for field,value in (("retained",1675100160),("committed",True),("chat_ids",7),
                            ("transferred",False),("sampled_peak_bytes",12*2**30)):
            bad=deepcopy(r)
            bad["runs"][2][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                validate(bad)

    def test_anchors_and_source_pins(self):
        self.assertEqual([len(t["ids"]) for t in self.plan["controls"]],[21,28,7])
        self.assertFalse(any(self.plan["scores"]["agent_a"]["correct"].values()))
        for field in ("pin","evidence"):
            wrong = dict(m["PARENT"],**{field:"a"*64})
            with patch.dict(m["parent"].__globals__,{"PARENT":wrong}),self.assertRaises(ValueError):
                m["Study"](self.ctx)
        with self.assertRaises(ValueError):
            self.study.plan(self.study.old["binary"])
        for key,change in (("commands",self.plan["commands"][::-1]),("parent",{}),("stage","b"*64),
                           ("controls",[]),("timing_eligible",True),("revision","x"),("scores",{})):
            raw=encode(dict(self.plan,**{key:change}))
            (self.runroot/"plan.json").write_bytes(raw)
            with self.assertRaises(ValueError):
                self.study.collect(self.runroot,digest(raw))

    def test_private_collector_adapter(self):
        # Exercise the same command and nested event normalization in memory.
        # Neither the platform checks nor Popen may touch the actual host.
        args = Namespace(root=self.runroot,pin=self.pin,index=2,model=self.runroot,
                         fixtures=self.runroot,binary=self.runroot/"project-probe")
        p = self.plan
        driver = SimpleNamespace(power=lambda:"AC Power",platform=lambda:p["host"],
                                 system_swaps=lambda:0,verify=self.ctx[0])
        captured = {}
        def launch(cmd,**kw):
            captured.update(cmd=cmd,env=kw["env"])
            return MagicMock()
        def receive(child,trace,start,driver,before):
            return 42,[encode(dict(a_ns=start+1,probe=dict(stamps_ns=[start+2,start+3]),
                                   nothing_ns=None,wait_limit_ms=5000))]
        context = (dict(self.ctx[0],chat=dict(load_driver=lambda:driver)),*self.ctx[1:])
        wrapper=m["bind"](m["launch"],subprocess=SimpleNamespace(Popen=launch))
        simulated=m["bind"](m["capture"],receive=receive,subprocess=SimpleNamespace(Popen=wrapper,PIPE=None))
        with patch.dict(m["os"].environ,{"OS_LOCAL_M5_QUEUE":"1","OS_RESEARCH_ARCHIVE":"not-forwarded"}):
            r=simulated(context,args,dict(p,device=p["host"],binary_sha256=p["binary"]))
        self.assertEqual(captured["cmd"],[args.binary,args.fixtures,"32704",*m["CMD"][2]])
        self.assertNotIn("OS_RESEARCH_ARCHIVE",captured["env"])
        for name in ("OS_LOCAL_M5_QUEUE","OS_PROJECT_HANDOFF","OS_REQUIRE_POWER","OS_CORE_QUEUE",
                     "HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","OS_PROJECT_COMBINED_ACK"):
            self.assertEqual(captured["env"][name],"1")
        self.assertEqual(r["events"],[dict(a_ns=1,probe=dict(stamps_ns=[2,3]),
                                            nothing_ns=None,wait_limit_ms=5000)])

    def test_cancelled_states_and_active_storage(self):
        for i in (1,2):
            self.mutate(i,("probe","published",True),("probe","resolution","delivered"),
                        ("final","2",self.rows[0]["events"][0]["final"]["2"]),
                        ("chat","active_tokens",163),("chat","cache_sha256","a"*64),
                        ("chat","allocated_bytes",0),("chat","reused",0),("chat","gate_ns",1),
                        ("agent_b","allocated_bytes",1675100160),("agent_b","reused",0),
                        ("agent_a","ids",-1,151643),("agent_b","cache_sha256","b"*64),
                        ("agent_b","admission","candidate",1415577600),("final","0","active_tokens",32731))
        self.mutate(0,("probe","transfer",None),("between",None),("chat","status","cancelled"),
                    ("probe","cancel_ns",1),("probe","published",False),("chat","ids",-1,0))

    def test_exact_cancellation_phase(self):
        e=self.rows[2]["events"][0]
        c=e["chat"]
        self.mutate(2,("chat","ids",c["ids"]+[20]),("chat","ids",c["ids"][:3]),
                    ("chat","ids",3,0),("chat","token_times_ns",c["token_times_ns"][:-1]),
                    ("probe","cancel_ns",c["callback_times_ns"][3]-1),
                    ("probe","cancel_ns",c["end_ns"]+1),
                    ("probe","transfer",None),("between",e["probe"]["transfer"]),
                    ("probe","transfer","admitted_ns",e["agent_b"]["opened_ns"]-1),
                    ("agent_b","polls",0,"layer",2),("agent_b","resume_ns",c["last_ns"]-1),
                    ("chat","admission","paused",0),("chat","return_ns",None))
        self.mutate(1,("chat","ids",c["ids"]),("chat","begin_ns",1),("chat","first_ns",1),
                    ("chat","admission",c["admission"]),("probe","transfer",e["probe"]["transfer"]),
                    ("probe","cancel_ns",self.rows[1]["events"][0]["agent_b"]["opened_ns"]),
                    ("route","agent_b"),("agent_b","polls",e["agent_b"]["polls"]))

    def test_original_receipt_and_no_direct_resubmission(self):
        for i in range(3):
            e=self.rows[i]["events"][0]
            self.mutate(i,("probe","idle",False),("probe","request_count",2),("probe","direct_retries",1),
                        ("probe","separate",False),("probe","queued_in_gap",False),
                        ("probe","same_receipt",1),("probe","wait_limit_ms",4000),
                        ("trigger","token"),("owner_denied",False),("chat","received_ns",e["received_ns"]+1),
                        ("chat","enqueued_ns",e["submit_ns"]+1),("probe","joined_ns",e["reply_ns"]-1),
                        ("probe","queued_ns",e["agent_b"]["opened_ns"]+1),("submit_ns",e["signal_ns"]-1),
                        ("probe","joined_ns",e["probe"]["wait_start_ns"]+5_000_000_001))

    def test_swaps_and_sampling(self):
        r=self.rows[0]
        self.adverse(0,("ack_ns",r["events"][0]["audited_ns"]-1),
                     ("started_ns",self.study.after),("swap_after",r["swap_after"]+1),
                     ("trace","power_end","Battery Power"),("trace","binary_sha256","b"*64),
                     ("trace","samples",-1,"seconds",0),("trace","sampled_peak_bytes",100))
        def miss(row):
            t=row["trace"]
            t["samples"].pop(0)
            t["missed"]=[.75]
            t["samples"][0]["seconds"]=1.5
        r=self.drive(0,miss)
        self.assertEqual(r["failures"],[dict(index=0,reason="missed memory polls")])
        with self.assertRaises(ValueError):
            self.drive(1)

    def test_interruption_failure_and_stale_attempt(self):
        with self.assertRaises(ValueError):
            self.drive(1)
        self.drive(0)
        with self.assertRaises(ValueError):
            self.study.seal(self.runroot,self.pin,self.out)
        r=self.drive(1,error=True)
        with self.assertRaises(ValueError):
            self.drive(2)
        self.assertEqual(r["failures"],[dict(index=1,reason="capture failed")])
        self.assertNotIn(b"never archive",(self.runroot/"01.failure.json").read_bytes())
        (self.runroot/"01.failure.json").unlink()
        with self.assertRaises(ValueError):
            self.drive(1)
        r=self.study.seal(self.runroot,self.pin,self.out)
        self.assertEqual(r["failures"],[dict(index=1,reason="interrupted")])
        view=runpy.run_path(str(HERE.parent/"ProjectOutcomes/report.py"))
        self.assertIn("Hold at process 2",view["transfer_check"]("synthetic",r))
        self.assertEqual(r,m["replay"](self.out,self.pin,r["stamp"],TOKENIZER))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--tokenizer",type=Path,required=True)
    args,rest=cli.parse_known_args()
    TOKENIZER=args.tokenizer
    unittest.main(argv=["test_study.py",*rest])
