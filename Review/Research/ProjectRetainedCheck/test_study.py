"""Synthetic negative tests for all four retained-chat modes. No model or child."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE=Path(__file__).resolve().parent
R=runpy.run_path(str(HERE/"study.py"))
K,B=R["K"],R["B"]
E,D=K["encode"],K["digest"]
MOCK=runpy.run_path(str(R["PROBE"]/"mock.py"))["mock"]
HOST=runpy.run_path(str(B["HERE"]/"test_study.py"))
ELAPSED=45_000_000_000
ACK=44_980_000_000
BINARY="c"*64


def create(d,p,e,meta):
    d.mkdir()
    raw=E(p)
    (d/"plan.json").write_bytes(raw)
    (d/"started").write_text(D(raw)+"\n",encoding="ascii")
    (d/"events.jsonl").write_bytes(E(e))
    (d/"trace.json").write_bytes(E(meta))
    return D(raw)


def counters(pin,cmd):
    v=HOST["host"](pin)
    v.update(ack_ns=ACK,elapsed_ns=ELAPSED,ended_ns=ELAPSED+v["started_ns"])
    h=v["trace"]
    h.update(binary_sha256=BINARY,command=cmd,attempted=56,elapsed_s=45.,wall_s=45.)
    h["samples"]=[dict(seconds=i*.8,rows=deepcopy(h["samples"][0]["rows"])) for i in range(1,57)]
    return v


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx=R["S"]["context"](R["ROOT"],TOKENIZER)
        cls.controls=K["controls"](cls.ctx)
        cls.old_plan=B["plan"](cls.ctx,HOST["BINARY"])
        cls.old_pin=D(E(cls.old_plan))

    def setUp(self):
        sandbox=TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.root=Path(sandbox.name)
        self.base=self.root/"control"
        self.meta=HOST["host"](self.old_pin)
        self.old_event=HOST["mock"]()
        create(self.base,self.old_plan,self.old_event,self.meta)
        self.old_stamp=D(E(B["review"](self.ctx,self.base,self.old_pin)))
        self.source=R["parent"](self.ctx,self.base,self.old_pin,self.old_stamp)

    def result(self,mode,e):
        return K["service"](self.ctx,dict(profile=mode,original=self.controls),[e],ACK)

    def reject(self,mode,*assignments):
        for path in assignments:
            with self.subTest(mode=mode,path=path):
                e=MOCK(mode)
                target=e
                for k in path[:-2]:
                    target=target[k]
                target[path[-2]]=path[-1]
                with self.assertRaises(ValueError):
                    self.result(mode,e)

    def test_four_receipts(self):
        counts=dict(layer=183,decode=183)
        counts.update({"cancel-chat":180,"cancel-agent":135})
        for mode in K["MODES"]:
            p=R["plan"](self.ctx,BINARY,mode,self.source)
            d=self.root/mode
            meta=counters(D(E(p)),p["command"])
            pin=create(d,p,MOCK(mode),meta)
            r=R["review"](self.ctx,d,pin,self.source)
            self.assertEqual((r["matched_ids"],r["slot_checks"]),(counts[mode],15))
            self.assertEqual((r["cancelled"],r["commits"]),(int(mode.startswith("cancel")),6 if mode in
                             ("layer","decode") else 4 if mode=="cancel-agent" else 5))
            self.assertEqual(r["held"]["retained"],23592960)
            self.assertEqual(r["held"]["final"],23592960 if mode=="cancel-agent" else 542638080)
            self.assertEqual((r["child_peak_bytes"],r["paused_bytes"]),(448266240,401080320))
            self.assertEqual(r["reused_tokens"],6144 if mode=="cancel-agent" else 12288)
            self.assertEqual(r["child_commit"],mode!="cancel-chat")
            self.assertEqual(r["parent_commit"],mode!="cancel-agent")
            self.assertTrue(r["contract_verified"])
            self.assertFalse(r["release_qualified"] or r["timing_eligible"])

    def test_only_measured_parent_can_be_linked(self):
        with self.assertRaises(ValueError):
            R["parent"](self.ctx,self.base,self.old_pin,"0"*64)
        self.meta["trace"]["samples"].pop(4)
        self.meta["trace"]["attempted"]-=1
        (self.base/"trace.json").write_bytes(E(self.meta))
        s=D(E(B["review"](self.ctx,self.base,self.old_pin)))
        with self.assertRaisesRegex(ValueError,"failed release control"):
            R["parent"](self.ctx,self.base,self.old_pin,s)

    def test_cannot_rebind_parent_or_mode(self):
        profile="layer"
        p=R["plan"](self.ctx,BINARY,profile,self.source)
        d=self.root/profile
        pin=create(d,p,MOCK(profile),counters(D(E(p)),["retained-chat","decode"]))
        with self.assertRaises(ValueError):
            R["read_plan"](self.ctx,d,pin,dict(self.source,stamp="d"*64))
        with self.assertRaises(ValueError):
            R["review"](self.ctx,d,pin,self.source)
        with self.assertRaises(ValueError):
            self.result("layer",MOCK("decode"))

    def test_admission_includes_old_chat_and_whole_paused_branch(self):
        for mode in K["MODES"]:
            self.reject(mode,("turns",3,"admission","held",0),("turns",4,"admission","paused",0),
                        ("turns",4,"admission","held",401080320),("turns",4,"admission","required",424673280),
                        ("interrupt","paused_bytes",0),("held","retained",0),
                        ("turns",2,"forced",1),("turns",0,"ids",0,1_000_000))

    def test_active_bytes_not_a_rounded_reservation(self):
        for mode in ("layer","decode"):
            self.reject(mode,("turns",3,"private_bytes",424673280),("turns",4,"shared_tokens",6144),
                        ("turns",4,"allocated_bytes",424673280),("turns",5,"reused",0),
                        ("turns",3,"cache_sha256","a"*64),("turns",3,"processed",2048))

    def test_all_history_transitions(self):
        for mode in K["MODES"]:
            event=MOCK(mode)
            for name,slots in event["audits"].items():
                for slot in ("0","1","2"):
                    changed=dict(slots[slot],cache_sha256="b"*64) if slot in slots else event["audits"]["before"][slot]
                    self.reject(mode,("audits",name,slot,changed))

    def test_child_and_parent_cancellation_are_distinct(self):
        good=MOCK("decode")
        self.reject("cancel-agent",("turns",3,"reused",0),("turns",3,"status","committed"),
                    ("turns",3,"ids",good["turns"][3]["ids"][:9]),("turns",good["turns"]),
                    ("audits","final","2",good["audits"]["before"]["2"]),("held","final",542638080),
                    ("interrupt","resume_ns",good["interrupt"]["resume_ns"]))
        self.reject("cancel-chat",("turns",4,"cache_sha256","b"*64),("turns",4,"active_tokens",131),
                    ("turns",4,"ids",good["turns"][4]["ids"][:5]),("turns",4,"ids",3,151645),
                    ("audits","final","2",good["audits"]["final"]["2"]),("interrupt","resume_ns",None))

    def test_no_parent_work_while_a_ticket_is_in_flight(self):
        for mode in ("layer","decode","cancel-chat"):
            e=MOCK(mode)
            a,t=e["turns"][3:5]
            i=e["interrupt"]["ordinal"]
            self.reject(mode,("interrupt","resume_ns",a["token_times_ns"][i]),
                        ("interrupt","resume_ns",t["end_ns"]-1),("turns",5,"start_ns",a["end_ns"]-1),
                        ("interrupt","offer_ns",a["start_ns"]),("turns",4,"start_ns",t["start_ns"]+1),
                        ("turns",3,"token_times_ns",1,a["first_ns"]),("audited_ns",e["end_ns"]))
        self.reject("decode",("turns",3,"token_times_ns",7,MOCK("decode")["interrupt"]["offer_ns"]+1))

    def test_denials_must_do_no_work(self):
        self.reject("decode",("checks","denial_callbacks",1),("checks","completions",2),
                    ("checks","offers",0),("checks","owner_refused",1),("checks","replay_denied",False),
                    ("checks","foreign_denied",False),("checks","stale_denied",False),
                    ("checks","approvals",2),("owner_denied",False),("interrupt","extra",0),
                    ("interrupt","ordinal",True),("turns",4,"unexpected",1),("unexpected",1))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--tokenizer",required=True,type=Path)
    args,rest=p.parse_known_args()
    TOKENIZER=args.tokenizer
    unittest.main(argv=["test_study.py",*rest])
