"""In-memory synthetic transitions and pinned public reference checks only."""
from dataclasses import replace
from pathlib import Path
import runpy
import sys
import unittest

A = runpy.run_path(str(Path(__file__).resolve().with_name("audit.py")))
frame,chat,issue,Other,Window,B = (A[k] for k in ("frame","chat","issue","Other","Window","B"))
M=A["M"]
BASE=A["ILLUSTRATIVE"]
MIB,LIMIT,LANE,PROCESS = (M[k] for k in ("MIB","LIMIT","LANE","PROCESS"))
ROOT=None
if "--root" in sys.argv:
    n=sys.argv.index("--root")
    ROOT=Path(sys.argv[n+1]).resolve(strict=True)
    del sys.argv[n:n+2]


def actor(**kw):
    return Window(frame(**kw),BASE)


def encode(w):
    return w.encode(w.plan(w.f),w.f)


def retain(w,p,**overrides):
    flags=dict(aliases=0,exclusive=True,live=True)
    w.handoff(p,p.lane,w.f,**(flags|overrides))


class Budget(unittest.TestCase):
    def test_source_and_observations(self):
        if ROOT:
            actual=A["source"](ROOT)
            self.assertEqual((actual["pair_rounded"],actual["controls_included"]),(23101440,98304))
        d=A["report"]()
        refs=d["measured"]["reference"]
        self.assertEqual(refs["32k-g64"]["agents"][0],dict(slot=0,stop_at=21))
        self.assertEqual(refs["32k-g64"]["difference_to_process_cap"],5944848)
        rows=[v for shape in refs.values() for v in shape["agents"] if "sample_marks" in v]
        self.assertEqual(len(rows),7)
        self.assertTrue(all(v["sample_marks"]==0 and v["bracket_ns"]>790_000_000 for v in rows))
        self.assertTrue(all(v["growth_bound"] is None for v in refs.values()))
        self.assertEqual(d["measured"]["serial"]["independent_k32_denied"],3182.5*MIB)
        self.assertEqual(d["measured"]["serial"]["independent_k32_later_nominal"],1662.5*MIB)
        self.assertEqual(d["edited"]["32k-g64"]["one_more_preparation"],3172.5*MIB)
        self.assertFalse(d["edited"]["32k-k32"]["fits"])
        self.assertGreater(d["edited"]["tight_chat_k32_single"],LIMIT)
        self.assertFalse(d["dispatch_allowed"])

    def test_copy_ledger(self):
        for p,raw,slack in (("8k-g64",1057.5,1076.25),("32k-k32",2256.25,2275)):
            w=actor(profile=p,chat=False)
            d=w.plan(w.f)
            self.assertEqual((d.action,d.bill.nominal,d.bill.kv),("pair",raw*MIB,slack*MIB))
            self.assertEqual(d.bill.scratch,2*LANE)
            self.assertEqual(d.bill.host_payload,2*(w.n*4+4))
            self.assertFalse(d.bill.dispatch)
            self.assertEqual(d.bill.process,BASE.nonkv+BASE.gap+d.bill.kv+2*LANE+d.bill.host_payload)
        for p,status in (("8k-k32","no_profile"),("32k-g64","early_stop_hold")):
            w=actor(profile=p)
            self.assertEqual(w.plan(w.f).action,status)

    def test_byte_precise_capacity_and_retiring_debt(self):
        f=frame(profile="32k-k32")
        w=Window(f,BASE)
        pair=w.bill(2,2).kv
        single=w.bill(1,1).kv
        for threshold,expected in [(pair,"pair"),(pair-1,"single"),(single,"single"),(single-1,"defer")]:
            for spec in (replace(f,ceiling=threshold),replace(f,retired=((4001,LIMIT-threshold),))):
                w=Window(spec,BASE)
                self.assertEqual(w.plan(w.f).action,expected)

    def test_unsampled_growth_and_overflow(self):
        w=actor()
        self.assertEqual(w.bill(2,2).scratch,23101440)
        pair=w.bill(2,2).process-BASE.gap
        single=w.bill(1,1).process-BASE.gap
        for cost,expected in ((pair+1,"pair"),(pair,"single"),(single+1,"single"),(single,"defer")):
            t=Window(w.f,Other(BASE.nonkv,PROCESS-cost))
            self.assertEqual(t.plan(t.f).action,expected)
        t=Window(w.f)
        d=t.plan(t.f)
        self.assertEqual((d.action,d.bill.process,d.bill.reason),("defer",None,"unknown"))
        for m in (Other(0,1),Other(True,2),Other(1,0),Other(1,1,PROCESS+1),Other(1<<64,1)):
            with self.assertRaises(ValueError):
                Window(w.f,m)
        with self.assertRaises(ValueError):
            actor(retiring=(1<<64)-1)

    def test_second_step_k32_cliff(self):
        q=A["scenario"]("32k-k32",())
        self.assertEqual(q["second_pair"]["nominal"],2541.25*MIB)
        self.assertEqual(q["second_pair"]["kv"],2567.5*MIB)
        self.assertEqual(q["route"],"single")
        self.assertEqual(q["charged"]["kv"],2448.75*MIB)
        self.assertEqual((q["next"],q["progress"]["cursors"]),("defer",[24,23]))
        for slots,expected in [((0,),2448.75),((1,),2448.75),((0,1),2330)]:
            q=A["scenario"]("32k-k32",slots)
            self.assertEqual((q["route"],q["next"]),("pair","complete"))
            self.assertEqual(q["charged"]["kv"],expected*MIB)
            self.assertEqual(q["charged"]["scratch"],4*LANE)
            self.assertEqual(q["progress"]["credited_bytes"],0)
        q=A["scenario"]("8k-g64",())
        self.assertEqual((q["next"],q["charged"]["kv"]),("complete",1353.75*MIB))

    def test_last_reserve_spend_blocks_new_work(self):
        w=actor()
        w=actor(ceiling=w.bill(2,2).kv)
        a,b=issue(w)
        t=chat(w.f)
        self.assertEqual(w.offer(t),"queued")
        self.assertEqual(w.foreground(t,w.f,"cancelled").reason,"kv")
        for r in a,b:
            w.accept(r,w.f)
        self.assertEqual(w.plan(w.f).action,"defer")


class Transition(unittest.TestCase):
    def test_delayed_receiver(self):
        for first in (0,1):
            w=actor()
            receipts=issue(w)
            a,b=receipts[first],receipts[1-first]
            w.accept(a,w.f)
            self.assertEqual(w.plan(w.f).slots,(first,))
            extra,=issue(w)
            w.accept(extra,w.f)
            self.assertEqual(w.plan(w.f).action,"wait_receiver")
            self.assertIs(w.pending[b.slot],b)
            w.accept(b,w.f)
            self.assertEqual(w.plan(w.f).slots,(1-first,))
            peer,=issue(w)
            w.accept(peer,w.f)
            self.assertEqual(w.at,[24,24])
            self.assertEqual(w.plan(w.f).action,"complete")
            self.assertEqual(len(set(w.received)),4)
            self.assertFalse(w.status()["published"])

    def test_distinct_mutable_bindings(self):
        w=actor()
        cmd=encode(w)
        a,b=cmd.jobs
        self.assertIsNot(a.pending_owner,b.pending_owner)
        self.assertEqual((a.absolute_append,a.private_append),(8213,2069))
        self.assertIs(cmd.held,w.f.held)
        self.assertEqual(len(set(a.planes+b.planes)),480)
        self.assertFalse(set(w.ids).intersection(a.planes+b.planes))
        self.assertEqual(w.submit(cmd,w.f),"drain_required")
        for r in w.drain(cmd,completed=True,returned=720):
            w.accept(r,w.f)
        retain(w,a)
        next_cmd=encode(w)
        self.assertEqual((next_cmd.jobs[0].absolute_append,next_cmd.jobs[0].private_append),(8214,2070))
        self.assertIsNot(next_cmd.jobs[0].pending_owner,a.pending_owner)
        self.assertIs(next_cmd.jobs[0].planes,a.planes)
        self.assertFalse(set(next_cmd.jobs[1].planes).intersection(b.planes))
        self.assertEqual(w.bill().kv, (877.5+3*112.5)*MIB)
        self.assertEqual(w.bill().scratch,4*LANE)

    def test_physical_and_authorized_length_differ(self):
        w=actor(profile="32k-k32")
        self.assertEqual((w.f.width,w.f.mapped),(2044,30720))
        for r in issue(w):
            self.assertEqual((r.lane.matched,r.absolute_append,r.private_append),(30660,32725,2065))

    def test_reject_mixed_grants_aliases_and_stale_generation(self):
        f=frame()
        a,b=f.lanes
        for invalid in (replace(b,scope=replace(b.scope,epoch=8)),replace(b,planes=f.held[0].planes),
                        replace(b,rings=a.rings),replace(b,grant=a.grant),replace(b,active_private=2068),
                        replace(b,emitted=True),replace(b,prefix=b.prefix+1)):
            with self.assertRaises(ValueError):
                Window(replace(f,lanes=(a,invalid)),BASE)
        w=Window(f,BASE)
        cmd=encode(w)
        w.submit(cmd,f)
        with self.assertRaises(ValueError):
            w.plan(replace(f,ledger=f.ledger+1))
        self.assertTrue(w.status()["drain_owed"])
        self.assertEqual(w.drain(cmd,completed=True,returned=720),())
        self.assertTrue(w.status()["quarantined"])

    def test_transfer_refusals(self):
        for changes in (dict(aliases=1),dict(aliases=False),dict(exclusive=False),dict(live=False)):
            w=actor()
            a,_=issue(w)
            w.accept(a,w.f)
            with self.assertRaises(ValueError):
                retain(w,a,**changes)
            self.assertTrue(w.quarantined)
        for kind in ("pending","synthetic","other_grant","duplicate","cancelled"):
            w=actor()
            a,b=issue(w)
            if kind!="pending": w.accept(a,w.f)
            if kind=="duplicate": retain(w,a)
            if kind=="cancelled": w.cancel(a.lane)
            token=replace(a) if kind=="synthetic" else a
            with self.assertRaises(ValueError):
                w.handoff(token,b.lane if kind=="other_grant" else a.lane,w.f,
                          aliases=0,exclusive=True,live=True)

    def test_consumed_handoff_survives_discard(self):
        w=actor()
        a,b=issue(w)
        for r in (a,b): w.accept(r,w.f)
        retain(w,a)
        c=encode(w)
        self.assertTrue(w.cancel(b.lane))
        self.assertEqual(w.submit(c,w.f),"discard_required")
        w.discard(c,True)
        self.assertEqual(w.plan(w.f).moved,())
        with self.assertRaises(ValueError):
            retain(w,a)

    def test_chat_before_and_after_submit(self):
        for after in (False,True):
            w=actor()
            c=encode(w)
            if after: w.submit(c,w.f)
            t=chat(w.f)
            for wrong in (replace(t,scope=replace(t.scope,owner=99)),
                          replace(t,planes=w.f.held[0].planes),replace(t,grant=w.f.lanes[0].grant)):
                self.assertEqual(w.offer(wrong),"denied")
            self.assertEqual(w.offer(t),"queued")
            self.assertEqual(w.offer(t),"deferred")
            if after:
                self.assertEqual(w.plan(w.f).action,"drain")
                w.drain(c,completed=True,returned=720)
            else:
                self.assertEqual(w.submit(c,w.f),"discard_required")
                w.discard(c,True)
            self.assertEqual(w.plan(w.f).action,"foreground")
            prior=w.bill()
            w.foreground(t,w.f,"served")
            self.assertEqual(w.bill().kv-prior.kv,26.25*MIB)
            self.assertEqual(w.bill().scratch,2*LANE)
            self.assertEqual(w.plan(w.f).action,"wait_receiver" if after else "pair")

    def test_cancel_boundary_and_no_unsafe_reissue(self):
        for stage in ("before","encoded","committed","pending","between","declined"):
            w=actor()
            a,b=w.f.lanes
            self.assertFalse(w.cancel(replace(b)))
            if stage=="before":
                w.cancel(b)
            else:
                c=encode(w)
                if stage=="encoded":
                    w.cancel(b)
                    self.assertEqual(w.submit(c,w.f),"discard_required")
                    w.discard(c,True)
                else:
                    w.submit(c,w.f)
                    if stage=="committed": w.cancel(b)
                    results=w.drain(c,completed=True,returned=720)
                    if stage=="pending": w.cancel(b)
                    w.accept(results[0],w.f)
                    if stage=="between": w.cancel(b)
                    if stage=="declined": w.accept(results[1],w.f,outcome="refused")
            while w.plan(w.f).action=="single":
                r,=issue(w)
                self.assertEqual(r.slot,0)
                w.accept(r,w.f)
            self.assertEqual(w.at,[24,22])
            self.assertEqual(w.plan(w.f).action,"cancelled")
            self.assertFalse(w.cancel(b))
            self.assertEqual(len(w.received),2)
            self.assertEqual(w.bill().scratch,w.widths*LANE)

    def test_invalidation_and_ambiguous_drain(self):
        for action in ("ambiguous","partial","pressure","duplicate"):
            w=actor()
            c=encode(w)
            w.submit(c,w.f)
            prior=w.bill()
            if action=="pressure":
                w.invalidate()
                self.assertEqual(w.drain(c,completed=True,returned=720),())
            elif action=="duplicate":
                r,_=w.drain(c,completed=True,returned=720)
                w.accept(r,w.f)
                with self.assertRaises(ValueError): w.accept(r,w.f)
            else:
                with self.assertRaises(ValueError):
                    w.drain(c,completed=action!="ambiguous",returned=719 if action=="partial" else 720)
                self.assertTrue(w.sent)
            self.assertTrue(w.quarantined)
            self.assertEqual(w.bill(),prior)
            with self.assertRaises(ValueError): w.plan(w.f)

    def test_one_stops_peer_remains_eligible(self):
        w=actor()
        a,b=issue(w)
        w.accept(a,w.f,outcome="stop")
        w.accept(b,w.f)
        r,=issue(w)
        w.accept(r,w.f)
        self.assertEqual((w.at,w.plan(w.f).action),([23,24],"stopped"))


if __name__=="__main__":
    unittest.main()
