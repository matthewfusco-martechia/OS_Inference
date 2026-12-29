"""Tiny synthetic handles and cursor counts only. No model, native compilation or IPC."""
from dataclasses import replace
from pathlib import Path
import runpy
import sys
import unittest

M=runpy.run_path(str(Path(__file__).resolve().with_name("audit.py")))
S=M["S"]
Scope,Lane,Prior,Pair,Ticket,Step,charge=(S[x] for x in ("Scope","Lane","Prior","Pair","Ticket","Step","charge"))
ROOT=None
if "--root" in sys.argv:
    i=sys.argv.index("--root")
    ROOT=Path(sys.argv[i+1]).resolve()
    del sys.argv[i:i+2]


def frame(profile="8k-g64",ordinal=8):
    n,width,match,mapped,_=S["PROFILES"][profile]
    k=Scope(1,2,3,4,5,6,profile)
    def bank(i): return tuple(range(i,i+240))
    held=tuple(Prior(k,s,40+s,10+s,2560,bank(100+s*300)) for s in (0,1))
    lanes=tuple(Lane(k,s,30+s,20+s,99,match,2560,ordinal,n-match+ordinal-1,
                     bank(1000+s*300),(2000+s*3,2001+s*3,2002+s*3)) for s in (0,1))
    return Pair(k,11,12,99,width,mapped,lanes,held)


def offer(f):
    return Ticket(f.scope,2,32,22,tuple(range(3000,3240)))


def event(step,**override):
    point=step.next
    args=dict(drain=dict(status="complete",fence=step.fence),discard=dict(status="never_enqueued"),
              chat=dict(status="served",ticket=step.ticket)).get(point,{})
    if point.startswith("deliver"):
        args["status"]="suppress" if int(point.endswith("b")) in step.aborted else "accepted"
    step.visit(point,step.frame,**(args|override))


def until(step,point):
    for _ in range(12):
        if step.next==point: return
        event(step)
    raise AssertionError("progress")


class Ledger(unittest.TestCase):
    def test_published(self):
        self.assertEqual(M["controls"]()["warm_32k_loaded_correct_of_300"],200)
        if ROOT: self.assertIn("slot-1",M["native"](ROOT))

    def test_bills(self):
        for profile,held,peak,nominal,status in (
            ("8k-g64",495,832.5,112.5,"encode"),("32k-g64",1575,1912.5,112.5,"quality_hold"),
            ("8k-k32",522.5,878.75,118.75,"unsupported"),("32k-k32",1662.5,2018.75,118.75,"encode")):
            s=Step(frame(profile))
            self.assertEqual(s.next,status)
            b=s.bill
            self.assertEqual((b["committed"],b["kv_peak"],b["protected_chat"]),
                tuple(x*2**20 for x in (held,peak,nominal)))
            self.assertEqual(b["slack_case"],(peak+18.75)*2**20)
            self.assertEqual((b["pending_payload"],b["control_storage"]),(8,98304))
            self.assertIsNone(b["process_bound"])
            self.assertFalse(b["dispatch_allowed"])
            self.assertLess(b["short_chat_kv"],b["kv_peak"])
            self.assertEqual(charge(profile,old=0,shared=False)["kv_only_fits"],profile.startswith("8k"))

    def test_no_retirement_credit_or_undercharge(self):
        f=frame("32k-k32")
        q=Step(f).bill
        extra=S["LIMIT"]-q["slack_case"]
        self.assertEqual(Step(replace(f,retired=((7000,extra),))).next,"encode")
        self.assertEqual(Step(replace(f,retired=((7000,extra+1),))).next,"defer")
        for v in ((7000,-1),(True,1),(7000,2**64),(1000,100)):
            self.assertRaises(ValueError,Step,replace(f,retired=(v,)))
        t=offer(f)
        held=Prior(f.scope,2,42,9,512,t.planes)
        s=Step(replace(f,held=f.held+(held,)))
        self.assertEqual(s.bill["kv_peak"]-q["kv_peak"],512*48640)
        self.assertEqual(s.offer(t),"denied")
        self.assertEqual(s.offer(replace(t,grant=held.grant,planes=tuple(range(5000,5240)))),"denied")

    def test_alias_and_identity(self):
        f=frame()
        a,b=f.lanes
        for kwargs in [dict(ledger=True),dict(sealed=1),dict(mapped=f.mapped+1),dict(width=2044),
                       dict(depth=2),dict(held=(f.held[0],)*2),dict(ceiling=S["LIMIT"]+1)]:
            self.assertRaises(ValueError,Step,replace(f,**kwargs))
        for kw in (dict(prefix=98),dict(matched=6143),dict(stopped=True),dict(emitted=64),
                   dict(exclusive=False),dict(slot=True),dict(scope=replace(b.scope,epoch=7)),
                   dict(active_private=b.active_private+1),dict(pitch=2304),dict(grant=a.grant),
                   dict(emitted=9,active_private=b.active_private+1),dict(planes=b.planes[:-1]),
                   dict(planes=(a.planes[-1],)+b.planes[1:]),dict(rings=(b.rings[0],a.rings[0],b.rings[2])),
                   dict(rings=b.rings[:-1]+(f.held[1].planes[0],))):
            self.assertRaises(ValueError,Step,replace(f,lanes=(a,replace(b,**kw))))


class Transaction(unittest.TestCase):
    def test_cancel_either_at_every_checkpoint(self):
        for target in ("encode","submit","drain","deliver_a","deliver_b","close"):
            for slot in (0,1):
                with self.subTest(target=target,slot=slot):
                    f=frame("32k-k32")
                    s=Step(f)
                    until(s,target)
                    receipt=f.lanes[slot]
                    self.assertFalse(s.cancel(slot,replace(receipt)))
                    self.assertTrue(s.cancel(slot,receipt))
                    self.assertFalse(s.cancel(slot,receipt))
                    late=target not in ("encode","submit")
                    if target=="drain": self.assertTrue(s.result()["drain_owed"])
                    until(s,"done" if late else "serial")
                    r=s.result()
                    self.assertEqual((r["submitted"],r["drained"]),(late,late))
                    self.assertEqual(r["unqueued_discarded"],target=="submit")
                    self.assertEqual(r["disposition"][slot],"discard_private")
                    self.assertEqual(r["delivered"][1-slot],int(late))
                    self.assertEqual(r["delivered"][slot],
                                     int(target=="close" or (slot==0 and target=="deliver_b")))
                    self.assertEqual((r["published_histories"],r["released_bytes"]),(0,0))
                    self.assertRaises(ValueError,s.visit,"submit",f)
                    self.assertEqual(r,s.result())

    def test_chat_at_every_checkpoint(self):
        for target in ("encode","submit","drain","deliver_a","deliver_b","close"):
            for terminal in ("served","denied","cancelled"):
                s=Step(frame())
                until(s,target)
                t=offer(s.frame)
                self.assertEqual(s.offer(replace(t,scope=replace(t.scope,owner=33))),"denied")
                self.assertEqual(s.offer(t),"queued")
                self.assertEqual(s.offer(t),"deferred")
                if target=="drain":
                    self.assertEqual(s.next,"drain")
                    event(s)
                if target=="submit":
                    self.assertEqual(s.next,"discard")
                    event(s)
                self.assertEqual(s.next,"chat")
                event(s,status=terminal)
                before=target in ("encode","submit")
                until(s,"serial" if before else "done")
                self.assertEqual(s.result()["delivered"],(0,0) if before else (1,1))
                self.assertEqual(s.ticket_status,terminal)
                self.assertEqual(s.trace.count("chat"),1)

    def test_drain_and_receiver_failure(self):
        for failure in ("missing","stale","device","changed","ticket","order"):
            s=Step(frame())
            until(s,"drain")
            self.assertEqual(s.offer(offer(s.frame)),"queued")
            with self.assertRaises(ValueError):
                if failure=="missing": event(s,fence=None)
                if failure=="device": event(s,status="failed")
                if failure=="changed": s.visit("drain",replace(s.frame,ledger=10),fence=s.fence,status="complete")
                if failure=="ticket":
                    event(s)
                    event(s,ticket=replace(s.ticket))
                if failure=="order": s.visit("deliver_a",s.frame,status="accepted")
                if failure=="stale":
                    later=Step(s.frame)
                    until(later,"drain")
                    event(s,fence=later.fence)
            self.assertEqual(s.next,"quarantine")
            self.assertEqual(s.result()["delivered"],(0,0))
            self.assertEqual(s.result()["released_bytes"],0)
        s=Step(frame())
        until(s,"deliver_a")
        event(s,status="refused")
        until(s,"done")
        self.assertEqual(s.result()["disposition"],("discard_private","revalidate_next"))
        self.assertEqual(s.result()["written_private"],(2056,2056))
        self.assertEqual(s.result()["delivered_cursor"],(2055,2056))

    def test_rearm_keeps_the_cancelled_chat_debit(self):
        old=frame()
        exact=Step(old).bill["slack_case"]
        for outcome in ("served","cancelled"):
            s=Step(replace(old,ceiling=exact))
            until(s,"drain")
            self.assertEqual(s.offer(offer(old)),"queued")
            event(s)
            event(s,status=outcome)
            until(s,"done")
            self.assertEqual(s.result()["delivered"],(1,1))
            self.assertEqual(s.result()["disposition"],("defer_next","defer_next"))
            self.assertEqual(s.result()["released_bytes"],0)

    def test_veto_and_late_revocation_do_not_retry(self):
        s=Step(frame())
        until(s,"submit")
        s.offer(offer(s.frame))
        self.assertTrue(s.cancel(1,s.frame.lanes[1]))
        with self.assertRaises(ValueError):
            event(s,status="missing")
        self.assertEqual(s.next,"quarantine")
        self.assertFalse(s.result()["unqueued_discarded"])
        self.assertFalse(s.result()["released_bytes"])
        for p in ("encode","submit","drain","deliver_a","deliver_b","close"):
            s=Step(frame())
            until(s,p)
            watermark=s.result()["delivered"]
            self.assertRaises(ValueError,s.visit,p,replace(s.frame,ledger=12345))
            self.assertEqual(s.next,"quarantine")
            self.assertEqual(s.result()["delivered"],watermark)
            self.assertEqual(s.result()["published_histories"],0)

    def test_limits_and_cancel_while_servicing(self):
        s=Step(frame(ordinal=63))
        until(s,"done")
        self.assertEqual(s.result()["disposition"],("audit_final","audit_final"))
        self.assertEqual(s.result()["emitted"],(64,64))
        t=Step(frame())
        until(t,"deliver_a")
        event(t,status="stop")
        self.assertEqual(t.offer(offer(t.frame)),"queued")
        self.assertTrue(t.cancel(1,t.frame.lanes[1]))
        event(t,status="cancelled")
        until(t,"done")
        self.assertEqual(t.result()["disposition"],("audit_final","discard_private"))
        self.assertEqual(t.result()["emitted"],(9,8))


if __name__=="__main__":
    unittest.main()
