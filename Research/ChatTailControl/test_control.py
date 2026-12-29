"""Portable, model-free checks. Only public evidence and in-memory synthetic receipts."""
from copy import deepcopy
from pathlib import Path
import random
import runpy
import unittest

HERE=Path(__file__).resolve().parent
P=runpy.run_path(str(HERE/"policy.py"))
S,T=P["S"],P["Tail"]
A=runpy.run_path(str(HERE/"audit.py"))
offer=P["windows"]


def simulate(k,phase,lag,limit=21):
    """Virtual inbox with deterministic pickup, before/inside/after timeout or after budget.

    44ms represents one synthetic prediction. No estimates of chat latency.
    """
    receipt=44_000_000*k+phase
    left=P["LIMIT"]
    log=[]
    hit=None
    for n in range(1,limit):
        begin=44_000_000*n+1_000
        if left==0:
            if receipt<=begin:
                hit=n
                break
            continue
        ask=min(left,P["QUANTUM"])
        queued=receipt<=begin
        deadline=begin+ask
        wake=None
        notified=False
        if queued:
            end=begin
            ask=0
        else:
            end=deadline+lag
            if receipt+100<=end:
                wake=receipt+100
                notified=wake<=deadline
                if notified:
                    end=wake+lag
                queued=True
            elif receipt<end:
                # Consumer takes the lock after the producer finishes registration.
                end=wake=receipt+100
                queued=True
        log.append(dict(ordinal=n,start_ns=begin,end_ns=end,signal_ns=wake,allowance=ask,
                        notified=notified,queued=queued))
        left=max(0,left-max(ask,end-begin))
        if queued:
            hit=n
            break
    a=dict(ids=[1]*limit,requested_ordinal=hit,requested_ns=None if hit is None else
           max(44_000_000*hit+1_000,log[-1]["end_ns"])+100,
           callback_times_ns=[44_000_000*(i+1) for i in range(limit)],
           token_times_ns=[44_000_000*(i+1)-100 for i in range(limit)])
    return dict(agent_a=a,received_ns=receipt,reply_ns=receipt+200,mode="decode",value=k,
                signal_ns=44_000_000*k+100,
                route="agent_a" if hit else "after_b"),[log,[]]


def mock_screen():
    rows=[]
    jobs,arms=T.schedule(32704,"screen")
    for cmd,arm in zip(jobs,arms):
        alone=cmd[2]=="alone"
        v=int(cmd[3])
        on=arm=="notify" and not alone
        wait=235_000_000 if alone else (242_000_000 if on else 287_000_000)
        row=dict(command=cmd,mode=cmd[2],value=v,arm=arm,
                 detected=v if on else v+1 if not alone else None,notified_at_target=on,
                 opportunities=v if on else 0,requested_wait_ns=v*50_000 if on else 0,
                 window_ns=v*60_000 if on else 0,submit_ns=wait,intended_ns=wait+10_000*int(not alone),
                 queue_ns=wait-234_000_000,finish_ns=wait+250_000_000 if alone else 59_000_000_000,
                 agent_a_ns=None if alone else 53_000_000_000,
                 agent_b_ns=None if alone else 7_000_000_000,
                 background_ns=None if alone else 60_000_000_000,service_ns=500_000_000 if alone else 60_000_000_000,
                 on_time_service=not alone,native_resumed=not alone,tokens=7 if alone else 56,
                 jobs=1 if alone else 3,exact=1 if alone else 2,all_visible=True,ticket_correct=True,
                 sampled_below_12_gib=True,missed_polls=0,swapouts=0,overshoot_ns=10_000,
                 **{key:11<<30 for key in P["PEAKS"]})
        rows.append(row)
    return rows


class Scheduler(unittest.TestCase):
    def test_source_contract(self):
        f=S["read"](S["ROOT"])
        t=S["render"]()
        self.assertEqual(set(t),set(f))
        self.assertEqual({n for n in t if t[n]!=f[n]},
                         {S["HOST"]+n for n in ("InteractiveContract.swift","Probe.swift",
                             "LiveInbox.swift","WarmControl.swift")}|
                         {S["KIT"]+"ProjectReader.swift",S["BUILD"]})
        for key in ("DynamicDecode.hpp","Metal/MetalBackend.mm"):
            self.assertEqual(f["Sources/OscillaEngine/"+key],t["Sources/OscillaEngine/"+key])
        self.assertEqual(f[S["HOST"]+"InteractiveProducer.swift"],t[S["HOST"]+"InteractiveProducer.swift"])
        gate=(HERE/"Offer.swift.in").read_text()
        self.assertIn("lock.unlock()\n        let result = gate.wait(",gate)
        self.assertIn("lock.lock()\n        let end",gate)
        self.assertIn("let allowance = min(sub.remaining, 50_000)",gate)
        self.assertIn("guard outer === job, active(job), job.subscription === sub",gate)
        self.assertIn("sender.inbox === self, sender.grant.slot == 2, valid(sender.grant)",gate)
        inbox=t[S["HOST"]+"LiveInbox.swift"].decode()
        self.assertIn("if outer === job {\n            job.subscription?.signal()",inbox)
        self.assertIn("if outer?.subscription?.grant === grant { outer?.subscription?.signal() }\n"
                      "            grants.removeValue",inbox)
        self.assertEqual(inbox.count("subscription?.signal()"),3)
        reader=t[S["KIT"]+"ProjectReader.swift"].decode()
        self.assertIn("try checkpoint()\n                        return hint && trace.request(ordinal)",reader)
        self.assertIn("if let stopped { throw stopped }\n                try checkpoint()",reader)
        for bad in ("job.prompt","ordinal == 8","ordinal == 16","window.value","sleep(",".distantFuture"):
            self.assertNotIn(bad,gate)
        f[S["BUILD"]]+=b"\n"
        with self.assertRaises(ValueError):
            S["transform"](f)

    def test_first_instant_timeout_and_expiry(self):
        for k in (8,16):
            for phase,lag,expected in ((300,0,"already_queued"),(10_000,5_000,"notified"),
                    (50_900,1,"notified"),(51_001,800,"late"),(52_000,0,"already_queued"),
                    (10_000,2_000_000,"ordinary")):
                e,t=simulate(k,phase,lag)
                r=offer(e,"notify",t)
                self.assertEqual(r["pickup"],expected)
                self.assertEqual(r["notified_at_target"],expected=="notified")
                if lag==2_000_000:
                    self.assertGreater(r["window_ns"],P["LIMIT"])
                    self.assertEqual(r["opportunities"],1)

    def test_bursty_and_off_phase(self):
        rng=random.Random(0x54A11)
        aligned=off=0
        for j in range(4096):
            k=rng.choice((8,16))
            phase=rng.randrange(6_000,23_000) if j%2 else rng.randrange(1_000,44_000_000)
            lag=rng.choice((0,1_000,7_000,28_000,100_000,2_100_000))
            e,t=simulate(k,phase,lag)
            r=offer(e,"notify",t)
            self.assertLessEqual(r["requested_wait_ns"],P["LIMIT"])
            self.assertLessEqual(r["opportunities"],40)
            if r["notified_at_target"]:
                self.assertLessEqual(phase+100,51_000)
                if j%2: aligned+=1
                else: off+=1
        self.assertGreater(aligned,1000)
        self.assertLess(off,10)
        # No sender in this entire stream, including the 256-output ceiling.
        e,t=simulate(256,20_000,0,limit=256)
        r=offer(e,"notify",t)
        self.assertEqual((r["opportunities"],r["requested_wait_ns"],r["pickup"]),(40,2_000_000,"ordinary"))

    def test_reject_bad_wake_clock_or_quota(self):
        for change in (lambda e,t:t[0].pop(3),lambda e,t:t[0][2].update(ordinal=2),
               lambda e,t:e.update(signal_ns=t[0][-1]["start_ns"]+1),
               lambda e,t:t[0][-1].update(signal_ns=e["received_ns"]-1),
               lambda e,t:t[0][0].update(allowance=50_001),
               lambda e,t:t[0][0].update(end_ns=t[0][0]["start_ns"]+1),
               lambda e,t:t[0][0].update(notified=True),
               lambda e,t:t[0][-1].update(queued=False),lambda e,t:t[1].extend(t[0]),
               lambda e,t:e["agent_a"].update(requested_ordinal=None),
               lambda e,t:t[0][-1].update(ordinal=True)):
            e,t=simulate(8,10_000,10)
            change(e,t)
            with self.assertRaises(ValueError):
                offer(e,"notify",t)
        with self.assertRaises(ValueError):
            offer(e,"control",t)

    def test_gate_and_incomplete(self):
        p=dict(n=32704,profile="screen")
        rows=mock_screen()
        r=T.outcome(rows,p)
        self.assertTrue(r["measured_screen_gate"])
        self.assertFalse(r["paired_p95_established"] or r["release_qualified"])
        self.assertIsNone(r["target_met"])
        self.assertFalse(T.outcome(rows[:-1],p)["measured_screen_gate"])
        with self.assertRaises(ValueError):
            T.outcome(rows[:-2]+rows[-1:],p)
        for field in P["PEAKS"]:
            for which in (1,3):
                trial=deepcopy(rows)
                trial[which][field]+=1
                self.assertFalse(T.outcome(trial,p)["measured_screen_gate"])
        for idx,k in ((3,"agent_a_ns"),(3,"agent_b_ns"),(3,"background_ns"),(3,"window_ns"),
                      (3,"service_ns"),(3,"queue_ns"),(3,"requested_wait_ns"),(1,"submit_ns")):
            trial=deepcopy(rows)
            trial[idx][k]*=10
            self.assertFalse(T.outcome(trial,p)["measured_screen_gate"])
        for key in ("swapouts","missed_polls","exact"):
            trial=deepcopy(rows)
            trial[3][key]+=1
            with self.assertRaises(ValueError):
                T.outcome(trial,p)
        for bad in ("control","notify"):
            trial=deepcopy(rows)
            next(r for r in trial if r["mode"]=="decode" and r["arm"]==bad)["on_time_service"]=False
            self.assertFalse(T.outcome(trial,p)["measured_screen_gate"])


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a=A["prior"]
        cls.panel,cls.plan,cls.report,cls.raw,_=a["replay"](a["SCREEN"],A["TAIL"])
        cls.ctx=(runpy.run_path(str(a["ROOT"]/"scripts/project/registration.py")),)

    def test_measured_history(self):
        result=A["measured"]()
        self.assertEqual(result["intervals"]["callback_to_reply"]["max_ns"],22_000)
        self.assertEqual(result["detection_one_ordinal_late"],100)
        self.assertEqual(result["clocks"]["intended"]["required_drop_ns"],28_529_792)
        self.assertEqual(result["clocks"]["submitted"]["required_drop_ns"],28_520_042)
        self.assertEqual(result["background"]["agent_a"]["exact"],0)
        self.assertEqual(result["first_digits"],400)
        self.assertFalse(result["target_met"] or result["candidate_measured"])

    def test_lossless_public_controls(self):
        # All 200 rows including late and slow observations. No clocks changed.
        for i,src in enumerate(self.raw):
            cmd=self.plan["commands"][i]
            marker=deepcopy(src["marker"])
            marker["variant"]="control"
            for d in marker["decoders"]:
                d["offers"]=[]
            v=T.verify(self.ctx,self.plan,src["events"][0],marker,cmd,"control",src["ack_ns"])
            for key in ("intended_ns","submit_ns","queue_ns","finish_ns","background_ns","exact"):
                self.assertEqual(v[key],self.report["runs"][i][key])

    def test_synthetic_notify_and_matching_resume(self):
        # In-memory schema test only. Shift one delivery into the resumed segment.
        # This constructs a deliberately slow synthetic wake, never a performance sample.
        for k in (8,16):
            src=deepcopy(next(s for s in self.raw if s["events"][0]["value"]==k))
            cmd=self.plan["commands"][src["index"]]
            marker,e=src["marker"],src["events"][0]
            a=e["agent_a"]
            a["requested_ordinal"]=a["drained_ordinal"]=k
            mid=(a["native_resume_ns"]+a["token_times_ns"][k+1])//2
            a["token_times_ns"][k]=mid
            a["callback_times_ns"][k]=mid+100
            marker["variant"]="notify"
            d,b=marker["decoders"]
            for field in ("submitted","waited"):
                d["initial"][field]-=1
                d["resumed"][field]+=1
            b["offers"]=[]
            d["offers"]=[]
            for i in range(1,k+1):
                hit=i==k
                start=(e["signal_ns"] if hit else a["callback_times_ns"][i-1])+1000
                d["offers"].append(dict(start_ns=start,end_ns=e["reply_ns"]+100 if hit else start+50_000,
                        allowance=50_000,queued=hit,notified=hit,ordinal=i,
                        signal_ns=e["received_ns"] if hit else None))
            def run():
                return T.verify(self.ctx,self.plan,e,marker,cmd,"notify",src["ack_ns"])
            r=run()
            self.assertTrue(r["notified_at_target"])
            self.assertGreater(r["queue_ns"],20_000_000)
            self.assertEqual(r["exact"],2)
            d["initial"]["submitted"]+=1
            with self.assertRaises(ValueError):
                run()

    def test_synthetic_cancellation_and_stale_state_rejected(self):
        src=deepcopy(next(s for s in self.raw if s["events"][0]["mode"]=="decode"))
        cmd=self.plan["commands"][src["index"]]
        marker=src["marker"]
        marker["variant"]="notify"
        for d in marker["decoders"]:
            d["offers"]=[]
        event=src["events"][0]
        # Synthetic two-ms oversleep exhausts the grant at the first boundary.
        # Keep the recorded late service and wrong answer. No win is awarded.
        t=event["agent_a"]["callback_times_ns"][0]+500
        marker["decoders"][0]["offers"]=[dict(start_ns=t,end_ns=t+2_100_000,ordinal=1,
                allowance=50_000,queued=False,notified=False,signal_ns=None)]
        def run(e):
            return T.verify(self.ctx,self.plan,e,marker,cmd,"notify",src["ack_ns"])
        r=run(event)
        self.assertFalse(r["notified_at_target"])
        self.assertGreater(r["window_ns"],P["LIMIT"])
        for key,value in (("status","cancelled"),("status","deferred"),("cache_sha256","e"*64),
                          ("active_tokens",0),("visible_ns",event["chat"]["last_ns"])):
            tmp=deepcopy(event)
            tmp["chat"][key]=value
            with self.assertRaises(ValueError):
                run(tmp)
        for key in ("agent_a","agent_b"):
            tmp=deepcopy(event)
            tmp[key]["ids"].pop()
            with self.assertRaises(ValueError):
                run(tmp)


if __name__=="__main__":
    unittest.main()
