"""Exercise the same existing offline warm and natural-reference verifiers."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

HERE=Path(__file__).resolve().parent
S=runpy.run_path(str(HERE/"study.py"))
P=S["Priority"]
orig=runpy.run_path(str(HERE.parent/"ProjectDecodeYield/test_study.py"))["sample"]


def sample(pipe=True,k=8,count=2,post=False):
    ctx,p,e,m,command,_,ack=orig(k=k,blocks=min(count,3))
    m["arm"]=arm="pipeline" if pipe else "quarters"
    m["timer"]=dict(armed_ns=e["signal_ns"]+100,due_ns=e["signal_ns"]+S["DELAYS"][k],
                    wake_ns=e["submit_ns"]-100) if k else None
    step=5 if pipe else 10
    for d in m["decoders"]:
        for s in d["veto"]["steps"]:
            lost="discarded_ns" in s
            total=(8 if pipe else 3) if s["rechecked"] else 0
            limit=count if lost else total
            t,last=s["attempt_ns"],s["encoded_ns"]
            parts=[]
            s["completed_blocks"]=parts
            for j in range(limit):
                previous=parts[-1] if parts else {}
                ready=(previous.get("commit_ns" if pipe else "completed_ns",t)+1)
                checked=previous["completed_ns"]+1 if pipe and parts else ready
                end=checked+3
                if lost and j+1==limit:
                    end=last if post else last-5
                parts.append(dict(ready_ns=ready,checked_ns=checked,commit_ns=checked+1,
                                  completed_ns=end,through_layer=step*(j+1)))
            s.update(prepared_layer=((limit+1)*step if limit<total else 0),
                     prepared_ns=(parts[-1]["commit_ns"]+1 if pipe and parts else last))
            if lost and post:
                s.update(prepared_layer=parts[-1]["through_layer"],prepared_ns=parts[-1]["ready_ns"])
            elif lost and parts and not pipe:
                parts[-1]["completed_ns"]=e["received_ns"]-1
    return ctx,p,e,m,command,arm,ack


def screen():
    rows=[]
    jobs,arms=P.schedule(8192,"screen")
    for job,arm in zip(jobs,arms,strict=True):
        r=P.verify(*sample(arm=="pipeline",int(job[3]),post=arm=="quarters"))
        r.update(arm=arm,command=job,missed_polls=0,swapouts=0,sampled_peak_bytes=10<<30,
                 sampled_below_12_gib=True,largest_sampling_gap_s=0.5)
        rows.append(r)
    return rows,dict(n=8192,profile="screen")


class Check(unittest.TestCase):
    def test_published_comparators(self):
        summary=runpy.run_path(str(HERE/"prior.py"))["report"]()
        self.assertEqual(summary["fixed_trace_mean_ms"],1.6684275)
        self.assertFalse(summary["old_screen_advanced"] or summary["service_8k"]["advanced"])
        self.assertEqual(summary["winning_ordinals"],[8,8])
        floor=summary["generation_floors"]
        for name,arm,ids,over in (
                ("y-screen-8192-01","full",[0,6,9,15],1),
                ("y-screen-8192-01","quarters",[1,7,8,14],0),
                ("w-screen-32704-01","one",[1,1,14,14],2),
                ("w-screen-32704-01","two",[0,0,15,15],1)):
            r=floor[name][arm]
            self.assertEqual([x["alone"] for x in r["pairs"]],ids)
            self.assertEqual(r["private_pairs_over_110"],over)
            self.assertFalse(r["private_over_110"] or r["no_busy_queue_due_over_110"])
            self.assertGreater(r["due_slack_ms"],0)

    def test_arms(self):
        jobs,arms=P.schedule(8192,"screen")
        self.assertEqual(len({j[1] for j in jobs}),16)
        self.assertRaises(ValueError,P.schedule,32704,"screen")
        self.assertRaises(ValueError,P.options,"full")
        self.assertEqual(P.options("pipeline"),dict(P.options("quarters"),OS_PROJECT_VETO="pipeline"))
        self.assertEqual(P.files()["timer"],"strict absolute deadline, no spin")
        for arm in S["ARMS"]:
            self.assertEqual([j[3] for j,a in zip(jobs,arms) if a==arm],["0","8","16","0","0","16","8","0"])

    def test_all_boundaries(self):
        for k in (8,16):
            for pipe in (False,True):
                for count in range(9 if pipe else 4):
                    for post in ((False,True) if count and not pipe else (False,)):
                        v=P.verify(*sample(pipe,k,count,post))
                        self.assertEqual(v["recomputed_layers"],count*(5 if pipe else 10))
                        self.assertEqual(v["completed_blocks"],(k-1+27)*(8 if pipe else 3)+count)
                        self.assertEqual(v["receipt_in_partial"],count>0 and (pipe or post))
                        self.assertEqual(v["detected_ordinal"],k)
                        self.assertEqual(v["due_to_visible_ns"],v["due_to_submit_ns"]+v["queue_ns"]+v["private_ns"])
                        self.assertEqual(v["due_to_drain_ns"],v["due_to_submit_ns"]+v["submit_to_drain_ns"])
                        self.assertEqual(v["queue_ns"],v["drain_to_claim_ns"]+v["submit_to_drain_ns"])
                        self.assertEqual(v["due_to_submit_ns"],25_000_000-S["DELAYS"][k])
                late=P.verify(*sample(pipe,k,-1))
                self.assertTrue(late["receipt_in_final"])
                self.assertFalse(late["receipt_in_partial"])
                self.assertGreater(late["detected_ordinal"],k)
                idle=P.verify(*sample(pipe,0))
                self.assertEqual(idle["due_to_visible_ns"],idle["submit_ns"])
                self.assertEqual(idle["completed_blocks"],0)

    def test_illegal_order(self):
        for kind in ("timer","timer_early","signal","after","timer_extra","cross","two_live","too_late",
                     "skip","head","deferred","count","extra","owner","callback","slot","admission"):
            x=sample()
            e,m=x[2:4]
            last=m["decoders"][0]["veto"]["steps"][7]
            b=last["completed_blocks"]
            if kind=="timer": m["timer"]=None
            if kind=="timer_early": m["timer"]["wake_ns"]=m["timer"]["due_ns"]-1
            if kind=="signal": m["timer"]["due_ns"]+=1
            if kind=="after": m["timer"]["wake_ns"]=e["submit_ns"]+1
            if kind=="timer_extra": m["timer"]["credit"]=True
            if kind=="cross": b[0]["completed_ns"]=e["received_ns"]+1
            if kind=="two_live": b[1]["checked_ns"]=b[0]["completed_ns"]-1
            if kind=="too_late": last["prepared_ns"]=b[1]["completed_ns"]+1
            if kind=="skip": last["prepared_layer"]+=5
            if kind=="head": last["prepared_layer"]=0
            if kind=="deferred": last["discarded_ns"]=e["chat"]["begin_ns"]
            if kind=="count": b.pop()
            if kind=="extra": b[0]["ignored"]=1
            if kind=="owner": e["owner_denied"]=False
            if kind=="callback": e["agent_a"]["ids"][-1]-=1
            if kind=="slot": e["agent_b"]["slot"]=0
            if kind=="admission": e["chat"]["admission"]["held"]=0
            with self.subTest(kind=kind),self.assertRaises((AssertionError,ValueError,TypeError,KeyError)):
                P.verify(*x)

    def test_early_and_missed_receipt(self):
        x=sample()
        last=x[3]["decoders"][0]["veto"]["steps"][7]
        last["completed_blocks"][-1]["completed_ns"]=x[2]["received_ns"]-1
        self.assertFalse(P.verify(*x)["receipt_in_partial"])
        x=sample(False,8,1,True)
        last=x[3]["decoders"][0]["veto"]["steps"][7]
        last["prepared_ns"]+=1
        self.assertRaises(ValueError,P.verify,*x)

    def test_screen(self):
        rows,p=screen()
        d=P.outcome(rows,p)
        self.assertEqual((d["all_correct"],d["matched_active_states"],d["delivered_ids"]),(32,32,560))
        self.assertFalse(d["advance"] or d["paired_p95_established"] or d["release_qualified"])
        self.assertFalse(P.outcome(rows[:-1],p)["advance"])
        rows.reverse()
        self.assertRaises(ValueError,P.outcome,rows,p)

    def test_decision_separate_savings(self):
        # Positive control of the aggregate rule only, never a native record.
        rows,p=screen()
        for r in rows:
            if r["mode"]=="alone":
                r["submit_ns"]=r["due_to_visible_ns"]=200_000_000
                continue
            wait=5_000_000 if r["arm"]=="pipeline" else 10_000_000
            r.update(due_to_drain_ns=wait,submit_to_drain_ns=wait-100,due_to_claim_ns=wait+100,
                     queue_ns=wait,submit_ns=200_000_000+wait,due_to_visible_ns=200_000_100+wait)
        self.assertTrue(P.outcome(rows,p)["advance"])
        for issue in ("no_queue_win","no_drain","no_evidence","miss_memory","invalid","no_actual",
                      "late","compromised","idle_cost","slow_agents","swap","watchdog","sender_only"):
            data=deepcopy(rows)
            for r in data:
                if r["arm"]!="pipeline": continue
                if issue=="idle_cost" and r["mode"]=="alone": r["submit_ns"]*=2
                if r["mode"]!="decode": continue
                if issue=="no_queue_win": r["queue_ns"]*=2
                if issue=="no_drain": r["submit_to_drain_ns"]*=3
                if issue=="no_evidence": r["receipt_in_partial"]=False
                if issue=="miss_memory": r["peak_mlx_bytes"]*=2
                if issue=="invalid": r["ticket_correct"]=False
                if issue=="no_actual": r["detected_ordinal"]+=1
                if issue=="late": r["due_to_visible_ns"]*=2
                if issue=="compromised": r["exact"]-=1
                if issue=="slow_agents": r["finish_ns"]*=2
                if issue=="swap": r["swapouts"]=1
                if issue=="watchdog": r["missed_polls"]=1
                if issue=="sender_only": r["submit_ns"]+=6_000_000
            with self.subTest(issue=issue):
                self.assertFalse(P.outcome(data,p)["advance"])


if __name__=="__main__":
    unittest.main()
