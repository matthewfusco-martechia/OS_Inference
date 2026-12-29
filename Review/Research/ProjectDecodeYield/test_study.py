"""Synthetic clocks for delayed foreground work. Use the original natural controls."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

HERE=Path(__file__).resolve().parent
S=runpy.run_path(str(HERE/"study.py"))
Y=S["YieldStudy"]
orig=runpy.run_path(str(HERE.parent/"ProjectPathCheck/test_veto.py"))["example"]


def stretch(value,key=""):
    if isinstance(value,dict):
        return {k:stretch(v,k) for k,v in value.items()}
    if isinstance(value,list):
        return [stretch(v,key) for v in value]
    return value*10**6 if key.endswith("_ns") and value is not None else value


def sample(n=8192,arm="quarters",k=8,blocks=2):
    drop=arm=="quarters" and blocks>=0
    ctx,p,e,m,command,_,ack=orig(n,"recheck",k,"encoding" if drop else "late")
    m["arm"]=arm
    for d in m["decoders"]:
        for s in d["veto"]["steps"]:
            pieces = []
            if arm=="quarters" and s["rechecked"]:
                lost="discarded_ns" in s
                count=blocks if lost else 3
                for j in range(count):
                    t=s["attempt_ns"]+j*5+1
                    pieces.append(dict(ready_ns=t,commit_ns=t+1,
                        completed_ns=s["encoded_ns"] if lost and j+1==count else t+3))
            s["completed_blocks"]=pieces
    return ctx,p,stretch(e),stretch(m),command,arm,ack*10**6


def screen(n):
    jobs,arms=Y.schedule(n,"screen")
    records=[]
    for job,arm in zip(jobs,arms,strict=True):
        row=Y.verify(*sample(n,arm,int(job[3])))
        row.update(arm=arm,command=job,missed_polls=0,swapouts=0,sampled_peak_bytes=10<<30,
                   sampled_below_12_gib=True,largest_sampling_gap_s=0.5)
        records.append(row)
    return records,dict(n=n,profile="screen")


class Check(unittest.TestCase):
    def test_schedule(self):
        for n in (8192,32704):
            jobs,arms=Y.schedule(n,"screen")
            self.assertEqual(len(set(x[1] for x in jobs)),16)
            for a in S["ARMS"]:
                self.assertEqual(Y.options(a)["OS_PROJECT_VETO"],a)
                self.assertEqual(Y.options(a)["OS_PROJECT_WARM_RING"],"one")
                self.assertEqual(sorted(int(j[3]) for j,b in zip(jobs,arms) if a==b),[0]*4+[8,8,16,16])
            self.assertEqual(Y.files()["delay_ns"],{"8":8000000,"16":22000000})
        for bad in (4096,16384,32768):
            self.assertRaises(ValueError,Y.schedule,bad,"screen")

    def test_block_interruption(self):
        for n in (8192,32704):
            for k in (8,16):
                for count in range(4):
                    v=Y.verify(*sample(n,"quarters",k,count))
                    self.assertEqual(v["detected_ordinal"],k)
                    self.assertEqual(v["completed_blocks"],3*(k-1+27)+count)
                    self.assertEqual(v["abandoned_blocks"],count)
                    self.assertEqual(v["interrupted_in_partial_command"],count>0)
                    self.assertEqual(v["arrival_ns"],v["submit_ns"]+v["late_ns"])
                    self.assertEqual(v["scheduled_delay_ns"],S["DELAYS"][k])
                self.assertFalse(Y.verify(*sample(n,"full",k))["completed_blocks"])
                self.assertFalse(Y.verify(*sample(n,"quarters",k,-1))["interrupted_in_partial_command"])

    def test_idle_and_recompute(self):
        for a in S["ARMS"]:
            q=Y.verify(*sample(8192,a,0))
            self.assertEqual(q["submit_ns"],q["arrival_ns"])
            self.assertEqual(q["scheduled_delay_ns"],0)
            self.assertEqual(q["completed_blocks"],0)
        v=list(sample())
        v[3]["decoders"][0]["veto"]["steps"][8]["completed_blocks"]=[{}]
        self.assertRaises(ValueError,Y.verify,*v)

    def test_timing_and_owner(self):
        for bad in ("ready","receipt","after","drop","missing","extra","payload","owner","clock","partial","before"):
            v=list(sample())
            e,m=v[2:4]
            calls=m["decoders"][0]["veto"]["steps"]
            lost=calls[7]
            blocks=lost["completed_blocks"]
            if bad=="ready": blocks[0]["ready_ns"]=blocks[0]["commit_ns"]+5
            if bad=="receipt": blocks[0]["completed_ns"]=e["received_ns"]+1
            if bad=="after": blocks[1]["completed_ns"]+=1
            if bad=="drop": lost["discarded_ns"]=lost["encoded_ns"]-1
            if bad=="missing": calls[0]["completed_blocks"].pop()
            if bad=="extra": blocks.extend(deepcopy(blocks))
            if bad=="payload": e["agent_a"]["ids"][-1]-=1
            if bad=="owner": e["owner_denied"]=False
            if bad=="clock": blocks[0]["ready_ns"]=None
            if bad=="partial": blocks[0]["ignored"]=1
            if bad=="before": e["submit_ns"]=e["signal_ns"]+1
            with self.subTest(bad=bad),self.assertRaises((ValueError,TypeError,AssertionError)):
                Y.verify(*v)

    def test_both_receipts_inside_host_windows(self):
        for n in (8192,32704):
            for k in (8,16):
                partial=sample(n,"quarters",k)
                end=partial[3]["decoders"][0]["veto"]["steps"][k-1]["completed_blocks"][-1]
                end["commit_ns"]=partial[2]["received_ns"]+1
                self.assertFalse(Y.verify(*partial)["interrupted_in_partial_command"])
                full=sample(n,"full",k)
                self.assertTrue(Y.verify(*full)["received_during_whole_step"])
                full[2]["agent_a"]["token_times_ns"][k]=full[2]["submit_ns"]-1000
                self.assertFalse(Y.verify(*full)["received_during_whole_step"])
            rows,p=screen(n)
            for row in rows:
                if row["arm"]=="full":
                    row["received_during_whole_step"]=False
            totals=Y.outcome(rows,p)
            self.assertFalse(totals["advance"])
            self.assertEqual(totals["winning_ordinals"],[])
            self.assertEqual(len(totals["arrival_saved_ms"]),4)

    def test_full_decision(self):
        for n in (8192,32704):
            rows,p=screen(n)
            r=Y.outcome(rows,p)
            self.assertTrue(r["complete"] and r["advance"])
            self.assertFalse(r["paired_p95_established"] or r["release_qualified"])
            self.assertEqual(r["delivered_ids"],560 if n==8192 else 504)
            self.assertEqual(r["matched_active_states"],32)
            self.assertEqual(r["all_correct"],32 if n==8192 else 24)
            self.assertEqual(r["winning_ordinals"],[8,16,16,8])
            self.assertFalse(Y.outcome(rows[:15],p)["advance"])
            self.assertRaises(ValueError,Y.outcome,rows[1:],p)

    def test_comparison_rendering(self):
        render=runpy.run_path(str(HERE.parent/"ProjectOutcomes/report.py"))["warmed"]
        rows,p=screen(32704)
        result=Y.outcome(rows,p)
        body=render({"test":("yield",result,{})})
        self.assertIn("24 of 32 answers",body)
        self.assertIn("Ten layers",body)
        self.assertIn("Retest",body)
        self.assertIn("Hold",render({"test":("yield",dict(result,advance=False),{})}))

    def test_no_credit_for_jitter_or_cost(self):
        base,p=screen(8192)
        for kind in ("wrong","late","partial","agent","queue","peak","order","gap"):
            rows=deepcopy(base)
            for r in rows:
                if r["arm"]=="quarters" and r["mode"]=="decode":
                    if kind=="wrong": r["ticket_correct"]=False
                    if kind=="late": r["on_time_service"]=False
                    if kind=="partial": r["interrupted_in_partial_command"]=False
                    if kind=="agent": r["finish_ns"]*=2
                    if kind=="queue": r["queue_ns"]*=999
                    if kind=="peak": r["sampled_peak_bytes"]+=1<<30
                    if kind=="order" and r["value"]==8: r["detected_ordinal"]=9
                    if kind=="gap": r["arrival_ns"]*=99
            with self.subTest(case=kind):
                self.assertFalse(Y.outcome(rows,p)["advance"])


if __name__=="__main__":
    unittest.main()
