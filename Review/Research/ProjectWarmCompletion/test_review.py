"""Use two sealed public screens. Simulated rows check failure arithmetic only."""
from copy import deepcopy
from pathlib import Path
import json
import runpy
import unittest

M=runpy.run_path(str(Path(__file__).resolve().with_name("review.py")))
BANK=M["MANIFEST"].parents[1]/"project-cycle2/evidence"
REVIEW=M["review"]
Warm=M["W"]["E"]["Warm"]


def screen(n):
    base=BANK/("w-screen-8192-02" if n==8192 else "w-screen-32704-01")/"data"
    read=lambda name:json.loads((base/(name+".json")).read_bytes())
    return read("plan"),read("verified"),[read(f"{i:02}") for i in range(16)]


def simulated_tail():
    # Exercise only the adapter with the frozen generation schedule and repeated screen clocks.
    p,r,source=screen(32704)
    p["profile"]="generation"
    p["commands"],p["arms"]=Warm.schedule(32704,p["profile"])
    runs,records=[],[]
    for i,cmd in enumerate(p["commands"]):
        j={"0":1,"8":5,"16":6}[cmd[-1]]
        record=deepcopy(source[j])
        record["index"]=i
        record["trace"]["command"]=cmd
        record["events"][0]["run"]=cmd[1]
        runs.append(dict(r["runs"][j],command=cmd))
        records.append(record)
    r.update(runs=runs,summary=Warm.outcome(runs,p))
    return p,r,records


class Completion(unittest.TestCase):
    def test_ordered_panel_and_missing_successes(self):
        short,long=[REVIEW(*screen(n)) for n in (8192,32704)]
        for report,n in ((short,40),(long,28)):
            self.assertEqual(report["release_qualified"],False)
            self.assertIs(report["resources_ok"],True)
            self.assertIsNone(report["resource_hold"])
            self.assertEqual(sum(g["attempts"] for g in report["panels"]),40)
            self.assertEqual(sum(g["correct"] for g in report["panels"]),n)
            for g in report["panels"]:
                self.assertIsNone(g["roles"]["chat"]["scheduled"]["p95_ms"])
                self.assertGreater(g["service_per_minute"],g["process_per_minute"])
        decode=next(x for x in long["panels"] if x["mode"]=="decode" and x["depth"]=="one")
        self.assertEqual((decode["all_correct"],decode["incorrect"]),(0,4))
        self.assertIsNone(decode["roles"]["agent_a"]["scheduled"]["mean_ms"])
        self.assertEqual(decode["roles"]["chat"]["submitted"]["observed"],4)
        self.assertAlmostEqual(decode["roles"]["chat"]["scheduled"]["mean_ms"],528.00,places=2)

    def test_complete_resource_hold_keeps_denominators_and_both_clocks(self):
        p,r,records=simulated_tail()
        before=REVIEW(p,r,records)
        self.assertTrue(before["resources_ok"])
        for g in before["panels"]:
            self.assertIsNotNone(g["roles"]["chat"]["submitted"]["p95_ms"])
        # One loaded process touches the exclusive limit. A separate idle poll is lost.
        limit=M["LIMIT"]
        trace=records[198]["trace"]
        trace["samples"][0]["rows"]["TOTAL"]["wired_bytes"]=limit
        trace["sampled_peak_bytes"]=limit
        r["runs"][198].update(sampled_peak_bytes=limit,sampled_below_12_gib=False)
        r["summary"]=Warm.outcome(r["runs"],p)
        over=REVIEW(p,r,records)
        self.assertFalse(over["resources_ok"])
        self.assertEqual(over["resource_hold"]["over_limit_indices"],[198])
        self.assertEqual(over["resource_hold"]["missed_poll_indices"],[])
        trace=records[199]["trace"]
        trace["missed"].append(trace["samples"].pop(0)["seconds"])
        r["runs"][199].update(samples=len(trace["samples"]),missed_polls=1,other_missed_polls=1)
        r["summary"]=Warm.outcome(r["runs"],p)
        held=REVIEW(p,r,records)
        self.assertFalse(held["resources_ok"])
        self.assertEqual(held["resource_hold"],dict(over_limit_indices=[198],missed_poll_indices=[199],
                                                    missed_polls=1,sampled_peak_bytes=limit))
        for old,g in zip(before["panels"],held["panels"],strict=True):
            for key in ("attempts","all_correct","correct","incorrect","service_seconds","process_seconds"):
                self.assertEqual(g[key],old[key])
            for key in ("process_per_minute","service_per_minute"):
                self.assertIsNone(g[key])
            for key in ("scheduled","submitted"):
                self.assertEqual(g["roles"]["chat"][key],dict(observed=100,mean_ms=None,p95_ms=None))
        r["summary"]["target_met"]=True
        with self.assertRaisesRegex(ValueError,"resource failure credited"):
            REVIEW(p,r,records)

    def test_missed_poll_holds_screen_without_masking_bad_evidence(self):
        p,r,rows=screen(8192)
        t=rows[0]["trace"]
        t["missed"].append(t["samples"].pop(0)["seconds"])
        r["runs"][0].update(samples=len(t["samples"]),missed_polls=1,other_missed_polls=1)
        r["summary"]=Warm.outcome(r["runs"],p)
        held=REVIEW(p,r,rows)
        self.assertFalse(held["resources_ok"])
        self.assertEqual(held["resource_hold"]["over_limit_indices"],[])
        self.assertEqual(held["resource_hold"]["missed_poll_indices"],[0])
        t["sampled_peak_bytes"]+=1
        with self.assertRaisesRegex(ValueError,"resource receipt mismatch"):
            REVIEW(p,r,rows)
        rows[2]["events"][0]["agent_a"]["active_tokens"]-=1
        with self.assertRaisesRegex(ValueError,"fresh control mismatch"):
            REVIEW(p,r,rows)

    def test_denominator_includes_wrong_and_truncated_time(self):
        def sample(s,t):
            lag=None if s!="correct" else 7
            return dict(items=dict(chat=dict(status=s,scheduled_ns=lag,submitted_ns=lag)),
                        process_ns=2*t*10**9,service_ns=t*10**9)
        report=M["group"]([sample("incorrect",1),sample("truncated",3),sample("correct",2)])
        self.assertEqual([report[k] for k in ("correct","incorrect","truncated","attempts")],[1,1,1,3])
        self.assertEqual(report["service_per_minute"],10)
        self.assertEqual(report["process_per_minute"],5)
        self.assertEqual(M["statistics"](list(range(1,101)))["p95_ms"],95/1e6)
        self.assertIsNone(M["statistics"](list(range(1,100))+[None])["p95_ms"])

    def test_terminal_clock_uses_last_callback(self):
        p,r,rows=screen(8192)
        e=rows[2]["events"][0]
        a=M["measure"](p,r["runs"][2],2,rows[2])
        j=e["chat"]
        self.assertGreater(j["callback_times_ns"][-1],j["last_ns"])
        self.assertEqual(a["items"]["chat"]["scheduled_ns"],j["callback_times_ns"][-1]-e["due_ns"])
        self.assertEqual(a["items"]["agent_b"]["scheduled_ns"],e["agent_b"]["callback_times_ns"][-1]-
                         e["agent_b"]["enqueued_ns"])
        self.assertNotEqual(a["items"]["chat"]["submitted_ns"],r["runs"][2]["submit_ns"])

    def test_changed_evidence(self):
        source=screen(32704)
        for fault in ("prompt_sha256","cache_sha256","active_tokens","task_exact","earlier","after",
                      "masked","unfinished","missing","allocation","process","duplicate","swap"):
            p,r,rows=deepcopy(source)
            j=rows[2]["events"][0]["agent_a"]
            if fault in j:
                j[fault]=False
            elif fault=="task_exact":
                r["runs"][2]["task_exact"]["agent_a"]=True
            elif fault=="earlier":
                j["callback_times_ns"][-1]=j["last_ns"]-1
            elif fault=="after":
                j["callback_times_ns"][-1]=j["return_ns"]+1
            elif fault=="masked":
                r["scores"]["agent_a"]["exact"]=p["scores"]["agent_a"]["exact"]=True
            elif fault=="unfinished":
                rows.pop()
            elif fault=="missing":
                j["callback_times_ns"].pop()
            elif fault=="allocation":
                j["admission"]["limit"]+=1
            elif fault=="process":
                rows[2]["elapsed_ns"]+=100
            elif fault=="duplicate":
                rows[2]=rows[3]
            elif fault=="swap":
                rows[2]["swap_after"]+=1
            else:
                self.fail(fault)
            with self.subTest(fault=fault),self.assertRaises(ValueError):
                REVIEW(p,r,rows)

    def test_unstopped_output_cannot_win(self):
        ids=[16]*6
        answer=M["answer"]
        expected=["111111"]
        self.assertEqual(answer(ids+[151643],expected)["status"],"correct")
        self.assertEqual(answer(ids+[220]*58,expected)["status"],"truncated")
        self.assertEqual(answer(ids+[151645],["222222"])["status"],"incorrect")
        for seq in (ids,ids+[151645,151643],[15,88,151645],[],[True,151645],ids*11):
            with self.assertRaises(ValueError):
                answer(seq,expected)


if __name__=="__main__":
    unittest.main()
