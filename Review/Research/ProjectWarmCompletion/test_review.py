"""Use two sealed public screens. Simulated rows check failure arithmetic only."""
from copy import deepcopy
from pathlib import Path
import json
import runpy
import unittest

M=runpy.run_path(str(Path(__file__).resolve().with_name("review.py")))
BANK=M["MANIFEST"].parents[1]/"project-cycle2/evidence"
REVIEW=M["review"]


def screen(n):
    base=BANK/("w-screen-8192-02" if n==8192 else "w-screen-32704-01")/"data"
    read=lambda name:json.loads((base/(name+".json")).read_bytes())
    return read("plan"),read("verified"),[read(f"{i:02}") for i in range(16)]


class Completion(unittest.TestCase):
    def test_ordered_panel_and_missing_successes(self):
        short,long=[REVIEW(*screen(n)) for n in (8192,32704)]
        for report,n in ((short,40),(long,28)):
            self.assertEqual(report["release_qualified"],False)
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
