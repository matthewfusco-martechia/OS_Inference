from pathlib import Path
import runpy
import unittest

R = Path(__file__).resolve().parent
M = runpy.run_path(str(R/"arrivals.py"))
D = runpy.run_path(str(R.parent/"ProjectCombinedCheck/design.py"))


def example(p="short-read",size=8192,outliers=0):
    rows = []
    for i,cmd in enumerate(D["commands"](size,p)):
        loaded = cmd[5]!="alone"
        talk = cmd[-1]
        ns = ((500 if (i-6)//2<outliers else 110) if loaded else 100)*10**6
        rows.append(dict(loaded=loaded,contract=False,forced=cmd[2]=="forced",switches="".join(cmd[3:5]),
                         chat=talk if talk.startswith("chat_") else None,trigger=cmd[5],
                         b="agent_b" if loaded else None,count=3 if loaded else 1,
                         exact=(2 if size==32704 else 3) if loaded else 1,elapsed_s=1,
                         sampled_below_12_gib=True,sampled_peak_bytes=10<<30,deferred=False,missed_polls=0,
                         ticket_ok=True,swapouts=0,all_visible=True,ticket_ns=ns,agents_end_ns=20*10**9,
                         required=100,tasks={talk:dict(visible_ns=ns,queue_ns=2*10**6)}))
    return dict(runs=rows,verified=len(rows),complete=True,n=size,profile=p,summary=D["summarize"](rows,p))


class Arrivals(unittest.TestCase):
    def test_all(self):
        for p in D["PROFILES"][3:]:
            for n in (8192,32704):
                r = M["arrivals"](example(p,n))
                self.assertTrue(r["registered_pass"] and r["all_leave_block_out_pass"])
                self.assertEqual(r["primary"]["p95_ratio"],1.1)
                self.assertEqual(r["exact_loaded_out_of_300"],300 if n==8192 else 200)
                self.assertEqual(r["correct_loaded_chat_out_of_100"],100)

    def test_outlier_boundary(self):
        r = M["arrivals"](example(outliers=5))
        self.assertTrue(r["registered_pass"])
        self.assertFalse(r["all_leave_block_out_pass"])
        self.assertEqual(r["leave_block_out_range"],[1.1,5.0])
        self.assertFalse(M["arrivals"](example(outliers=6))["registered_pass"])

    def test_reject(self):
        for f in (lambda x:x["runs"].pop(),lambda x:x.update(complete=False),
                  lambda x:x["runs"][7].update(trigger="read-140"),
                  lambda x:x["runs"][8].update(switches="10"),
                  lambda x:x["runs"][11].update(missed_polls=1),
                  lambda x:x["runs"][17].update(ticket_ns=10),
                  lambda x:x["runs"][6].update(deferred=True),
                  lambda x:x["summary"].update(p95_ratio=0.9)):
            v = example()
            f(v)
            with self.assertRaises(ValueError):
                M["arrivals"](v)

    def test_quiet_missing_observation(self):
        x = example()
        x["runs"][39]["missed_polls"] = 1
        x["summary"] = D["summarize"](x["runs"],x["profile"])
        r = M["arrivals"](x)
        self.assertFalse(r["registered_pass"])
        self.assertFalse(r["observations_complete"])


if __name__=="__main__":
    unittest.main()
