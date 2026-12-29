"""Rebuild registrations and exercise the separate stop policy without starting a collector."""
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
G=runpy.run_path(str(HERE/"guard.py"))
D=runpy.run_path(str(HERE.parent/"ProjectCombinedCheck/design.py"))
safety=G["safety"]


def trial(n):
    folder=G["ROOT"]/f"docs/prefill/project-cycle2/evidence/c-smoke-{n}-01/data"
    plan=json.loads((folder/"plan.json").read_bytes())
    plan.update(profile="safety",commands=D["commands"](n,"safety"))
    pin=D["digest"](D["encode"](plan))
    rows=[]
    for cmd in plan["commands"]:
        loaded=cmd[5]!="alone"
        calls=3 if loaded else 1
        rows.append(dict(command=cmd,loaded=loaded,contract=cmd[5]=="contract",forced=cmd[2]=="forced",
                         count=calls,emitted=64*calls,all_visible=True,ticket_ok=True,power="AC Power",
                         missed_polls=0,swapouts=0,samples=4,sampled_below_12_gib=True,
                         sampled_peak_bytes=(12 << 30)-1))
    loaded=sum(x["loaded"] for x in rows)
    return plan,pin,len(rows),dict(pin=pin,n=n,profile="safety",verified=len(rows),runs=rows,complete=True,
        matched_predictions=192*loaded,matched_active_caches=3*loaded,
        summary=dict(observations_complete=True,cancelled_retried=sum(x["contract"] for x in rows)))


class Checks(unittest.TestCase):
    def test_registered_cases(self):
        for n in (8192,32704):
            p,h,k,d=trial(n)
            self.assertEqual(G["FIXED"][n],(h,k))
            safety(p,h,0,None)
            safety(p,h,k,d)
            safety(p,h,14,dict(d,runs=d["runs"][:14],verified=14,complete=False,
                     matched_predictions=0,matched_active_caches=0,summary={}))

    def test_safety_boundary(self):
        for key,value in (("missed_polls",1),("swapouts",1),("swapouts",False),
                          ("sampled_peak_bytes",12<<30),("sampled_peak_bytes",0),
                          ("sampled_below_12_gib",False),("power","Battery Power"),
                          ("samples",0),("all_visible",False),("ticket_ok",False)):
            with self.subTest(key=key,value=value):
                p,h,k,d=trial(32704)
                d["runs"][2][key]=value
                with self.assertRaises(ValueError):
                    safety(p,h,k,d)

    def test_wrong_coverage(self):
        p,h,k,d=trial(8192)
        for name,value in (("verified",k-1),("matched_predictions",0),("matched_active_caches",0),
                           ("complete",False),("summary",dict(d["summary"],cancelled_retried=3))):
            with self.assertRaises(ValueError):
                safety(p,h,k,dict(d,**{name:value}))
        with self.assertRaises(ValueError):
            safety(dict(p,n=32704),h,k,d)
        for key,value in (("count",1),("forced",False),("emitted",191),("command",[])):
            p,h,k,d=trial(32704)
            d["runs"][14][key]=value
            with self.assertRaises(ValueError):
                safety(p,h,k,d)

    def test_reject_unapproved_slot(self):
        with self.assertRaises(ValueError):
            G["checked_prefix"](HERE,8192,0)
        with self.assertRaises(ValueError):
            G["main"](["run","32704","30"])

    def test_stale_or_noisy_window_never_starts(self):
        m=G["main"]
        for prior,readings in (([10,11],(11,11,4)),([10,10],(10,12,4))):
            with patch.dict(m.__globals__,held=lambda:None,checked_prefix=lambda *a:prior.pop(0),
                            swaps=lambda:12,S=dict(G["S"],quiet=lambda *_:readings,note=lambda *_:None)), \
                 patch.object(G["os"],"execv") as start, patch.object(Path,"cwd",return_value=G["ROOT"]):
                if prior[1]==11:
                    with self.assertRaises(ValueError):
                        m(["run","8192","3"])
                else:
                    self.assertEqual(m(["run","8192","3"]),97)
                start.assert_not_called()


if __name__=="__main__":
    unittest.main()
