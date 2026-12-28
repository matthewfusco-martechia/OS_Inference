"""Preregistration, transfer, warm-start and conservative decision tests using synthetic clocks."""
from copy import deepcopy
from pathlib import Path
import runpy
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
H,W = (runpy.run_path(str(HERE/f"{key}.py")) for key in ("handoff","warm"))
L = H["L"]
Fine = runpy.run_path(str(HERE/"boundaries.py"))["Boundaries"]
BV = runpy.run_path(str(L["LIVE"]/"check_boundaries_test.py"))
Transition = runpy.run_path(str(HERE/"transition.py"))["Transition"]
HV,WV = (runpy.run_path(str(L["LIVE"]/f"check_{key}_test.py")) for key in ("handoff","warm"))
Warm,Handoff = W["Warm"],H["Handoff"]
G = 1<<30


def fake(policy,n):
    profile = policy.profiles[0]
    commands,arms = policy.schedule(n,profile)
    rows = []
    for command,arm in zip(commands,arms):
        mode,value = command[2],int(command[3])
        late = value==64
        deferred = late and arm=="old"
        route = ("after_b" if deferred else "agent_b") if late else "agent_a"
        queue = (6000 if deferred else 80 if arm=="two" else 40)*10**6
        rows.append(dict(command=command,arm=arm,mode=mode,value=value,late=late,crossed=late and arm=="new",
                         route=route,disposition="deferred" if deferred else "served",on_time_service=not late,
                         queue_ns=queue,intended_ns=queue+220*10**6,submit_ns=queue+215*10**6,finish_ns=50*10**9,
                         warmup_ids=7,warmup_reused=0,warmup_ns=10**9,tokens=7,jobs=1,exact=1,
                         sampled_peak_bytes=11*G,peak_mlx_bytes=10*G,missed_polls=0,swapouts=0,
                         sampled_below_12_gib=True,lifetime_rss_bytes=9*G,lifetime_footprint_bytes=4*G,
                         all_visible=True,ticket_correct=True))
    return rows,dict(n=n,profile=profile,commands=commands,arms=arms)


class TestStudies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = L["S"]["context"](L["ROOT"],TOKENIZER)

    def test_schedule(self):
        for n in (8192,32704):
            for policy in (Warm,Handoff,Transition,Fine):
                study = L["Study"](self.ctx,policy)
                for profile in policy.profiles:
                    p = study.plan("3"*64,n,profile)
                    if profile in ("generation","original-generation","prompt"):
                        self.assertEqual(len(p["arms"]),200)
                        self.assertEqual(sum(r[2]=="alone" for r in p["commands"]),100)
                        self.assertEqual(set(p["arms"]),{"fine" if policy==Fine else "one" if profile=="generation" else "two"})
                    with tempfile.TemporaryDirectory() as tmp:
                        root = Path(tmp).resolve()
                        for change in ({},dict(sources="a"*64),dict(arms=p["arms"][:-1]),dict(controls=[])):
                            raw = L["encode"](dict(p,**change))
                            (root/"plan.json").write_bytes(raw)
                            if change:
                                with self.assertRaises(ValueError):
                                    study.load(root,L["digest"](raw))
                            else:
                                self.assertEqual(study.load(root,L["digest"](raw))["profile"],profile)

    def test_existing_transition_receipts(self):
        # This stricter CPU pass checks earlier successful records, not a live run of the revised Swift host.
        root=L["ROOT"]/"docs/prefill/project-cycle2/evidence/h-edge-32704-01/data"
        p=self.ctx[0]["parse"]((root/"plan.json").read_bytes())
        rows=[]
        for i,command in enumerate(p["commands"]):
            row=self.ctx[0]["parse"]((root/f"{i:02}.json").read_bytes())
            rows.append(Transition.verify(self.ctx,p,row["events"][0],None,command,row["arm"],row["ack_ns"]))
        self.assertEqual((len(rows),sum(x["crossed"] for x in rows)),(12,4))

    def test_handoff(self):
        for n in (8192,32704):
            study = L["Study"](self.ctx,Handoff)
            p = study.plan("b"*64,n,"edge")
            event,refs = HV["crossed"](n)
            cmd = p["commands"][1]
            event["run"] = cmd[1]
            x = Handoff.verify(self.ctx,dict(p,controls=refs),event,None,cmd,"new",10**9)
            self.assertTrue(x["late"] and x["crossed"])
            self.assertEqual(Transition.verify(self.ctx,dict(p,controls=refs),event,None,cmd,"new",10**9),x)
            with self.assertRaises(ValueError):
                Transition.verify(self.ctx,dict(p,controls=refs),dict(event,between=None),None,cmd,"new",10**9)
            for bad in (dict(between=None),dict(trigger="token")):
                with self.assertRaises(ValueError):
                    Handoff.verify(self.ctx,dict(p,controls=refs),dict(event,**bad),None,cmd,"new",10**9)
            rows,p = fake(Handoff,n)
            self.assertTrue(Handoff.outcome(rows,p)["advance"])
            for changed in (dict(route="before_b",disposition="deferred",crossed=False),
                            dict(route="after_b",disposition="deferred",crossed=False),
                            dict(missed_polls=1),dict(intended_ns=600_000_000),dict(finish_ns=400*10**9)):
                bad = deepcopy(rows)
                bad[1].update(changed)
                self.assertFalse(Handoff.outcome(bad,p)["advance"])
            self.assertFalse(Handoff.outcome(rows[:-1],p)["advance"])

    def test_fine(self):
        for n in (8192,32704):
            study = L["Study"](self.ctx,Fine)
            p = study.plan("d"*64,n,"screen")
            rows=[]
            for cmd,arm in zip(p["commands"],p["arms"],strict=True):
                event,refs,extra = BV["sample"](n,"agent_a","prefill","deadline",arm,p["controls"])
                mock = ["interactive","p","deadline",str(event["value"])]
                info = Fine.verify(self.ctx,p,event,extra,mock,arm,10**9)
                self.assertTrue(info["on_time_service"])
                self.assertEqual(info["extra_pickup"],arm=="fine")
                t = 10 if arm=="fine" else 25
                rows.append(dict(info,command=cmd,arm=arm,value=int(cmd[3]),sampled_peak_bytes=11*G,
                    queue_ns=t*10**6,intended_ns=(t+200)*10**6,sampled_below_12_gib=True,
                    missed_polls=0,swapouts=0,finish_ns=55*10**9,first_ns=50*10**9,hit_ns=4*10**9))
            self.assertTrue(Fine.outcome(rows,p)["advance"])
            self.assertFalse(Fine.outcome(rows[:4],p)["advance"])
            for bad in (dict(missed_polls=1),dict(first_ns=900*10**9),dict(hit_ns=90*10**9),
                        dict(intended_ns=10**9),dict(queue_ns=10**9),dict(on_time_service=False)):
                sample=deepcopy(rows)
                sample[1].update(bad)
                self.assertFalse(Fine.outcome(sample,p)["advance"])
            self.assertFalse(Fine.outcome([dict(r,extra_pickup=False) for r in rows],p)["advance"])

    def test_warm(self):
        for n in (8192,32704):
            study = L["Study"](self.ctx,Warm)
            p = study.plan("c"*64,n,"screen")
            for ring in ("one","two"):
                event,refs,extra = WV["fixture"](n,"agent_a","decode","token",ring,p["controls"])
                cmd = ["interactive","p","decode","4"]
                info = Warm.verify(self.ctx,p,event,extra,cmd,ring,1<<30)
                self.assertTrue(info["native_resumed"] and info["on_time_service"])
                self.assertEqual(info["warmup_ids"],7)
                for other in ("one","two"):
                    if other!=ring:
                        with self.assertRaises(ValueError):
                            Warm.verify(self.ctx,p,event,extra,cmd,other,1<<30)
                with self.assertRaises(ValueError):
                    Warm.verify(self.ctx,p,event,extra,cmd,ring,1)
            rows,p = fake(Warm,n)
            self.assertTrue(Warm.outcome(rows,p)["use_one_for_generation"])
            self.assertNotIn("use_one_for_generation",Warm.outcome(rows[:-1],p))
            for bad in (dict(missed_polls=1),dict(on_time_service=False),dict(finish_ns=110*10**9)):
                broken = deepcopy(rows)
                broken[5].update(bad)
                self.assertFalse(Warm.outcome(broken,p)["use_one_for_generation"])
            for row in rows:
                if row["arm"]=="one":
                    row["intended_ns"] += 35*10**6
            self.assertFalse(Warm.outcome(rows,p)["use_one_for_generation"])


if __name__=="__main__":
    TOKENIZER = Path(sys.argv.pop(1))
    unittest.main()
