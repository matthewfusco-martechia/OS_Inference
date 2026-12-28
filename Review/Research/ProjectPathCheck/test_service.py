"""CPU-only checks with pinned natural controls, invented clocks and memory."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest


HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"service.py"))
Service, L, ARMS = (S[k] for k in ("Service","L","ARMS"))
fixture = runpy.run_path(str(L["LIVE"]/"check_warm_test.py"))["fixture"]
references = runpy.run_path(str(L["LIVE"]/"check_interactive.py"))["references"]
classic = runpy.run_path(str(L["ROOT"]/"scripts/project/support.py"))
CTX = [dict(classic=classic)]


def example(n, arm, route="agent_a", phase="prefill"):
    refs = references(L["ROOT"]/"docs/prefill/project-cycle/evidence"/f"stop-{n}", n)
    trigger = "direct" if route=="alone" else "deadline"
    event, _, warm = fixture(n,route,phase,trigger,"two",deepcopy(refs))
    c = event["chat"]
    t = c["begin_ns"]
    stock = arm==ARMS[0]
    service = dict(slot=2,forward_rows=128 if n==8192 else 160,pitch=512,
        eval_counts=[1,240] if stock else [241],admitted_ns=t+1,tail_ns=t+2,
        prepared_ns=t+3,graph_ns=t+4,eval_start_ns=[t+5,t+15] if stock else [t+5],
        eval_end_ns=[t+10,t+25] if stock else [t+15],item_ns=t+(12 if stock else 17),
        buffers_ns=t+30,native_ns=t+31,drained_ns=c["callback_times_ns"][-1]+1,
        mlx_before_bytes=[1000,0,7000],mlx_after_bytes=[1100,0,8200])
    p = dict(n=n,controls=refs,scores={name:dict(visible=True,exact=n==8192 or name!="agent_a")
                                      for name in ("agent_a","agent_b","chat_short")})
    command = ["interactive",event["run"],event["mode"],str(event["value"])]
    return CTX,p,event,dict(warm,arm=arm,service=service),command,arm,warm["after"]["at_ns"]+1


def comparison(n=8192, gain=20_000_000):
    rows = []
    for cmd,arm in zip(*Service.schedule(n,"screen"),strict=True):
        idle = cmd[2]=="alone"
        work = 180_000_000 + (gain if not idle and arm=="conventional" else 0)
        queue = 0 if idle else 10_000_000
        rows.append(dict(command=cmd,arm=arm,mode=cmd[2],value=int(cmd[3]),
            private_ns=work,private_stages_ns=dict(eval=work),queue_ns=queue,
            submit_ns=work+queue,intended_ns=work+queue,overshoot_ns=0,finish_ns=500_000_000,
            sampled_peak_bytes=5000,peak_mlx_bytes=7000,lifetime_rss_bytes=8000,
            lifetime_footprint_bytes=6000,missed_polls=0,swapouts=0,sampled_below_12_gib=True,
            ticket_correct=True,all_visible=True,on_time_service=not idle,tokens=7 if idle else 63,
            jobs=1 if idle else 3,exact=1 if idle else (2 if n==32704 else 3)))
    return rows,dict(n=n,profile="screen")


class TestService(unittest.TestCase):
    def test_balance_and_scope(self):
        self.assertEqual(Service.files()["warm"]["policy"],S["WARM"])
        for n in (8192,32704):
            jobs, arms = Service.schedule(n,"screen")
            self.assertEqual(len(set(x[1] for x in jobs)),16)
            for b, deadline in enumerate((250,1250,1250,250)):
                block = slice(b*4,b*4+4)
                self.assertEqual(arms[block],list(ARMS if b<2 else ARMS[::-1])*2)
                self.assertEqual([int(x[3]) for x in jobs[block]],
                                 [0,0,deadline,deadline] if b%2==0 else [deadline,deadline,0,0])
        for arm in ARMS:
            self.assertEqual(Service.options(arm),dict(OS_PROJECT_WARM="1",
                OS_PROJECT_WARM_RING="two",OS_PROJECT_SERVICE=arm))
        with self.assertRaises(ValueError):
            Service.options("automatic")
        with self.assertRaises(ValueError):
            Service.schedule(8192,"generation")

    def test_natural_and_active_controls(self):
        for n in (8192,32704):
            for arm in ARMS:
                for route,phase in (("alone","alone"),("agent_a","prefill"),("agent_a","prompt_ready")):
                    row = Service.verify(*example(n,arm,route,phase))
                    self.assertEqual(row["on_time_service"],phase=="prefill")
                    self.assertEqual(row["private_ns"],sum(row["private_stages_ns"].values()))
                    self.assertEqual(row["private_ns"]+row["queue_ns"],row["submit_ns"])
                    self.assertEqual(row["eval_wait_ns"],[5,10] if arm=="conventional" else [10])
                    if route=="agent_a":
                        self.assertEqual(row["task_exact"]["agent_a"],n==8192)

    def test_reject_bad_clocks_counts_and_geometry(self):
        for key,value in dict(slot=0,forward_rows=127,pitch=1024,eval_counts=[1,240],
                graph_ns=True,eval_start_ns=[1,2],eval_end_ns=[0],item_ns=10**12,
                buffers_ns=1,native_ns=1,drained_ns=1,mlx_before_bytes=[1000,-1,1400],
                mlx_after_bytes=[1000,0,6500],unknown=0).items():
            args = example(8192,"coalesced")
            args[3]["service"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                Service.verify(*args)
        args = example(8192,"conventional")
        s = args[3]["service"]
        s["item_ns"] = s["eval_start_ns"][1]+1
        with self.assertRaises(ValueError):
            Service.verify(*args)

    def test_reject_foreign_or_retained_state(self):
        for path,value in [("owner_denied",False),("chat.reused",1),("chat.admission.paused",0),
                           ("agent_a.cache_sha256","e"*64),("final.1.active_tokens",1),
                           ("chat.ids",[]),("marker.arm","coalesced"),("marker.ring","one"),
                           ("marker.preload.retained_bytes",512),("marker.decoders",[])]:
            args = example(32704,"conventional")
            obj = dict(args[2],marker=args[3])
            *parents,leaf = path.split(".")
            for key in parents:
                obj = obj[key]
            obj[leaf] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                Service.verify(*args[:2],{k:v for k,v in obj.items() if k!="marker"},*args[3:])
        with self.assertRaises(ValueError):
            Service.verify(*example(8192,"conventional")[:-1],1)

    def test_thresholds_are_separate(self):
        for n,gain,expected in ((8192,20_000_000,True),(8192,19_999_999,False),
                                (32704,1,True),(32704,0,False)):
            result = Service.outcome(*comparison(n,gain))
            self.assertEqual(result["advance"],expected)
            self.assertEqual(result["mean_service_excess_saved_ms"],gain/1e6)
            self.assertFalse(result["paired_p95_established"] or result["release_qualified"])

    def test_no_regressions_or_missing_observations(self):
        for i in (1,3):
            for field in (*S["MEMORY"],"submit_ns","intended_ns" if i==3 else "private_ns",
                          "missed_polls","swapouts","on_time_service" if i==3 else "ticket_correct"):
                rows,p = comparison()
                rows[i][field] = False if type(rows[i][field]) is bool else 10**10
                with self.subTest(index=i,field=field):
                    self.assertFalse(Service.outcome(rows,p)["advance"])
        rows,p = comparison()
        self.assertFalse(Service.outcome(rows[:-1],p)["advance"])
        rows[1],rows[0] = rows[0],rows[1]
        with self.assertRaises(ValueError):
            Service.outcome(rows,p)


if __name__=="__main__":
    unittest.main()
