"""Only the public sealed screen and in-memory clock mutations. No hardware runner imports."""
from argparse import Namespace
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import FunctionType, SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"study.py"))
R = S["R"]


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = R["parent"]()
        cls.c = cls.base["c"]
        cls.plan = R["make_plan"](cls.base,cls.base["rows"][-1]["ended_ns"]+1)
        cls.pin = cls.c["digest"](cls.c["encode"](cls.plan))
        cls.synthetic = []
        start = cls.plan["registered_ns"]
        for i,old in enumerate(R["ORDER"]):
            r = deepcopy(cls.base["rows"][old])
            delta = start+10**9-r["started_ns"]
            r.update(index=i,pin=cls.pin,started_ns=r["started_ns"]+delta,ended_ns=r["ended_ns"]+delta)
            r["trace"]["command"] = list(cls.plan["commands"][i])
            r["trace"]["samples"][0]["seconds"] += (i+1)/1e6
            for e in r["events"]:
                e["run"] = r["trace"]["command"][1]
                e["token_times_ns"][1] += 10000+i
            r["load"] = dict(cpu_idle_pct=[0,100],gpu_busy_pct=15)
            r["vm"] = [dict(power="AC Power",occupied_bytes=25<<30,file_backed_bytes=10<<30,
                            anon_wired_compressor_bytes=15<<30,swapins_pages=10,swapouts_pages=r["swap_before"])
                       for _ in range(len(r["trace"]["samples"])+2)]
            cls.synthetic.append(r)
            start = r["ended_ns"]

    def audit(self,rows):
        return R["audit"](self.base,self.plan,self.pin,rows)

    def test_denominator_timing_and_failure_kept(self):
        r = self.audit(self.synthetic)
        self.assertEqual((r["matched_ids"],r["matched_active_states"],r["correct_stops"],r["tasks"]),(224,12,8,12))
        self.assertFalse(r["quality_per_triplet"]["agent_a"]["exact"])
        self.assertFalse(r["original"]["completion_guard"])
        self.assertFalse(r["release_eligible"])
        self.assertFalse(r["comparison"]["both_orders_within_10pct"])
        self.assertEqual([run["arm"] for run in r["runs"]],["10","11","11","10"])
        self.assertEqual(r["original"]["comparison"]["delta_ns"],21_128_653_375)
        self.assertEqual(r["original"]["comparison"]["delta_components_ns"]["u_start_to_first"],16_012_089_583)
        self.assertEqual(r["comparison"]["delta_spread_ns"],0)
        self.assertTrue(r["comparison"]["both_orders_chat_earlier"])
        self.assertAlmostEqual(sum(r["comparison"]["covariance_with_finish_s2"].values()),
                               r["comparison"]["finish_sample_variance_s2"])
        self.assertAlmostEqual(r["comparison"]["finish_sample_variance_s2"],21.128653375**2/3)
        for run in r["runs"]:
            self.assertEqual(sum(run["pieces_ns"].values()),run["finish_ns"])
            self.assertEqual(run["tasks_ns"]["chat_short"]["arrival"],250_000_000)
            windows = run["memory_by_poll_completion"]
            self.assertEqual(sum(w["samples"] for w in windows.values()),run["polls"])
            self.assertEqual(max(w["peak_bytes"] for w in windows.values()),run["sampled_peak_bytes"])
            self.assertEqual(run["final_slots"],["1","2"])
            self.assertEqual(run["retained_slots_after_reset"],["2"] if run["arm"]=="11" else [])
        self.assertIsNone(self.audit(self.synthetic[:3])["comparison"])

    def test_receipts(self):
        for path,value in [
            (("pin",),"a"*64),(("trace","binary_sha256"),"f"*64),(("index",),3),
            (("events",0,"arrival_ns"),1),(("events",2,"arrival_ns"),250000000),
            (("events",1,"prompt_sha256"),"1"*64),(("events",1,"owner_denied"),False),
            (("events",1,"active_tokens"),32730),(("events",1,"cache_sha256"),"a"*64),
            (("events",1,"reuse_enabled"),True),(("events",0,"reused"),30660),
            (("events",0,"ids",0),19),(("events",2,"ids",6),151643),
            (("events",2,"visible_ns"),None),(("events",0,"deferral","callbacks"),1),
            (("events",0,"deferral","retained"),{}),(("events",0,"final","1","active_tokens"),0),
            (("events",1,"admission","held"),0),(("events",0,"resume_ns"),None),
            (("events",0,"layer_events_ns"),[]),(("events",2,"service"),"fifo"),
            (("ack_ns",),1),(("events",1,"peak_mlx_bytes"),12<<30),
            (("load","gpu_busy_pct"),16),(("vm",1,"power"),"Battery Power"),
            (("vm",2,"swapouts_pages"),0),(("trace","missed"),[1.]),
            (("trace","samples",0,"rows","TOTAL","resident_bytes"),0)
        ]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                row = deepcopy(self.synthetic[1])
                where = row
                for key in path[:-1]:
                    where = where[key]
                where[path[-1]] = value
                self.audit([self.synthetic[0],row])

    def test_release_all_copies_and_late_visibility(self):
        for which in range(4):
            row = deepcopy(self.synthetic[1])
            for e in row["events"]:
                if which == 0:
                    e["deferral"]["retained"] = {}
                elif which == 1:
                    e["deferral"]["admission"]["required"] -= 1
                elif which == 2:
                    e["final"]["0"] = e["deferral"]["before"]["0"]
                else:
                    e["visible_ns"] = e["token_times_ns"][2]
            with self.assertRaises(ValueError):
                self.audit([self.synthetic[0],row])

    def test_coverage_and_stale(self):
        for which in range(4):
            row = deepcopy(self.synthetic[0])
            if which==0:
                row["trace"]["samples"] = self.base["rows"][16]["trace"]["samples"]
            elif which==1:
                row["trace"]["samples"].pop(0)
                row["trace"]["attempted"] -= 1
                row["vm"].pop(1)
            elif which==2:
                row["events"][0]["token_times_ns"] = self.base["rows"][16]["events"][0]["token_times_ns"]
            else:
                row["started_ns"] = self.plan["registered_ns"]
            with self.assertRaises(ValueError):
                self.audit([row])

    def test_interval_pressure(self):
        rows = deepcopy(self.synthetic)
        for x in rows[-1]["vm"]:
            x["swapouts_pages"] += 10
        rows[-1]["swap_before"] += 10
        rows[-1]["swap_after"] += 10
        r = self.audit(rows)
        self.assertEqual(r["comparison_hold"],"interprocess swapouts")
        self.assertIsNone(r["comparison"])
        self.assertEqual(r["interprocess_swapouts_pages"],10)

    def save(self,root,count):
        root.mkdir()
        S["write"](root/"plan.json",self.c["encode"](self.plan))
        previous = self.pin
        for i,row in enumerate(self.synthetic[:count]):
            marker = S["link"](self.plan,self.pin,i,previous)
            S["write"](root/f"{i:02}.started",self.c["encode"](marker))
            raw = self.c["encode"](row)
            S["write"](root/f"{i:02}.json",raw)
            previous = self.c["digest"](raw)
        return previous

    def test_partial_seal_stale_stamp_and_spent_slot(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            root,out = Path(tmp)/"run",Path(tmp)/"sealed"
            previous = self.save(root,1)
            with self.assertRaises(ValueError):
                S["seal"](self.base,root,self.pin,out)
            marker = S["link"](self.plan,self.pin,1,previous)
            S["write"](root/"01.started",self.c["encode"](marker))
            with self.assertRaises(ValueError):
                S["step"](self.base,Namespace(root=root,index=1,pin=self.pin))
            r = S["seal"](self.base,root,self.pin,out)
            self.assertFalse(r["complete"])
            self.assertEqual(r["failure"],dict(index=1,reason="interrupted"))
            self.assertEqual(r,S["replay"](out,self.pin,r["stamp"]))
            with self.assertRaises(ValueError):
                S["replay"](out,self.pin,"a"*64)
            (out/"00.json").unlink()
            with self.assertRaises(ValueError):
                S["replay"](out,self.pin,r["stamp"])

    def test_complete_and_modified_chain(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            root,out = Path(tmp)/"run",Path(tmp)/"sealed"
            self.save(root,4)
            r = S["seal"](self.base,root,self.pin,out)
            self.assertEqual(r,S["replay"](out,self.pin,r["stamp"]))
            marker = S["link"](self.plan,self.pin,2,self.pin)
            (root/"02.started").write_bytes(self.c["encode"](marker))
            with self.assertRaises(ValueError):
                S["collect"](self.base,root,self.pin)

    def test_terminal_failure_and_no_retry(self):
        def blocked(*args):
            raise ValueError("swap protection")
        real = S["step"]
        send = FunctionType(real.__code__,dict(real.__globals__,
                            attest=lambda *_:(self.c,None),capture=blocked))
        with TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)/"run"
            self.save(root,0)
            args = Namespace(root=root,index=0,pin=self.pin)
            with self.assertRaises(SystemExit):
                send(self.base,args)
            with self.assertRaises(ValueError):
                send(self.base,args)
            report = S["seal"](self.base,root,self.pin,Path(tmp)/"data")
            self.assertEqual(report["failure"],dict(index=0,reason="swap protection"))
            self.assertEqual(report["pending"],[1,2,3])
            self.assertFalse(report["complete"])

    def test_real_collector_binding_without_process(self):
        from contextlib import nullcontext
        sample = deepcopy(self.synthetic[0]["trace"]["samples"][0])
        dummy = SimpleNamespace(power=lambda:"AC Power",platform=lambda:self.plan["device"],
            observe=lambda *_:sample, estimate=lambda _:dict(estimated_resident_bytes=1),
            capacity={"compare":{"pre_run_load":lambda:self.synthetic[0]["load"]},
                      "sample":lambda *_:dict(self.synthetic[0]["vm"][0],seconds=.1)})
        ctx = (dict(chat=dict(load_driver=lambda:dummy)),)
        def fake_receive(_child,trace,start,driver,swaps):
            self.assertEqual(driver.system_swaps(),swaps)
            trace["attempted"] += 1
            trace["samples"].append(driver.observe(None,start))
            return 1,[]
        def fake_open(command,**kw):
            self.assertEqual(command[2:],["32704",*self.plan["commands"][0]])
            env = kw["env"]
            self.assertEqual(env["OS_REQUIRE_POWER"],"1")
            self.assertEqual(env["OS_PROJECT_COMBINED_ACK"],"1")
            self.assertNotIn("OS_PROBE_TIMING_ONLY",env)
            self.assertNotIn("OS_RESEARCH_ARCHIVE",env)
            return nullcontext(SimpleNamespace(poll=lambda:0))
        fn = self.c["capture"]
        live = {"capture":FunctionType(fn.__code__,dict(fn.__globals__,receive=fake_receive))}
        wrapper = S["capture"]
        mock = SimpleNamespace(Popen=fake_open,PIPE=None,SubprocessError=Exception)
        invoke = FunctionType(wrapper.__code__,dict(wrapper.__globals__,subprocess=mock))
        with TemporaryDirectory(dir=HERE) as tmp:
            args = Namespace(index=0,root=Path(tmp)/"run",binary=HERE/"none",fixtures=HERE,model=HERE,pin=self.pin)
            out = invoke(self.base,live,ctx,args,self.plan)
            self.assertEqual(out["vm"][0]["swapouts_pages"],out["swap_before"])
            self.assertEqual(len(out["vm"]),3)
            sample["seconds"] = 1.6
            with self.assertRaisesRegex(RuntimeError,"sample gap"):
                invoke(self.base,live,ctx,args,self.plan)
            sample["rows"]["TOTAL"]["wired_bytes"] = 12<<30
            with self.assertRaisesRegex(RuntimeError,"residency"):
                invoke(self.base,live,ctx,args,self.plan)
            dummy.power = lambda:"Battery Power"
            with self.assertRaises(ValueError):
                invoke(self.base,live,ctx,args,self.plan)


if __name__ == "__main__":
    unittest.main()
