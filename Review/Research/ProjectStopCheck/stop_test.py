"""CPU-only fixtures. A fake child supplies all absolute clocks to the collector."""
from argparse import ArgumentParser
from copy import deepcopy
import os
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


api = runpy.run_path(str(Path(__file__).with_name("stop.py")))
P,H = api["P"],api["H"]
encode,digest = api["encode"],api["digest"]
A,B,T = api["NAMES"]
MS,MIB = 10**6,1<<20


def sample(value,when):
    def counts(n):
        return dict(dirty_bytes=n,swapped_or_compressed_bytes=0,clean_bytes=0,reclaimable_bytes=0,
                    resident_bytes=n,wired_bytes=n)
    return dict(seconds=when,rows={"TOTAL":counts(value),"mapped file":counts(2000*MIB)})


def trial(plan,pin,index,override):
    n = plan["n"]
    data = api["cases"](ctx,n)
    route,label,*order = plan["commands"][index]
    early,loaded,forced = index in (7,8),index>=6,index<3
    times = {A:(100,680,780,790),B:(800,940,1200 if early else 1000,1210 if early else 1010),
             T:(400,430,460,470) if early else (1050,1080,1100,1110)}
    clock = 100*MS
    events,final = [],{}
    for seq,name in enumerate(order):
        slot = (A,B,T).index(name)
        c = data[name]
        text = " ".join(c["expected"])
        ids = ctx[1].encode(text,add_special_tokens=False).ids+[151643 if name==T else 151645]
        ids = override.get(name,ids)
        if forced:
            ids = ids+[151645]*(64-len(ids))
        h = digest(encode([c["sha256"],ids]))
        active = c["length"]+len(ids)-1
        final[str(slot)] = dict(cache_sha256=h,active_tokens=active)
        start,first,last,end = [v*MS for v in (times[name] if loaded else (100,500,600,610))]
        visible = first+MS
        if ids[0] in (151645,151643):
            visible = None
        if len(ids)==1:
            last = first
        alloc,retained = api["ledger"](data,route,name)
        events.append(dict(schema=1,route=route,run=label,size=n,sequence=seq,case=name,slot=slot,
            length=c["length"],prompt_sha256=c["sha256"],forced=forced,ids=ids,
            reuse_enabled=loaded and name!=T,reused=c["project_tokens"] if loaded and name==B else 0,
            active_tokens=active,cache_sha256=h,allocated_bytes=retained,admission=alloc,
            peak_mlx_bytes=7500*MIB+end,owner_denied=True,
            boundary_rows=data[A]["width"] if early and name==T else 0,clock_ns=clock,
            arrival_ns=clock+(250*MS if loaded and name==T else 0),start_ns=start,begin_ns=start+MS,
            first_ns=first,visible_ns=visible,last_ns=last,end_ns=end,final_audit_ns=50*MS))
    agents = [e for e in events if e["case"]!=T]
    for e in events:
        e.update(final=deepcopy(final),done_ns=max(x["end_ns"] for x in events),
                 agents_last_ns=max((x["last_ns"] for x in agents),default=None),
                 agents_end_ns=max((x["end_ns"] for x in agents),default=None))
    peak = (11000+index)*MIB
    trace = dict(command=plan["commands"][index],binary_sha256=plan["binary_sha256"],
                 power_start="AC Power",power_end="AC Power",swapouts=0,elapsed_s=2.,wall_s=2.,
                 samples=[sample(peak,.8),sample(peak-1,1.6)],missed=[],attempted=2,sampled_peak_bytes=peak)
    return dict(pin=pin,index=index,trace=trace,events=events,started_ns=(1+4*index)*10**9,
                ended_ns=(3+4*index)*10**9,elapsed_ns=2*10**9,swap_before=42,swap_after=42)


def fixture(n=32704,override=None):
    plan = api["make_plan"](ctx,n,"a"*64)
    pin = digest(encode(plan))
    return plan,pin,[trial(plan,pin,i,override or {}) for i in range(10)]


def analyze(args):
    return api["analyze"](ctx,*args)


class Stop(unittest.TestCase):
    def test_contract(self):
        for n in (8192,32704):
            study = fixture(n)
            out = analyze(study)
            self.assertTrue(out["provisional_screen_passed"])
            self.assertFalse(out["release_qualified"])
            self.assertEqual(out["fresh_quality"],dict(requests=3,exact=3,fields=9,correct=9))
            self.assertEqual(out["loaded_matched_ids"],4*out["controls"]["natural_ids"])
            self.assertEqual(out["loaded_matched_caches"],12)
            self.assertEqual(out["runs"][6]["tasks"][T]["visible_ns"],731*MS)
            self.assertEqual(out["runs"][7]["tasks"][T]["visible_ns"],81*MS)
            self.assertEqual(out["runs"][7]["final_audit_ns"],50*MS)
            self.assertEqual(out["runs"][7]["tasks"][T]["allocated_bytes"]/MIB,22.5)
            self.assertEqual(out["runs"][7]["tasks"][A]["allocated_bytes"]/MIB,405 if n==8192 else 1485)
            self.assertEqual(out["runs"][7]["tasks"][B]["required_bytes"]/MIB,630 if n==8192 else 1710)
            self.assertEqual(out["runs"][6]["tasks"][B]["required_bytes"]/MIB,607.5 if n==8192 else 1687.5)
            self.assertEqual(study[2][7]["events"][2]["admission"]["paused"]/MIB,382.5 if n==8192 else 1462.5)
            self.assertEqual([x["completion_ratio"] for x in out["pairs"]],[1.1,1.1])

    def test_stops(self):
        for code in (151643,151645):
            out = analyze(fixture(8192,{T:[code]}))
            self.assertEqual(out["controls"]["natural_counts"][T],1)
            self.assertFalse(out["provisional_screen_passed"])
        out = analyze(fixture(8192,{B:[20]*64}))
        self.assertEqual(out["controls"]["natural_counts"][B],64)
        self.assertIsNone(out["runs"][4]["tasks"][B]["stop_id"])
        self.assertEqual(out["fresh_quality"]["exact"],2)
        for job,change in ((0,lambda ids:ids[:-1]),(3,lambda ids:ids[:-1]),
                           (4,lambda ids:ids+[15]),(7,lambda ids:ids[:-1]+[151643])):
            args = fixture()
            event = args[2][job]["events"][0]
            event["ids"] = change(event["ids"])
            with self.assertRaises(ValueError):
                analyze(args)
        args = fixture()
        args[2][0]["events"][0]["ids"][-6:] = ctx[1].encode("275943",add_special_tokens=False).ids
        with self.assertRaisesRegex(ValueError,"foreign"):
            analyze(args)

    def test_exact_prefix_and_cache(self):
        args = fixture()
        for index in (3,4,5,6,7,8,9):
            bad = deepcopy(args)
            bad[2][index]["events"][0]["ids"][0] = 15
            with self.assertRaises(ValueError):
                analyze(bad)
        for patch_row in (dict(cache_sha256="b"*64),dict(active_tokens=1234),dict(allocated_bytes=1),
                          dict(owner_denied=False),dict(final={}),dict(forced=True),dict(reused=1),
                          dict(extra="not registered")):
            bad = deepcopy(args)
            bad[2][7]["events"][2].update(patch_row)
            with self.assertRaises(ValueError):
                analyze(bad)
        args[2][8]["events"][0]["final"]["2"]["cache_sha256"] = "a"*64
        with self.assertRaises(ValueError):
            analyze(args)

    def test_clock_and_admission(self):
        current = fixture()
        for i,j,key,value in ((6,2,"start_ns",900*MS),(7,2,"start_ns",349*MS),(7,2,"boundary_rows",4088),
                              (7,2,"end_ns",690*MS),(7,0,"begin_ns",355*MS),(6,1,"start_ns",775*MS),
                              (8,2,"arrival_ns",250*MS),(8,1,"done_ns",1100*MS),(9,0,"clock_ns",0),
                              (9,0,"agents_last_ns",5),(9,1,"final_audit_ns",0),(7,1,"peak_mlx_bytes",1)):
            bad = deepcopy(current)
            bad[2][i]["events"][j][key] = value
            with self.subTest(index=i,key=key),self.assertRaises(ValueError):
                analyze(bad)
        for key in ("required","held","paused","candidate","tail","limit","shared_rows"):
            bad = deepcopy(current)
            bad[2][7]["events"][2]["admission"][key] += 1
            with self.assertRaises(ValueError):
                analyze(bad)

    def test_paired_gates_and_power(self):
        for i in (7,8):
            args = fixture()
            rows = args[2][i]["events"]
            rows[1]["last_ns"] += 1
            for r in rows:
                r["agents_last_ns"] += 1
            self.assertFalse(analyze(args)["provisional_screen_passed"])
        # Equal visible time fails even if the other direction wins.
        left,right = analyze(fixture())["runs"][6:8]
        right["tasks"][T]["visible_ns"] = left["tasks"][T]["visible_ns"]
        self.assertFalse(api["pair"]([left,right],0,1)["earlier"])
        args = fixture()
        args[2][7]["trace"].update(samples=[sample(12<<30,.8)],attempted=2,
                                   missed=[1.75],sampled_peak_bytes=12<<30)
        out = analyze(args)
        self.assertFalse(out["provisional_screen_passed"])
        self.assertTrue(out["policies"]["fifo"]["eligible"])
        self.assertEqual(out["policies"]["yield"]["memory"]["possible_exit_polls"],1)
        args[2][7]["trace"].update(samples=[sample(11000*MIB,.8)],sampled_peak_bytes=11000*MIB)
        self.assertFalse(analyze(args)["provisional_screen_passed"])
        for update in (dict(power_start="Battery Power"),dict(attempted=0),dict(wall_s=.999),dict(swaps=1)):
            bad = deepcopy(args)
            bad[2][5]["trace"].update(update)
            with self.assertRaises(ValueError):
                analyze(bad)
        args[2][5]["swap_after"] += 1
        with self.assertRaises(ValueError):
            analyze(args)

    def test_capture_normalizes_clocks(self):
        plan,pin,rows = fixture()
        trial = rows[7]
        origin = 12*10**9
        class Mock:
            pid = 1
            returncode = 0
            polls = 0
            def __init__(self,cmd,stdout,env,**kwargs):
                test.assertEqual(cmd[2:],["32704",*plan["commands"][7]])
                test.assertNotIn("OS_RESEARCH_ARCHIVE",env)
                for row in deepcopy(trial["events"]):
                    for k in ("clock_ns","arrival_ns","start_ns","begin_ns","first_ns","visible_ns","last_ns",
                              "end_ns","agents_last_ns","agents_end_ns","done_ns"):
                        row[k] += origin
                    stdout.write(encode(row))
            def __enter__(self):
                return self
            def __exit__(self,*args):
                pass
            def poll(self):
                self.polls += 1
                return None if self.polls<=2 else 0
            def wait(self,timeout):
                raise subprocess.TimeoutExpired("fixture",timeout)
        test = self
        samples = iter(trial["trace"]["samples"])
        driver = SimpleNamespace(power=lambda:"AC Power",platform=lambda:plan["device"],system_swaps=lambda:42,
            observe=lambda *_:next(samples),estimate=lambda v:dict(estimated_resident_bytes=v["rows"]["TOTAL"]["resident_bytes"]),
            verify=ctx[0]["classic"]["verify"])
        with TemporaryDirectory() as tmp,patch("subprocess.Popen",Mock), \
                patch("time.time_ns",side_effect=[trial["started_ns"],trial["ended_ns"]]), \
                patch("time.monotonic_ns",side_effect=[origin,origin+800*MS,origin+1600*MS,origin+2000*MS]):
            path = Path(tmp)
            opts = SimpleNamespace(root=path,binary=path,index=7,model=path,fixtures=path,pin=pin)
            self.assertEqual(P["capture"](driver,opts,plan),trial)

    def test_seal(self):
        plan,pin,records = fixture()
        with TemporaryDirectory() as tmp:
            root,archive = Path(tmp)/"trial",Path(tmp)/"safe"
            root.mkdir()
            (root/"plan.json").write_bytes(encode(plan))
            for i,row in enumerate(records):
                (root/f"{i:02}.started").write_text(pin+"\n")
                (root/f"{i:02}.stderr").write_text("local diagnostic only")
                (root/f"{i:02}.json").write_bytes(encode(row))
            stamp = api["seal"](root,archive,pin,ctx)
            self.assertEqual(api["replay"](archive,stamp,ctx),analyze((plan,pin,records)))
            self.assertFalse(list(archive.glob("*.stderr")))
            (archive/"verified.json").write_text("{}")
            with self.assertRaises(ValueError):
                api["replay"](archive,stamp,ctx)
            (root/"09.json").unlink()
            with self.assertRaises(ValueError):
                api["seal"](root,Path(tmp)/"partial",pin,ctx)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--repo",type=Path,default=api["ROOT"])
    parser.add_argument("--tokenizer",type=Path,required=True)
    args = parser.parse_args()
    ctx = api["context"](args.repo,args.tokenizer)
    unittest.main(argv=[__file__])
