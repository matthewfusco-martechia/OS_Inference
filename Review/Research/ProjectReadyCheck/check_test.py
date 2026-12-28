"""CPU-only replay tests. No hardware runner, weights or probe are needed."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


api = runpy.run_path(str(Path(__file__).with_name("check.py")))
a,encode,digest = (api[k] for k in ("A","encode","digest"))
MIB = 1<<20


def observation(ctx,plan,pin,i):
    n = plan["n"]
    cases = {c["name"]:c for c in ctx[2]["cases"] if c["size"]==n}
    tok = ctx[1]
    cmd = a["command"](n,i)
    events,slots,sizes,prefix = [],{},{},0
    for j,(action,name,reuse) in enumerate(a["expected"](n,i)):
        before,slot = slots.copy(),a["SLOT"][name]
        clock = 20_000_000+j*90_000_000
        c = cases[name] if action in ("serve","defer") else None
        ids,hashval,first,visible,last,alloc = [],None,None,None,None,None
        shared,active = 0,0
        if c:
            alloc,match = a["projection"](n,c,reuse,prefix,prefix+sum(sizes.values()))
            if action=="serve":
                # Use synthetic perfect answers in every arm, including a forced suffix.
                ids = tok.encode(" ".join(c["expected"]),add_special_tokens=False).ids
                ids += [151645]*(64-len(ids))
                hashval = digest(("test only "+c["sha256"]).encode())
                slots[str(slot)] = hashval
                shared,active = match,c["length"]+63
                prefix += alloc["candidate"]
                sizes[slot] = alloc["tail"]
                first,visible,last = clock+10,clock+20,clock+500
        elif action=="release_all":
            slots,sizes,prefix = {},{},0
        else:
            del slots[str(slot)],sizes[slot]
        row = dict(schema=1,route=cmd[0],run=cmd[1],size=n,sequence=j,action=action,case=name,slot=slot,
                   length=c["length"] if c else 0,prompt_sha256=c["sha256"] if c else None,
                   reuse_enabled=reuse,reused=shared,ids=ids,active_tokens=active,cache_sha256=hashval,
                   allocated_bytes=prefix+sum(sizes.values()),before=before,after=slots.copy(),admission=alloc,
                   start_ns=clock,first_ns=first,visible_ns=visible,last_ns=last,end_ns=clock+10_000_000+i,
                   peak_mlx_bytes=9000*MIB,owner_denied=True)
        events.append(row)
    def counters(size):
        return dict(dirty_bytes=size,swapped_or_compressed_bytes=0,clean_bytes=0,reclaimable_bytes=0,
                    resident_bytes=size,wired_bytes=size)
    peak = (11000+i)*MIB
    sample = dict(seconds=.8,rows={"TOTAL":counters(peak),"mapped file":counters(2000*MIB)})
    trace = dict(command=cmd,binary_sha256=plan["binary_sha256"],power_start="AC Power",power_end="AC Power",
                 samples=[sample],attempted=1,missed=[],swapouts=0,elapsed_s=1.,wall_s=1.,sampled_peak_bytes=peak)
    return dict(pin=pin,index=i,started_ns=(1+i*2)*10**9,ended_ns=(2+i*2)*10**9,elapsed_ns=10**9,
                swap_before=42,swap_after=42,events=events,trace=trace)


def fixture(n):
    plan = api["make_plan"](ctx[0],n,"1"*64,ctx[-1])
    pin = digest(encode(plan))
    return plan,pin,[observation(ctx,plan,pin,i) for i in range(8)]


class TestReady(unittest.TestCase):
    def test_runner_clock_conversion(self):
        # Supply a mock child with one timeout. Do not open a device or executable.
        plan,pin,records = fixture(32704)
        job = records[4]
        origin = 100*10**9
        class Child:
            pid = 1
            returncode = 0
            polls = 0
            def __init__(self,cmd,stdout,env,**kwargs):
                self_test.assertEqual(cmd[2:],["32704",*plan["commands"][4]])
                self_test.assertNotIn("OS_RESEARCH_ARCHIVE",env)
                for raw in job["events"]:
                    row = raw.copy()
                    for k in a["CLOCKS"]:
                        if row[k] is not None:
                            row[k] += origin
                    stdout.write(encode(row))
            def poll(self):
                self.polls += 1
                return None if self.polls==1 else 0
            def wait(self,timeout):
                raise subprocess.TimeoutExpired("test",timeout)
            def __enter__(self):
                return self
            def __exit__(self,*args):
                pass
        self_test = self
        driver = SimpleNamespace(power=lambda:"AC Power",platform=lambda:plan["device"],system_swaps=lambda:42,
            observe=lambda *_:job["trace"]["samples"][0],
            estimate=lambda _:dict(estimated_resident_bytes=job["trace"]["sampled_peak_bytes"]),
            verify=ctx[0]["classic"]["verify"])
        with TemporaryDirectory() as work, patch("subprocess.Popen",Child), \
                patch("time.time_ns",side_effect=[job["started_ns"],job["ended_ns"]]), \
                patch("time.monotonic_ns",side_effect=[origin,origin+800_000_000,origin+10**9]):
            root = Path(work)
            options = SimpleNamespace(index=4,binary=root,model=root,fixtures=root,root=root,pin=pin)
            self.assertEqual(api["capture"](driver,options,plan),job)

    def test_expected(self):
        for n in (8192,32704):
            plan,pin,records = fixture(n)
            summary = api["analyze"](ctx,plan,pin,records)
            self.assertEqual(summary["quality_on_four_fresh_cases"],dict(cases=4,strict=4,fields=13,correct=13))
            self.assertEqual(summary["matched_ids"],1024)
            self.assertEqual(sum(p["deferrals"] for p in summary["runs"]),4 if n==32704 else 0)
            fifo,bypass = records[4]["events"],records[5]["events"]
            self.assertEqual(fifo[1]["admission"]["required"],(405 if n==8192 else 1485)*MIB)
            self.assertEqual(fifo[2]["admission"]["required"],(900 if n==8192 else 3060)*MIB)
            self.assertEqual(bypass[3]["admission"]["required"],(1012.5 if n==8192 else 1710)*MIB)
            self.assertEqual(bypass[3]["reused"],a["CAP"][n])
            for pair in summary["pairs"]:
                self.assertEqual(pair["fifo_minus_bypass"]["processed"],30660 if n==32704 else 0)
            if n==32704:
                self.assertEqual(fifo[-1]["admission"]["required"],1575*MIB)
                self.assertEqual(fifo[-1]["reused"],0)
                self.assertEqual(bypass[-1]["after"],{})

    def test_refusal_replacement_and_release(self):
        plan,pin,records = fixture(32704)
        for job,index,edit in ((4,2,dict(action="serve")), (4,2,dict(after={})), (4,2,dict(ids=[5])),
                               (4,2,dict(owner_denied=False)), (5,3,dict(reused=0)), (5,3,dict(before={})),
                               (5,4,dict(after={"2":"a"*64})), (5,5,dict(reuse_enabled=True)),
                               (5,6,dict(allocated_bytes=512*46080)), (7,6,dict(slot=1)),
                               (6,1,dict(visible_ns=None)), (6,1,dict(owner_denied=1)),
                               (7,1,dict(hidden="private")), (7,1,dict(active_tokens=0)),
                               (5,3,dict(cache_sha256="a"*64))):
            bad = deepcopy(records)
            bad[job]["events"][index].update(edit)
            with self.subTest(job=job,index=index,edit=edit),self.assertRaises(ValueError):
                api["analyze"](ctx,plan,pin,bad)
        bad = deepcopy(records)
        bad[4]["events"][2]["admission"]["required"] -= 1
        with self.assertRaises(ValueError):
            api["analyze"](ctx,plan,pin,bad)
        records[5]["events"].pop(2)
        with self.assertRaises(ValueError):
            api["analyze"](ctx,plan,pin,records)

    def test_forced_suffix_and_foreign_ticket(self):
        plan,pin,records = fixture(8192)
        records[7]["events"][-1]["ids"][-1] = 1
        with self.assertRaisesRegex(ValueError,"fresh IDs"):
            api["analyze"](ctx,plan,pin,records)
        ids = records[0]["events"][0]["ids"]
        ids[-6:] = ctx[1].encode("275943",add_special_tokens=False).ids
        with self.assertRaisesRegex(ValueError,"foreign"):
            api["analyze"](ctx,plan,pin,records)

    def test_power_clocks_and_memory(self):
        plan,pin,records = fixture(8192)
        for update in (dict(swap_after=45),dict(started_ns=1),dict(index=3),dict(pin="a"*64)):
            bad = deepcopy(records)
            bad[1].update(update)
            with self.assertRaises(ValueError):
                api["analyze"](ctx,plan,pin,bad)
        for update in (dict(power_start="Battery Power"),dict(attempted=0),dict(wall_s=.999),dict(samples=[]),
                       dict(binary_sha256="b"*64),dict(sampled_peak_bytes=1),dict(missed=[.9])):
            bad = deepcopy(records)
            bad[4]["trace"].update(update)
            with self.assertRaises(ValueError):
                api["analyze"](ctx,plan,pin,bad)
        bad = deepcopy(records)
        bad[4]["trace"]["samples"][0]["rows"]["TOTAL"]["resident_bytes"] += 1
        with self.assertRaises(ValueError):
            api["analyze"](ctx,plan,pin,bad)
        records[5]["events"][1]["start_ns"] = 1
        with self.assertRaises(ValueError):
            api["analyze"](ctx,plan,pin,records)
        plan,pin,records = fixture(8192)
        trace = records[6]["trace"]
        trace["sampled_peak_bytes"] = 12<<30
        trace["samples"][0]["rows"]["TOTAL"].update(dirty_bytes=12<<30,resident_bytes=12<<30)
        self.assertFalse(api["analyze"](ctx,plan,pin,records)["sampled_memory_gate"])

    def test_package(self):
        with TemporaryDirectory() as path:
            root = Path(path)/"private"
            out = Path(path)/"archive"
            root.mkdir()
            plan,pin,records = fixture(32704)
            (root/"plan.json").write_bytes(encode(plan))
            for i,r in enumerate(records):
                (root/f"{i:02}.started").write_text(pin+"\n")
                (root/f"{i:02}.stderr").write_bytes(b"diagnostic text")
                (root/f"{i:02}.json").write_bytes(encode(r))
            stamp = api["seal"](root,out,pin,ctx)
            self.assertEqual(api["replay"](out,stamp,ctx)["matching_active_caches"],16)
            self.assertFalse(list(out.glob("*.stderr")))
            self.assertFalse(list(out.glob("*.started")))
            with self.assertRaises(ValueError):
                api["replay"](out,"0"*64,ctx)
            (out/"verified.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                api["replay"](out,stamp,ctx)
            (root/"05.json").unlink()
            with self.assertRaises(ValueError):
                api["seal"](root,Path(path)/"bad",pin,ctx)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--repo",type=Path,default=api["ROOT"])
    parser.add_argument("--tokenizer",required=True,type=Path)
    args = parser.parse_args()
    ctx = api["context"](args.repo,args.tokenizer)
    unittest.main(argv=[__file__])
