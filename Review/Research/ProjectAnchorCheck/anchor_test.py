"""Synthetic anchored replay tests. This file cannot start a native probe."""
from argparse import ArgumentParser
from copy import deepcopy
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


api = runpy.run_path(str(Path(__file__).with_name("anchor.py")))
P,A = api["P"],api["A"]
encode,digest = api["encode"],api["digest"]
BASE,CHAT,B,C = A["CASES"]
MIB = 1<<20


def expected_chunks(n,name,new):
    if name==CHAT:
        return []
    main = [2048]*3 if n==8192 else [2044]*15
    if name==BASE:
        return main+[main[0]-1]
    if name==C:
        return main+[main[0]]
    if new:
        return main+([1056,1055] if n==8192 else [1054,1053])
    return [1651]*5 if n==8192 else [2048]*15+[2047]


def sample(peak):
    def count(size):
        return dict(dirty_bytes=size,swapped_or_compressed_bytes=0,clean_bytes=0,reclaimable_bytes=0,
                    resident_bytes=size,wired_bytes=size)
    return dict(seconds=.8,rows={"TOTAL":count(peak),"mapped file":count(2000*MIB)})


def response(text):
    values = ctx[1].encode(text,add_special_tokens=False).ids
    return values+[151645]*(64-len(values))


def trial(n,i,pin,plan):
    route,label,*names = plan["commands"][i]
    data = api["cases"](ctx,n)
    public = 6144 if n==8192 else 30660
    branches,by_slot,mapping,events = {},{},0,[]
    for j,name in enumerate(names):
        c = data[name]
        slot = A["SLOT"][name]
        chunks = expected_chunks(n,name,i>=4)
        shared = public if i>=8 and name!=CHAT else 0
        creation = name==BASE and shared>0
        reuse = shared if not creation else 0
        tail = ((c["length"]-shared+64+511)//512)*512*46080
        candidate = (270 if n==8192 else 1350)*MIB if creation else 0
        chunk = 90*MIB if creation else 0
        held = mapping+sum(by_slot.values())
        extra = candidate+max(chunk,tail)
        reserve = 1125*MIB//10
        alloc = dict(page=16384,held=held,chunk=chunk,tail=tail,shared_rows=shared,candidate=candidate,
                     limit=2560*MIB,reserve=reserve,extra=extra,peak=held+extra,
                     required=held+extra+(0 if name==CHAT else reserve))
        mapping += candidate
        by_slot[slot] = tail
        before = branches.copy()
        h = digest(("only-test-"+c["sha256"]).encode())
        branches[str(slot)] = h
        t = 20_000_000+j*100_000_000
        events.append(dict(schema=1,route=route,run=label,size=n,action="serve",case=name,sequence=j,
                           profile="balanced_private" if i>=4 else "balanced",chunks=chunks,
                           executed_chunks=chunks[-(2 if name==B else 1):] if reuse else chunks.copy(),
                           slot=slot,length=c["length"],prompt_sha256=c["sha256"],reuse_enabled=bool(shared),
                           reused=reuse,active_tokens=c["length"]+63,cache_sha256=h,owner_denied=True,
                           ids=response(" ".join(c["expected"])),before=before,after=branches.copy(),
                           admission=alloc,allocated_bytes=mapping+sum(by_slot.values()),
                           start_ns=t,first_ns=t+100,visible_ns=t+200,last_ns=t+300,end_ns=t+4_000_000,
                           peak_mlx_bytes=8000*MIB))
    peak = (11000+i)*MIB
    trace = dict(command=plan["commands"][i],binary_sha256=plan["binary_sha256"],power_start="AC Power",
                 power_end="AC Power",samples=[sample(peak)],attempted=1,missed=[],elapsed_s=1.,wall_s=1.,
                 swapouts=0,sampled_peak_bytes=peak)
    return dict(pin=pin,index=i,trace=trace,events=events,started_ns=(2*i+1)*10**9,ended_ns=(2*i+2)*10**9,
                elapsed_ns=10**9,swap_before=17,swap_after=17)


def fixture(n):
    plan = api["make_plan"](ctx,n,"a"*64)
    pin = digest(encode(plan))
    return plan,pin,[trial(n,i,pin,plan) for i in range(10)]


def analyze(args):
    return api["analyze"](ctx,*args)


class Anchor(unittest.TestCase):
    def test_geometry(self):
        for n in (8192,32704):
            args = fixture(n)
            summary = analyze(args)
            self.assertTrue(summary["loaded_end_states_equal"])
            self.assertTrue(summary["original_equivalent_on_four_cases"])
            self.assertEqual(summary["matching_loaded_ids"],512)
            self.assertEqual(summary["matching_loaded_caches"],8)
            self.assertEqual(summary["quality"]["balanced_private"],dict(correct=13,fields=13,strict=4,queries=4))
            self.assertEqual(summary["measured_work"]["each_loaded_processed"],12481 if n==8192 else 37017)
            self.assertEqual(summary["previous_policy_model"]["fifo"]["processed"],18625 if n==8192 else 98337)
            self.assertEqual(summary["previous_policy_model"]["bypass"]["processed"],18625 if n==8192 else 67677)
            self.assertEqual(summary["final_allocated_bytes"]/MIB,517.5 if n==8192 else 1597.5)
            self.assertEqual([p["largest_requirement_bytes"]/MIB for p in summary["runs"][8:]],
                             [742.5,630.] if n==8192 else [1822.5,1710.])
            self.assertTrue(summary["sampled_memory_gate"])
            self.assertFalse(summary["release_qualified"])

    def test_b_may_differ_only_across_profiles(self):
        args = fixture(32704)
        old = args[2][2]["events"][0]
        old["ids"][-1] = 1
        old["cache_sha256"] = old["after"]["1"] = "c"*64
        summary = analyze(args)
        delta = summary["original_vs_anchored"][B]
        self.assertFalse(summary["original_equivalent_on_four_cases"])
        self.assertEqual(delta["first_different_id_index"],63)
        self.assertTrue(delta["before_stop_ids_identical"] and delta["first_difference_after_both_stops"])
        self.assertFalse(delta["cache_identical"])
        old["ids"][0] = 15
        delta = analyze(args)["original_vs_anchored"][B]
        self.assertEqual(delta["gained"],["early"])
        self.assertFalse(delta["visible_text_identical"])
        self.assertEqual(delta["first_different_id_index"],0)
        for i in (8,9):
            broken = deepcopy(args)
            row, = [r for r in broken[2][i]["events"] if r["case"]==B]
            row["ids"][-1] = old["ids"][-1]
            with self.assertRaisesRegex(ValueError,"anchored fresh"):
                analyze(broken)

    def test_remaining_fresh_must_match(self):
        for job in (0,1,3):
            args = fixture(8192)
            args[2][job]["events"][0]["ids"][-1] = 1
            with self.assertRaisesRegex(ValueError,"unchanged shape"):
                analyze(args)
            args = fixture(8192)
            row = args[2][job]["events"][0]
            row["cache_sha256"] = row["after"][str(row["slot"])] = "f"*64
            with self.assertRaisesRegex(ValueError,"unchanged shape"):
                analyze(args)

    def test_boundary_and_leak(self):
        args = fixture(32704)
        for i,j,bad in [(6,0,dict(chunks=expected_chunks(32704,B,False))), (6,0,dict(reuse_enabled=True)),
                        (9,3,dict(executed_chunks=[1053,1054])), (8,3,dict(reused=30661)),
                        (5,0,dict(profile="balanced")), (8,0,dict(owner_denied=False)),
                        (9,2,dict(before={})),(9,3,dict(after={})), (8,2,dict(action="defer")),
                        (9,3,dict(first_ns=1)), (7,0,dict(extra="private")), (8,3,dict(active_tokens=1))]:
            edited = deepcopy(args)
            edited[2][i]["events"][j].update(bad)
            with self.subTest(i=i,j=j,bad=bad),self.assertRaises(ValueError):
                analyze(edited)
        args[2][2]["events"][0]["ids"][-6:] = response("618452")[:6]
        with self.assertRaisesRegex(ValueError,"foreign"):
            analyze(args)

    def test_admission_and_process_guards(self):
        args = fixture(8192)
        for k in ("required","held","shared_rows","reserve","peak","candidate","tail","limit"):
            bad = deepcopy(args)
            bad[2][9]["events"][3]["admission"][k] += 1
            with self.assertRaises(ValueError):
                analyze(bad)
        for update in (dict(power_end="Battery Power"),dict(swapouts=1),dict(elapsed_s=.99),
                       dict(samples=[]),dict(command=[]),dict(sampled_peak_bytes=3)):
            bad = deepcopy(args)
            bad[2][6]["trace"].update(update)
            with self.assertRaises(ValueError):
                analyze(bad)
        args[2][8]["trace"].update(samples=[sample(12<<30)],sampled_peak_bytes=12<<30)
        self.assertFalse(analyze(args)["sampled_memory_gate"])

    def test_package(self):
        plan,pin,values = fixture(32704)
        with TemporaryDirectory() as work:
            src,dest = Path(work)/"private",Path(work)/"public"
            src.mkdir()
            (src/"plan.json").write_bytes(encode(plan))
            for i,r in enumerate(values):
                (src/f"{i:02}.json").write_bytes(encode(r))
                (src/f"{i:02}.stderr").write_bytes(b"test-only diagnostics")
                (src/f"{i:02}.started").write_text(pin+"\n")
            stamp = api["seal"](src,dest,pin,ctx)
            self.assertEqual(api["replay"](dest,stamp,ctx),analyze((plan,pin,values)))
            self.assertFalse(list(dest.glob("*.stderr")))
            with self.assertRaises(ValueError):
                api["replay"](dest,"0"*64,ctx)
            (dest/"verified.json").write_text("{}")
            with self.assertRaises(ValueError):
                api["replay"](dest,stamp,ctx)
            (src/"09.json").unlink()
            with self.assertRaises(ValueError):
                api["seal"](src,Path(work)/"partial",pin,ctx)

    def test_order_and_failed_job_cannot_repeat(self):
        plan,pin,records = fixture(8192)
        attempts = []
        def capture(driver,opts,registration):
            self.assertEqual(driver,"synthetic")
            self.assertEqual(encode(registration),encode(plan))
            self.assertTrue((opts.root/f"{opts.index:02}.started").is_file())
            attempts.append(opts.index)
            (opts.root/f"{opts.index:02}.stderr").write_bytes(b"test")
            if opts.index==9:
                raise ValueError("simulated nonzero exit")
            return records[opts.index]
        stubs = dict(capture=capture,inspect=lambda *_:plan["binary_sha256"],sources=lambda *_:None)
        with TemporaryDirectory() as work, patch.dict(P,stubs), \
                patch.dict(ctx[0]["chat"],load_driver=lambda:"synthetic"), \
                patch.dict(os.environ,OS_CORE_QUEUE="1",OS_LOCAL_M5_QUEUE="1"), \
                patch("shutil.disk_usage",return_value=SimpleNamespace(free=100<<30)):
            root = Path(work)
            (root/"plan.json").write_bytes(encode(plan))
            opts = SimpleNamespace(root=root,pin=pin,index=1,repo=args.repo)
            with self.assertRaises(ValueError):
                api["run"](ctx,opts)
            for i in range(9):
                opts.index = i
                self.assertEqual(api["run"](ctx,opts)["verified_processes"],i+1)
            opts.index = 9
            with self.assertRaisesRegex(ValueError,"nonzero exit"):
                api["run"](ctx,opts)
            with self.assertRaises(ValueError):
                api["run"](ctx,opts)
            self.assertEqual(attempts,list(range(10)))


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--repo",type=Path,default=api["ROOT"])
    parser.add_argument("--tokenizer",type=Path,required=True)
    args = parser.parse_args()
    ctx = P["context"](args.repo,args.tokenizer)
    unittest.main(argv=[__file__])
