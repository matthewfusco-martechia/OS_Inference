"""Offline traces, including a fake child. No device, model or benchmark work."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import runpy
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
T=runpy.run_path(str(HERE/"study.py"))
P=runpy.run_path(str(T["TOOLS"]/"test_counts.py"))
ST=T["stage"]
GB=1<<30
BUILT=dict(schema=1,inputs=ST["INPUTS"],manifest=ST["MANIFEST"],
           binaries={"8192":"a"*64,"32704":"b"*64})
PLAN=T["registration"](BUILT)
digest,encode,put,review,summary=(T[k] for k in ("digest","encode","put","review","summary"))
PIN=digest(encode(PLAN))
TOKENIZER=None


def sample(s):
    def group(value):
        return dict(dirty_bytes=value,swapped_or_compressed_bytes=0,clean_bytes=0,reclaimable_bytes=0,
                    resident_bytes=value,wired_bytes=GB)
    return dict(seconds=s,rows={"TOTAL":group(10*GB),"mapped file":group(GB)})


def logs(i,previous):
    job=PLAN["jobs"][i]
    n=job["n"]
    row,counts=P["probe"](n)
    start=10**9+100*i
    row.update(binary_sha256=job["binary"],created_unix=start,ended_unix=start+60.,
               peak_gib=10.0,before=dict(gpu_busy_pct=0,cpu_idle_pct=[82,72]))
    proc=dict(command=T["COMMAND"],binary_sha256=job["binary"],power_start="AC Power",
              power_end="AC Power",elapsed_s=60.,wall_s=60.,swapouts=0,spawn_ns=start*10**9,
              samples=[sample(s) for s in range(1,60)],missed=[],attempted=59,exit_poll=False,
              previous=previous,sampled_peak_bytes=10*GB)
    return dict(marker=T["marker"](PIN,previous,i),row=row,counts=counts,process=proc,
                resident=GB,footprint=GB,stderr_sha256=digest(P["stderr"](row,counts)))


def make(root,num=2):
    root.mkdir()
    put(root/"plan.json",PLAN)
    prev=PIN
    for i in range(num):
        e=logs(i,prev)
        put(root/f"{i:02}.started",e["marker"])
        put(root/f"{i:02}.json",e)
        prev=digest(encode(e))
    return prev


class Trial(unittest.TestCase):
    def test_three_preflight_reads_before_any_launch(self):
        idle=dict(gpu_busy_pct=15,cpu_idle_pct=[65,65])
        busy=dict(idle,gpu_busy_pct=16)
        reads=iter((busy,{},idle))
        self.assertEqual(T["before_launch"](lambda:next(reads)),idle)
        reads=iter(({},busy,busy,idle))
        with self.assertRaisesRegex(ValueError,"busy"):
            T["before_launch"](lambda:next(reads))
        self.assertEqual(next(reads),idle)

    def test_chain_and_limits(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d).resolve()/"source"
            make(p)
            v=T["seal"](p,PIN,p.with_name("seal"))
            self.assertTrue(v["complete"] and v["retire_both"])
            self.assertEqual([x["correct_positions"] for x in v["rows"]],[8,0])
            self.assertEqual([x["rows"] for x in v["rows"]],[624,2496])
            self.assertFalse(v["release_qualified"] or v["reuse_authorized"] or v["timing_eligible"])
            with self.assertRaises(ValueError):
                review(p,"e"*64)
            put(p/"debug.trace",{})
            with self.assertRaises(ValueError):
                review(p,PIN)

    def test_stopped_not_an_experiment_win(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d).resolve()/"source"
            prev=make(p,1)
            with self.assertRaises(ValueError):
                review(p,PIN)
            mark=T["marker"](PIN,prev,1)
            put(p/"01.started",mark)
            put(p/"01.failure.json",dict(marker=mark,phase="peak",peak_bytes=12*GB,sample_count=2,exit_code=None))
            v=review(p,PIN)[2]
            self.assertEqual(v["verified"],1)
            self.assertFalse(v["retire_both"] or v["complete"])
            with self.assertRaises(ValueError):
                T["launch"](SimpleNamespace(folder=p,pin=PIN,index=1))

    def test_provenance_guards(self):
        e=logs(0,PIN)
        for k,v in [("binary_sha256","e"*64),("decode_tps",0),("correct_positions",7),
                    ("cache_sha256","f"*64),("peak_rss_bytes",12*GB),("ttft_s",700),
                    ("before",dict(cpu_idle_pct=[100,64],gpu_busy_pct=0)),
                    ("before",dict(cpu_idle_pct=[80,90],gpu_busy_pct=16)),("arm","reference"),
                    ("prompt_ids",[]),("token_ids",e["row"]["token_ids"][::-1])]:
            with self.subTest(field=k),self.assertRaises((ValueError,RuntimeError)):
                summary(PLAN["jobs"][0],dict(e,row=dict(e["row"],**{k:v})),PIN,0)
        for k,v in [("swapouts",2),("power_end","Battery Power"),("attempted",1),("previous","a"*64),
                    ("elapsed_s",61),("exit_poll",True),("spawn_ns",10),("sampled_peak_bytes",9*GB)]:
            with self.subTest(field=k),self.assertRaises((ValueError,RuntimeError)):
                summary(PLAN["jobs"][0],dict(e,process=dict(e["process"],**{k:v})),PIN,0)
        e["process"]["samples"].pop(3)
        e["process"]["attempted"]-=1
        with self.assertRaisesRegex(ValueError,"sampling"):
            summary(PLAN["jobs"][0],e,PIN,0)

    def test_strict_privacy_and_digests(self):
        e=logs(0,PIN)
        for field in ("text","tags","stderr","prompt_ids"):
            with self.assertRaises(ValueError):
                summary(PLAN["jobs"][0],dict(e,**{field:[]}),PIN,0)
        e["counts"][-1][-1]-=1
        with self.assertRaisesRegex(ValueError,"marker"):
            summary(PLAN["jobs"][0],e,PIN,0)
        e=logs(0,PIN)
        e["process"]["samples"][0]["detail"]=[]
        with self.assertRaises((ValueError,RuntimeError)):
            summary(PLAN["jobs"][0],e,PIN,0)

    def test_sources_and_earlier_scores(self):
        if not TOKENIZER:
            self.skipTest("Pass --tokenizer to regenerate the two public dictionary probes")
        tk=T["lib"]["work"]["tokenizer"](TOKENIZER)
        for n in (8192,32704):
            ref=T["counts"]["reference"](n)[0]
            ids,_=T["long"]["prompt"](tk,n,ref["seed"],document="dictionary")
            self.assertEqual(T["long"]["compare"]["fingerprint"](ids),ref["prompt_sha256"])
            scored=T["long"]["score"](tk,ref["token_ids"],ref["seed"])
            self.assertEqual(scored["correct_positions"],ref["correct_positions"])
            self.assertIs(scored["exact_answer"],ref["exact_answer"])

    def test_child_capture_and_cleanup(self):
        job=PLAN["jobs"][0]
        ref,c=P["probe"](8192)
        golden=ref["token_ids"]
        # Use a fake reader and a simulated descriptor. Real fixture IDs are unnecessary.
        monotime=[1.]
        fake_ids=[8]*8192
        def pause(dt):
            monotime[0]+=dt+.0001
        def clock():
            return monotime[0]
        def wait(pid,_):
            return (pid,0,SimpleNamespace(ru_maxrss=GB)) if clock()>=12.5 else (0,0,None)
        class Fake:
            def __init__(self,argv,**kw):
                self.pid=42
                self.returncode=None
                if list(argv[3:])!=T["COMMAND"][2:] or kw["env"]["OS_DECODE_TRIAL"]!="standard":
                    raise AssertionError("wrong command")
                payload=dict(engine="oscilla-cpp-metal",prefill="mlx",prompt_ids=fake_ids,kv_bits=4,
                    kv_allocated_bytes=ref["cache_allocated_bytes"],token_ids=golden,text="synthetic",
                    reused_tokens=0,phys_footprint_peak_bytes=GB,resident_bytes=GB,ttft_s=8.,
                    first_text_s=8.1,decode_tps=26.)
                kw["stdout"].write(encode(payload))
                kw["stderr"].write(P["stderr"](ref,c))
            def __enter__(self):
                return self
            def __exit__(self,*_):
                pass
        dry=dict(T["long"],prompt=lambda *a,**k:(fake_ids,[]),score=lambda *a:ref,
                 compare=dict(pre_run_load=lambda:ref["before"],
                     fingerprint=lambda v:ref["prompt_sha256"] if v==fake_ids else digest(encode(v)[:-1])))
        driver=dict(system_swaps=lambda:0,platform=lambda:T["classic"]["HOST"],
                    observe=lambda pid,start:sample(clock()-start))
        fake_clock=SimpleNamespace(monotonic=clock,sleep=pause,time_ns=lambda:round(clock()*1e9))
        state=dict(phase="input",peak_bytes=0,sample_count=0,exit_code=None)
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d).resolve()
            put(folder/"config.json",dict(rope_scaling=ref["rope_scaling"]))
            with patch.dict(T["capture"].__globals__,driver=driver,time=fake_clock,long=dry,guard=lambda *_:None),\
                    patch.dict(T["lib"]["work"],tokenizer=lambda _:None),\
                    patch.object(T["subprocess"],"Popen",Fake),patch.object(T["os"],"wait4",wait):
                evt=T["capture"](folder,folder/"oscilla",folder,job,T["marker"](PIN,PIN,0),state)
            self.assertNotIn(b"synthetic",encode(evt))
            self.assertEqual(summary(job,evt,PIN,0)[0]["predictions"],64)
        self.assertFalse(folder.exists())


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--tokenizer",type=Path)
    args=parser.parse_args()
    TOKENIZER=args.tokenizer
    unittest.main(argv=["test_study","-v"])
