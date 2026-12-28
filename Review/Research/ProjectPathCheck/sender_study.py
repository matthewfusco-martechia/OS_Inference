"""Shared device and offline replay for guarded variants of the independent submission test."""
from argparse import ArgumentParser
from pathlib import Path
from types import FunctionType
import json
import os
import runpy
import shutil
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIVE = HERE.parent/"ProjectLiveCheck"
M = runpy.run_path(str(LIVE/"interactive.py"))
C,S,P,H = (M[k] for k in ("C","S","P","H"))
read,encode,digest,check = (C[k] for k in ("read","encode","digest","check"))
R = runpy.run_path(str(HERE/"receipt.py"))
BRANCH_FIELDS = {"marker","arm","events","trace","started_ns","ended_ns","ack_ns","elapsed_ns",
                 "swap_before","swap_after","pin","index"}


def original(ctx,p,event,command,validator):
    # The control checks for all three jobs, clocks and scores remain mandatory.
    # Any alternate admission/drain policy must pass its own explicit verifier first.
    ref = M["one"]
    replay = FunctionType(ref.__code__,dict(ref.__globals__,verifier=lambda:validator))
    return replay(ctx,p,event,command)


def summary_common(rows,n,profile):
    loaded = [v for v in rows if v["mode"]!="alone"]
    return dict(n=n,profile=profile,processes=len(rows),loaded=len(loaded),standalone=len(rows)-len(loaded),
                delivered_ids=sum(v["tokens"] for v in rows),matched_active_states=sum(v["jobs"] for v in rows),
                correct_chats=sum(v["ticket_correct"] for v in rows),
                all_correct=sum(v["exact"] for v in rows),missed_polls=sum(v["missed_polls"] for v in rows),
                swapouts=sum(v["swapouts"] for v in rows),peak_gib=max(v["sampled_peak_bytes"] for v in rows)/2**30,
                peak_mlx_gib=max(v["peak_mlx_bytes"] for v in rows)/2**30,
                max_queue_ms=max(v["queue_ns"] for v in rows)/1e6,
                max_intended_ms=max(v["intended_ns"] for v in rows)/1e6,
                release_qualified=False,short_turns_between_samples=sum(v.get("in_service_samples") == 0 for v in rows),
                max_poll_gap_s=max(v.get("largest_sampling_gap_s",0) for v in rows),
                eligible=all(v["sampled_below_12_gib"] and not v["missed_polls"] and not v["swapouts"]
                             and v["all_visible"] and v["ticket_correct"] for v in rows))


class Study:
    def __init__(self,ctx,policy):
        self.ctx = ctx
        self.parse = ctx[0]["parse"]
        self.policy = policy
        read(LIVE,"interactive.py","ec9c52ac38a0dd391f8d6a0fe98817febddfdbc2306c68f3e23de30a7dee321d")
        read(HERE,"receipt.py","781f6d85a3c1351adbfddcc00b3b45f0132c45dd4174c33335c80e8c78f5bb80")

    def plan(self,binary,n,profile):
        baseline = M["plan"](self.ctx,binary,n,"pilot")
        commands,arms = self.policy.schedule(n,profile)
        check(len(arms)==len(commands) and len(set(j[1] for j in commands))==len(commands),"invalid schedule")
        return dict(baseline,commands=commands,arms=arms,profile=profile,study=self.policy.name,
                    revision=self.policy.revision,sources=self.policy.source,additional=self.policy.files(),
                    driver=digest(read(HERE,"sender_study.py")),base_driver=baseline["driver"],
                    sampler=digest(read(HERE,"receipt.py")),purpose=self.policy.purpose,
                    paired_p95_ceiling=1.10 if profile in ("prompt","generation","original-generation") else None)

    def attest(self,args):
        P["sources"](ROOT,P["LIVE"],P["HOST"])
        check(C["native"](args.native)==self.policy.source,"host code changed")
        return P["inspect"](self.ctx,args)

    def register(self,args):
        raw = encode(self.plan(self.attest(args),args.n,args.profile))
        args.root.mkdir(mode=0o700,parents=True)
        with (args.root/"plan.json").open("xb") as f:
            f.write(raw)
        return digest(raw)

    def load(self,root,pin):
        check(type(pin) is str and H["receipt"](pin),"missing registration")
        raw = read(root,"plan.json",pin)
        p = self.parse(raw)
        check(raw==encode(self.plan(p["binary"],p["n"],p["profile"])),"unknown input plan")
        return p

    def summarize(self,p,pin,records):
        rows,seen,prior = [],set(),0
        check(0<len(records)<=len(p["commands"]),"process count")
        classic = self.ctx[0]["classic"]
        for i,item in enumerate(records):
            command,arm = p["commands"][i],p["arms"][i]
            check(set(item)==BRANCH_FIELDS and set(item["trace"])==H["TRACE"],"process schema")
            classic["fields"](item,"launch",pin=pin,index=i,arm=arm)
            event, = item["events"]
            start,end,elapsed,ack = (item[k] for k in ("started_ns","ended_ns","elapsed_ns","ack_ns"))
            check(prior<start<end and 0<event["audited_ns"]<=ack<elapsed<=640*10**9,"invalid process boundaries")
            check(0<=item["swap_before"]==item["swap_after"],"swap-out")
            prior = end
            t = item["trace"]
            classic["fields"](t,"power",power_start="AC Power",power_end="AC Power",
                              elapsed_s=elapsed*1e-9,wall_s=(end-start)*1e-9)
            proc = classic["process"](t,command,p["binary"],event["audited_ns"]*1e-9)
            sig = digest(encode(t["samples"]))
            check(proc["samples"] and sig not in seen,"missing or repeated sample trace")
            seen.add(sig)
            R["check_held"](t,event["audited_ns"],ack)
            proc.update(R["coverage"](t,event,ack))
            task = self.policy.verify(self.ctx,p,event,item["marker"],command,arm,ack)
            rows.append(dict(proc,**task,arm=arm))
        totals = self.policy.outcome(rows,p)
        check(totals["complete"]==(len(rows)==len(p["commands"])),"completeness")
        return dict(pin=pin,summary=totals,scores=p["scores"],runs=rows)

    def collect(self,args):
        i,root = args.index,args.root
        p = self.load(root,args.pin)
        check(os.getenv("OS_LOCAL_M5_QUEUE")==os.getenv("OS_CORE_QUEUE")=="1" and
              shutil.disk_usage(root).free>10<<30,"single device lane and storage required")
        check(0<=i<len(p["commands"]),"out of range")
        P["verify_inputs"](root,i)
        prev = P["records"](root,self.ctx[0],i)
        if i:
            self.summarize(p,args.pin,prev)
        check(self.attest(args)==p["binary"],"changed build")
        command,arm = p["commands"][i],p["arms"][i]
        env = {k:os.environ[k] for k in ("HOME","PATH","TMPDIR","LANG","OS_LOCAL_M5_QUEUE") if k in os.environ}
        env.update(OS_CORE_QUEUE="1",OSCILLA_MODEL_DIR=str(args.model.resolve()),HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",OS_PROJECT_COMBINED_ACK="1")
        env.update(self.policy.options(arm))
        cmd = [args.binary.resolve(),args.fixtures.resolve(),str(p["n"]),*command]
        driver = self.ctx[0]["chat"]["load_driver"]()
        trace = dict(command=command,binary_sha256=p["binary"],power_start=driver.power(),
                     attempted=0,samples=[],missed=[])
        check(trace["power_start"]=="AC Power" and driver.platform()==p["host"],"power or host changed")
        with (root/f"{i:02}.started").open("xb") as f:
            f.write((args.pin+"\n").encode())
        before = driver.system_swaps()
        err = root/f"{i:02}.stderr"
        with err.open("xb") as stderr:
            wall = time.time_ns()
            start = time.monotonic_ns()
            with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr,env=env,bufsize=0) as child:
                try:
                    ack,raw = R["receive"](child,trace,start,driver,before)
                except BaseException:
                    if child.poll() is None:
                        child.kill()
                    raise
            elapsed = time.monotonic_ns()-start
            end = time.time_ns()
        after = driver.system_swaps()
        trace.update(power_end=driver.power(),elapsed_s=elapsed*1e-9,wall_s=(end-wall)*1e-9,swapouts=after-before,
                     sampled_peak_bytes=max((driver.estimate(x)["estimated_resident_bytes"]
                                             for x in trace["samples"]),default=0))
        log = err.read_bytes()
        marker = None
        prefix = self.policy.marker
        if prefix:
            lines = log.splitlines()
            check(len(lines)==1 and log==lines[0]+b"\n" and lines[0].startswith(prefix),"invalid side channel")
            marker = C["relative"](self.parse(lines[0][len(prefix):]),start)
        else:
            check(not log,"unexpected stderr")
        item = dict(events=[C["relative"](self.parse(line),start) for line in raw],marker=marker,arm=arm,
                    trace=trace,started_ns=wall,ended_ns=end,ack_ns=ack,elapsed_ns=elapsed,
                    swap_before=before,swap_after=after,pin=args.pin,index=i)
        staged = root/f"{i:02}.pending"
        with staged.open("xb") as f:
            f.write(encode(item))
        check(self.attest(args)==p["binary"],"device input changed")
        row = self.summarize(p,args.pin,prev+[item])["runs"][-1]
        # Preserve a failed or interrupted capture without permitting resume or sealing.
        os.link(staged,root/f"{i:02}.json")
        staged.unlink()
        return dict(index=i,arm=arm,user_ms=row["intended_ns"]/1e6,queue_ms=row["queue_ns"]/1e6,
                    route=row["route"],resumed=row["native_resumed"],missed=row["missed_polls"],
                    peak_sample_gib=row["sampled_peak_bytes"]/2**30,elapsed_s=row["elapsed_s"])

    def done(self,root,pin,count=None):
        p = self.load(root,pin)
        items = P["records"](root,self.ctx[0],len(p["commands"]) if count is None else count)
        report = self.summarize(p,pin,items)
        files = {f"{i:02}.json":digest(encode(r)) for i,r in enumerate(items)}
        return report,dict(schema=1,pin=pin,files=files,report_sha256=digest(encode(report)))

    def replay(self,root,stamp):
        raw = read(root,"registry.json",stamp)
        review,index = self.done(root,self.parse(raw)["pin"])
        check(raw==encode(index) and read(root,"verified.json")==encode(review),"evidence drift")
        check({f.name for f in root.iterdir()}==set(index["files"])|{"registry.json","verified.json","plan.json"},
              "extra or missing observations")
        return review

    def seal(self,args):
        root,out = args.root,args.out
        p = self.load(root,args.pin)
        P["verify_inputs"](root,len(p["commands"]))
        review,index = self.done(root,args.pin)
        stamp = digest(encode(index))
        check(not out.exists() and not out.is_symlink(),"existing output")
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            box = Path(tmp)/"sealed"
            box.mkdir(mode=0o700)
            for key,h in dict(index["files"],**{"plan.json":args.pin}).items():
                (box/key).write_bytes(read(root,key,h))
            (box/"registry.json").write_bytes(encode(index))
            (box/"verified.json").write_bytes(encode(review))
            self.replay(box,stamp)
            box.rename(out)
        return stamp


def cli(policy):
    parser = ArgumentParser(description=policy.purpose)
    actions = parser.add_subparsers(dest="action",required=True)
    for name in ("init","run","seal","partial","replay"):
        p = actions.add_parser(name)
        p.add_argument("root",type=Path)
        p.add_argument("--tokenizer",type=Path,required=True)
        if name in ("init","run"):
            for key in ("binary","model","fixtures"):
                p.add_argument("--"+key,type=Path,required=True)
            p.add_argument("--native",type=Path,default=ROOT.parent/policy.repo)
        if name=="init":
            p.add_argument("--n",type=int,choices=(8192,32704),required=True)
            p.add_argument("--profile",choices=policy.profiles,required=True)
        if name=="seal":
            p.add_argument("out",type=Path)
        if name=="run":
            p.add_argument("--index",type=int,required=True)
        if name=="replay":
            p.add_argument("--stamp",required=True)
        if name in ("seal","run","partial"):
            p.add_argument("--pin",required=True)
    args = parser.parse_args()
    study = Study(S["context"](ROOT,args.tokenizer),policy)
    if args.action=="init":
        print(study.register(args))
    elif args.action=="run":
        print(json.dumps(study.collect(args),allow_nan=False))
    elif args.action=="seal":
        print(study.seal(args))
    elif args.action=="partial":
        result,_ = study.done(args.root,args.pin,len(list(args.root.glob("[0-9]*.json"))))
        print(json.dumps(result,allow_nan=False))
    else:
        print(json.dumps(study.replay(args.root,args.stamp),allow_nan=False))
