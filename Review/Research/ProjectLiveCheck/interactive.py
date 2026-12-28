"""Register, measure, and independently audit real foreground sends and natural agent responses."""
from argparse import ArgumentParser
from functools import lru_cache
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
C = runpy.run_path(str(HERE/"contract.py"))
S,P,study,ROOT = (C[k] for k in ("S","P","study","ROOT"))
check,read,digest,encode = (C[k] for k in ("check","read","digest","encode"))
W = runpy.run_path(str(HERE/"windows.py"))
H = S["H"]
NATIVE = "b3919ad2b62adec8b504ccc78a1a5e2a3dbd631842d4a3362fbfa943f5b23174"
REVISION = "9f17222ff54424e67bccfbd1bca74d44f76f4cf0"
CHECKER = "abd578f87e541e91cf0fad9fc5b2def22e068b735a9ed4884bfa058d9da0576b"
NAMES = C["SLOTS"]
RUNS = W["PROFILES"]


@lru_cache(maxsize=1)
def verifier():
    read(HERE,"check_interactive.py",CHECKER)
    return runpy.run_path(str(HERE/"check_interactive.py"))["verify"]


def plan(ctx,binary,n,profile):
    check(type(n) is int and n in W["N"] and profile in RUNS and H["receipt"](binary),"unknown configuration")
    read(HERE,"contract.py","8f6b1bd0bff34bc34646a82c936b8f68e82df7bd4f278ba81ca5fe03b263d2bc")
    read(HERE,"check_interactive.py",CHECKER)
    lease = ctx[0]["registration"](binary)
    cases = S["cases"](ctx,n)
    orig = study["anchors"](ctx,n)
    refs = [orig["natural-"+name] for name in NAMES]
    scores = {name:S["answer"](ctx,cases[name],ref["ids"],False)
              for name,ref in zip(NAMES,refs,strict=True)}
    check([v["exact"] for v in scores.values()]==[n==8192,True,True],"prior task quality drift")
    return dict(schema=1,revision=REVISION,sources=NATIVE,host=ctx[0]["classic"]["HOST"],binary=binary,
                driver=digest(read(HERE,"interactive.py")),design=digest(read(HERE,"windows.py")),checker=CHECKER,
                collector=digest(read(HERE,"contract.py")),sampler=digest(read(HERE.parent/"ProjectCombinedCheck","study.py")),
                checkpoint=lease["checkpoint_sha256"],inputs=lease["inputs_sha256"],
                controls=refs,scores=scores,n=n,profile=profile,commands=W["schedule"](n,profile),ack=True,
                max_predictions=64,stops=S["STOPS"],timeout_s=640,cap_bytes=C["D"]["LIMIT"],
                memory_limit_exclusive=12<<30,swapouts=0,maximum_missed_polls=0,paired_p95_ceiling=1.10,
                purpose="Foreground submission from a nonblocking producer. Report scheduled and actual waits. "
                        "Late or deferred arrivals remain in the denominator. No UI or multi-tenant guarantee.")


def attest(ctx,args,expected=None):
    P["sources"](ROOT,P["LIVE"],P["HOST"])
    check(C["native"](args.native)==NATIVE,"changed source tree")
    binary = P["inspect"](ctx,args)
    if expected is not None:
        check(binary==expected,"executable changed")
    return binary


def register(ctx,args):
    raw = encode(plan(ctx,attest(ctx,args),args.n,args.profile))
    args.root.mkdir(mode=0o700,parents=True)
    with (args.root/"plan.json").open("xb") as f:
        f.write(raw)
    return digest(raw)


def validate(ctx,root,pin):
    check(type(pin) is str and H["receipt"](pin),"required preregistration")
    raw = read(root,"plan.json",pin)
    p = ctx[0]["parse"](raw)
    check(raw==encode(plan(ctx,p["binary"],p["n"],p["profile"])),"registration drift")
    return p


def one(ctx,p,r,cmd):
    fields = ctx[0]["classic"]["fields"]
    label,mode,value = cmd[1],cmd[2],int(cmd[3])
    n = p["n"]
    fields(r,"sender",schema=1,run=label,n=n,mode=mode,value=value,owner_denied=True)
    witness = verifier()(r,p["controls"],label)
    alone = mode=="alone"
    calls = ("chat",) if alone else ("agent_a","agent_b","chat")
    names = ("chat_short",) if alone else NAMES
    end = r["end_ns"]
    clock = r["clock_ns"]
    check(clock<end<=r["audited_ns"],"work clock")
    started = r["submit_ns"]
    due = started if alone else r["due_ns"] if mode=="deadline" else r["signal_ns"]
    check(type(due) is int and clock<=due<=started<=end,"arrival intention")
    exact,count,flags = 0,0,{}
    for key,name in zip(calls,names,strict=True):
        job = r[key]
        ref = p["controls"][NAMES.index(name)]
        fields(job,"original",slot=NAMES.index(name),status="served",limit=64,**ref)
        size = (128 if n==8192 else 160) if key=="chat" else n
        check(job["active_tokens"]==size+len(ref["ids"])-1,"incorrect active length")
        check(job["reused"]==((6144 if n==8192 else 30660) if key=="agent_b" else 0),
              "unapproved reuse")
        marks = job["token_times_ns"]
        callbacks = job["callback_times_ns"]
        check(len(marks)==len(callbacks)==len(ref["ids"]),"truncated job")
        check(all(job["begin_ns"]<=t<=ct<=job["end_ns"] for t,ct in zip(marks,callbacks,strict=True)),
              "delivery chronology")
        score = p["scores"][name]
        check(score["visible"] and job["first_ns"]<=job["visible_ns"]<=job["return_ns"]<=end,
              "visibility clock")
        exact += int(score["exact"])
        flags[key] = score["exact"]
        count += len(marks)
    c = r["chat"]
    visible = c["visible_ns"]
    ready = r["route"]=="agent_a" and r["disposition"]=="served"
    actual_resume = False
    if not alone:
        a = r["agent_a"]
        actual_resume = any(r[key]["native_resume_ns"] is not None for key in ("agent_a","agent_b"))
        ready = ready and (r["trigger"]=="deadline" and c["begin_ns"]<a["first_ns"] if mode=="deadline"
                           else r["trigger"]=="token" and actual_resume)
    fields(witness,"separate verifier",status="verified",route=r["route"],disposition=r["disposition"],
           trigger=r["trigger"],delivered_ids=count,prior_32k_a_miss=n==32704 and not alone)
    check(not ready or witness["phase"] in ("prefill","prompt_ready","decode"),"missed service")
    return dict(command=cmd,n=n,mode=mode,value=value,phase=witness["phase"],trigger=r["trigger"],route=r["route"],
                disposition=r["disposition"],native_resumed=actual_resume,on_time_service=ready,
                queued_at_ns=started,visible_at_ns=visible,submit_ns=visible-started,
                intended_ns=visible-due,overshoot_ns=started-due,queue_ns=c["begin_ns"]-started,
                first_delivery_ns=c["token_times_ns"][0]-started,first_callback_ns=c["first_callback_ns"]-started,
                finish_ns=max(r[k]["last_ns"] for k in calls)-clock,service_ns=end-clock,
                background_ns=None if alone else r["agent_b"]["return_ns"]-clock,
                retention_bytes=max((r[k] for k in calls),key=lambda x:x["return_ns"])["allocated_bytes"],
                exact=exact,jobs=len(calls),tokens=count,task_exact=flags,ticket_correct=flags["chat"],
                all_visible=True,peak_mlx_bytes=r["peak_mlx_bytes"])


def summarize(ctx,p,pin,records):
    prior,seen,verified = 0,set(),[]
    classic = ctx[0]["classic"]
    keys = {"events","trace","started_ns","ended_ns","ack_ns","elapsed_ns","swap_before","swap_after","pin","index"}
    check(0<len(records)<=len(p["commands"]),"count")
    for i,m in enumerate(records):
        check(set(m)==keys and set(m["trace"])==H["TRACE"],"sampling manifest")
        classic["fields"](m,"command",index=i,pin=pin)
        event, = m["events"]
        start,end,ack,elapsed = (m[k] for k in ("started_ns","ended_ns","ack_ns","elapsed_ns"))
        check(prior<start<end and 0<event["audited_ns"]<=ack<elapsed<=640_000_000_000,"process clocks")
        check(0<=m["swap_before"]==m["swap_after"],"swap")
        prior = end
        trace = m["trace"]
        classic["fields"](trace,"power",power_start="AC Power",power_end="AC Power",
                          elapsed_s=elapsed*1e-9,wall_s=(end-start)*1e-9)
        obs = classic["process"](trace,p["commands"][i],p["binary"],event["audited_ns"]*1e-9)
        fingerprint = digest(encode(trace["samples"]))
        check(obs["samples"] and fingerprint not in seen and
              max(t["seconds"] for t in trace["samples"])<=ack*1e-9+1e-6,"empty or duplicate memory sample")
        seen.add(fingerprint)
        row = one(ctx,p,event,p["commands"][i])
        verified.append(dict(obs,**row))
    stats = W["summarize"](verified,p["n"],p["profile"])
    return dict(pin=pin,summary=stats,scores=p["scores"],runs=verified)


def collect(ctx,args,p):
    i,root = args.index,args.root
    check(os.getenv("OS_LOCAL_M5_QUEUE")==os.getenv("OS_CORE_QUEUE")=="1" and
          shutil.disk_usage(root).free>10<<30,"exclusive queue and free space required")
    check(0<=i<len(p["commands"]),"unexpected command")
    P["verify_inputs"](root,i)
    prev = P["records"](root,ctx[0],i)
    if prev:
        summarize(ctx,p,args.pin,prev)
    attest(ctx,args,p["binary"])
    with (root/f"{i:02}.started").open("xb") as f:
        f.write((args.pin+"\n").encode())
    command = p["commands"][i]
    env = {k:os.environ[k] for k in ("HOME","PATH","TMPDIR","LANG","OS_LOCAL_M5_QUEUE") if k in os.environ}
    env.update(OS_CORE_QUEUE="1",OSCILLA_MODEL_DIR=str(args.model.resolve()),HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",OS_PROJECT_COMBINED_ACK="1")
    cmd = [args.binary.resolve(),args.fixtures.resolve(),str(p["n"]),*command]
    driver = ctx[0]["chat"]["load_driver"]()
    trace = dict(command=command,binary_sha256=p["binary"],power_start=driver.power(),attempted=0,samples=[],missed=[])
    check(trace["power_start"]=="AC Power" and driver.platform()==p["host"],"power or platform")
    before = driver.system_swaps()
    with (root/f"{i:02}.stderr").open("xb") as stderr:
        wall = time.time_ns()
        start = time.monotonic_ns()
        with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr,env=env,bufsize=0) as child:
            try:
                ack,raw = study["receive"](child,trace,start,driver,before)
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
    item = dict(events=[C["relative"](ctx[0]["parse"](line),start) for line in raw],trace=trace,
                started_ns=wall,ended_ns=end,ack_ns=ack,elapsed_ns=elapsed,swap_before=before,
                swap_after=after,pin=args.pin,index=i)
    with (root/f"{i:02}.json").open("xb") as f:
        f.write(encode(item))
    attest(ctx,args,p["binary"])
    last = summarize(ctx,p,args.pin,prev+[item])["runs"][-1]
    return dict(index=i,route=last["route"],trigger=last["trigger"],sampled_gib=last["sampled_peak_bytes"]/2**30,
                user_ms=last["intended_ns"]/1e6,late_ms=last["overshoot_ns"]/1e6,
                native_resume=last["native_resumed"],missed=last["missed_polls"])


def done(ctx,root,pin,count=None):
    p = validate(ctx,root,pin)
    rows = P["records"](root,ctx[0],len(p["commands"]) if count is None else count)
    report = summarize(ctx,p,pin,rows)
    raw = {f"{i:02}.json":digest(encode(r)) for i,r in enumerate(rows)}
    return report,dict(schema=1,pin=pin,files=raw,report_sha256=digest(encode(report)))


def replay(ctx,root,stamp):
    registry = read(root,"registry.json",stamp)
    report,idx = done(ctx,root,ctx[0]["parse"](registry)["pin"])
    check(encode(idx)==registry and encode(report)==read(root,"verified.json"),"observation changed")
    check({x.name for x in root.iterdir()}==set(idx["files"])|{"registry.json","plan.json","verified.json"},
          "unexpected sealed entry")
    return report


def seal(ctx,args):
    root,out = args.root,args.out
    p = validate(ctx,root,args.pin)
    P["verify_inputs"](root,len(p["commands"]))
    report,idx = done(ctx,root,args.pin)
    stamp = digest(encode(idx))
    check(not out.exists() and not out.is_symlink(),"target in use")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d = Path(tmp)/"sealed"
        d.mkdir(mode=0o700)
        for k,h in dict(idx["files"],**{"plan.json":args.pin}).items():
            (d/k).write_bytes(read(root,k,h))
        (d/"registry.json").write_bytes(encode(idx))
        (d/"verified.json").write_bytes(encode(report))
        replay(ctx,d,stamp)
        d.rename(out)
    return stamp


def main():
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="action",required=True)
    for name in ("init","run","seal","partial","replay"):
        p = stages.add_parser(name)
        p.add_argument("root",type=Path)
        p.add_argument("--tokenizer",type=Path,required=True)
        if name in ("init","run"):
            for key in ("binary","fixtures","model"):
                p.add_argument("--"+key,type=Path,required=True)
            p.add_argument("--native",type=Path,default=ROOT.parent/"project-interactive")
        if name=="init":
            p.add_argument("--n",type=int,choices=W["N"],required=True)
            p.add_argument("--profile",choices=RUNS,required=True)
        elif name=="run":
            p.add_argument("--index",type=int,required=True)
        elif name=="seal":
            p.add_argument("out",type=Path)
        if name in ("run","seal","partial"):
            p.add_argument("--pin",required=True)
        if name=="replay":
            p.add_argument("--stamp",required=True)
    args = parser.parse_args()
    ctx = S["context"](ROOT,args.tokenizer)
    if args.action=="init":
        print(register(ctx,args))
    elif args.action=="run":
        print(json.dumps(collect(ctx,args,validate(ctx,args.root,args.pin)),allow_nan=False))
    elif args.action=="seal":
        print(seal(ctx,args))
    elif args.action=="partial":
        print(json.dumps(done(ctx,args.root,args.pin,len(list(args.root.glob("[0-9]*.json"))))[0],allow_nan=False))
    else:
        print(json.dumps(replay(ctx,args.root,args.stamp),allow_nan=False))


if __name__=="__main__":
    main()
