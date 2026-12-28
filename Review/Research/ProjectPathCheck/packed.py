"""Fixed, single-binary projection comparison. Raw device samples stay separate from per-job counters."""
from argparse import ArgumentParser
from pathlib import Path
import json
import os
import runpy
import shutil
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
T = runpy.run_path(str(HERE.parent/"ProjectLiveCheck/interactive.py"))
C,S,P,H,study = (T[k] for k in ("C","S","P","H","study"))
read,encode,digest,check = (C[k] for k in ("read","encode","digest","check"))
D = runpy.run_path(str(HERE/"pairs.py"))
R = runpy.run_path(str(HERE/"receipt.py"))
SOURCE = "20b299e75e3501523068c122144d9283ee3cbd6e87e6defce0558001cb4952d4"
STAGE = "packed-01"
STAGER = "7be26ea264f8cb45a302aa65bdd2c7a356a4ec4505a4cc9780221c902be8f8b2"
PEER = "87a8aa1dca6a56e3422d69e8d491c802c4b974717f7f09f29f462e88c121394c"


def plan(ctx,binary,n):
    # Include the complete control identities, power, environment and fixed natural responses.
    read(HERE.parent/"ProjectLiveCheck","interactive.py","ec9c52ac38a0dd391f8d6a0fe98817febddfdbc2306c68f3e23de30a7dee321d")
    control = T["plan"](ctx,binary,n,"pilot")
    commands,arms = D["jobs"](n)
    return dict(control,profile="projection",commands=commands,arms=arms,base_driver=control["driver"],
                base_design=control["design"],driver=digest(read(HERE,"packed.py")),
                design=digest(read(HERE,"pairs.py")),sources=SOURCE,stager=STAGER,peer=PEER,
                base_sources=T["NATIVE"],paired_p95_ceiling=None,
                sampler=digest(read(HERE,"receipt.py")),revision="1b29abeada306064f76f1a5cdb5791b7eb854812",
                purpose="Six repeated clean A measurements in each arm plus two prompt interruptions. "
                    "Compare full hit B, chat and completion separately. Reuse only the authorized public rows. "
                    "Require exact IDs, cache, widths and routing. No new-model, app or p95 claim.")


def attest(ctx,args):
    P["sources"](ROOT,P["LIVE"],P["HOST"])
    repo = args.native.resolve()
    stage = repo/".build/project"/STAGE
    check(args.binary.resolve()==stage/"project-probe","unexpected product path")
    source = repo/"Research/ProjectPacked"
    read(source,"stage.py",STAGER)
    read(source,"replay.py",PEER)
    check(runpy.run_path(str(source/"stage.py"))["stage"](STAGE)["manifest"]==SOURCE,"different staging")
    return P["inspect"](ctx,args)


def register(ctx,args):
    raw = encode(plan(ctx,attest(ctx,args),args.n))
    args.root.mkdir(mode=0o700,parents=True)
    with (args.root/"plan.json").open("xb") as f:
        f.write(raw)
    return digest(raw)


def validate(ctx,root,pin):
    check(type(pin) is str and H["receipt"](pin),"registration required")
    raw = read(root,"plan.json",pin)
    p = ctx[0]["parse"](raw)
    check(raw==encode(plan(ctx,p["binary"],p["n"])),"configuration drift")
    return p


def summarize(ctx,p,pin,items):
    classic = ctx[0]["classic"]
    rows = []
    prev = 0
    observed = set()
    check(0<len(items)<=len(p["commands"]),"wrong process count")
    for i,item in enumerate(items):
        cmd,arm = p["commands"][i],p["arms"][i]
        check(set(item)=={"events","arm","marker","index","trace","started_ns","ended_ns","elapsed_ns",
            "ack_ns","swap_before","swap_after","pin"} and set(item["trace"])==H["TRACE"],"process schema")
        classic["fields"](item,"execution",pin=pin,index=i,arm=arm)
        event, = item["events"]
        start,end,elapsed,ack = (item[key] for key in ("started_ns","ended_ns","elapsed_ns","ack_ns"))
        check(prev<start<end and 0<event["audited_ns"]<=ack<elapsed<=640*10**9,"invalid process timing")
        check(0<=item["swap_before"]==item["swap_after"],"new swap-outs")
        prev = end
        t = item["trace"]
        classic["fields"](t,"AC power",power_start="AC Power",power_end="AC Power",
                          elapsed_s=elapsed*1e-9,wall_s=(end-start)*1e-9)
        obs = classic["process"](t,cmd,p["binary"],event["audited_ns"]*1e-9)
        mark = digest(encode(t["samples"]))
        check(obs["samples"] and mark not in observed and max(x["seconds"] for x in t["samples"])<=ack*1e-9+1e-6,
              "bad sampling window")
        R["check_held"](t,event["audited_ns"],ack)
        obs.update(R["coverage"](t,event,ack))
        observed.add(mark)
        checked = T["one"](ctx,p,event,cmd)
        extra = D["check_route"](event,item["marker"],arm)
        rows.append(dict(obs,**checked,**extra))
    return dict(pin=pin,summary=D["outcomes"](p["n"],rows),scores=p["scores"],runs=rows)


def collect(ctx,args,p):
    root,i = args.root,args.index
    check(os.getenv("OS_LOCAL_M5_QUEUE")==os.getenv("OS_CORE_QUEUE")=="1" and shutil.disk_usage(root).free>10<<30,
          "shared exclusive M5 queue required")
    check(0<=i<len(p["commands"]),"ordinal")
    command,arm = p["commands"][i],p["arms"][i]
    P["verify_inputs"](root,i)
    prev = P["records"](root,ctx[0],i)
    if i:
        summarize(ctx,p,args.pin,prev)
    check(attest(ctx,args)==p["binary"],"executable changed")
    driver = ctx[0]["chat"]["load_driver"]()
    env = {k:os.environ[k] for k in ("HOME","PATH","TMPDIR","LANG","OS_LOCAL_M5_QUEUE") if k in os.environ}
    env.update(OS_CORE_QUEUE="1",OSCILLA_MODEL_DIR=str(args.model.resolve()),HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",OS_PROJECT_COMBINED_ACK="1")
    if arm=="packed":
        env["OS_PROJECT_PACKED"]="1"
    cmd = [args.binary.resolve(),args.fixtures.resolve(),str(p["n"]),*command]
    trace = dict(command=command,binary_sha256=p["binary"],power_start=driver.power(),attempted=0,samples=[],missed=[])
    check(trace["power_start"]=="AC Power" and driver.platform()==p["host"],"platform or power")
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
    (line,) = raw
    peer = args.native.resolve()/"Research/ProjectPacked"
    read(peer,"replay.py",PEER)
    checker = runpy.run_path(str(peer/"replay.py"))
    # Keep a disqualified synthetic capture separate from records that passed every check.
    event,marker = checker["parse"](line,err.read_bytes())
    relative = C["relative"]
    item = dict(events=[relative(event,start)],marker=relative(marker,start),arm=arm,trace=trace,
                started_ns=wall,ended_ns=end,ack_ns=ack,elapsed_ns=elapsed,swap_before=before,
                swap_after=after,pin=args.pin,index=i)
    pending = root/f"{i:02}.pending"
    with pending.open("xb") as f:
        f.write(encode(item))
    check(attest(ctx,args)==p["binary"],"executable changed after run")
    checker["verify"](event,marker,p["controls"],run=command[1],n=p["n"],mode=command[2],value=int(command[3]),arm=arm)
    last = summarize(ctx,p,args.pin,prev+[item])["runs"][-1]
    os.link(pending,root/f"{i:02}.json")
    pending.unlink()
    return dict(index=i,arm=arm,applicable_calls=last["calls"],first_s=last.get("a_first_s"),
                hit_s=last.get("b_first_s"),chat_ms=last["intended_ns"]/1e6,
                peak_gib=last["sampled_peak_bytes"]/2**30,missed=last["missed_polls"])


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
            p.add_argument("--native",type=Path,default=ROOT.parent/"project-fast-interactive")
        if name=="init":
            p.add_argument("--n",type=int,choices=D["N"],required=True)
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
