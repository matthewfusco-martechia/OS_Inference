"""Register, measure and replay the combined reader. The CLI accepts only generated workloads."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import select
import shutil
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
A = runpy.run_path(str(HERE/"audit.py"))
D,S,H = (A[k] for k in ("D","S","H"))
P = S["P"]
check,read,encode,digest = (S[k] for k in ("check","read","encode","digest"))
NATIVE = "ce2eb9c0aa392b456b92b111fb745ae0ed9c134b878378560a59f1dfe2f29d7c"
REV = "17f588fd5390862e688b91859d83eeaf2ef7096e"
OLD = {8192:"1e438d3a722b9b707e934c26070b61fafb13ac11df966871e29b9c6a2c9cd0b6",
       32704:"41e85944222160fef70e29c940d65596759521cbbba3ba1c8aa9b7150dc7bba1"}


def trusted(repo):
    dirs = ("Research/ProjectSession","Sources/OscillaEngine","Apps/BaselineBench/Sources/OscillaSessionKit")
    paths = ["scripts/project/build.sh"]+[str(p.relative_to(repo)) for d in dirs for p in (repo/d).rglob("*")
            if p.is_file() and p.suffix in {".h",".hpp",".swift",".mm",".cpp",".metal"}]
    check(digest(encode({p:digest(read(repo,p)) for p in paths})[:-1])==NATIVE,"changed native source")
    P["sources"](ROOT,P["LIVE"],P["HOST"])


def anchors(ctx,n):
    parent = ROOT/"docs/prefill/project-cycle/evidence"/f"stop-{n}"
    manifest = ctx[0]["parse"](read(parent,"registry.json",OLD[n]))
    out = {}
    for i in range(6):
        key = f"{i:02}.json"
        row, = ctx[0]["parse"](read(parent,key,manifest["files"][key]))["events"]
        check(row["case"]==S["NAMES"][i%3] and row["forced"]==(i<3),"original control order")
        out[("forced" if i<3 else "natural")+"-"+row["case"]] = {
            k:row[k] for k in ("prompt_sha256","ids","cache_sha256","active_tokens")}
    return out


def make_plan(ctx,n,profile,binary):
    check(H["receipt"](binary) and n in D["CAP"],"invalid binary or input")
    reg,tok,manifest,files = ctx
    check(digest(read(HERE.parent/"ProjectStopCheck","stop.py"))==
          "e52b1a9d0de6cc1e19d8bcff78389ee255665ea2a7fdcec05ae277009df7a9dd","collector drift")
    lease = reg["registration"](binary)
    data = D["inputs"](ctx,n)
    schedules = D["commands"](n,profile)
    for cmd in schedules:
        D["account"](data,cmd)
    return dict(schema=1,n=n,device=reg["classic"]["HOST"],profile=profile,
                source_tree=NATIVE,source_revision=REV,parent_revision=S["PROBE"],
                build_mode="combined",binary_sha256=binary,checkpoint_sha256=lease["checkpoint_sha256"],
                profile_label=lease["execution"], inputs_sha256=reg["INPUTS"],
                helpers={k:digest(read(HERE,k)) for k in ("study.py","design.py","audit.py")},
                collector=S["PILOT_PIN"],original_controls=anchors(ctx,n),
                fixture_hashes={k:digest(v) for k,v in files.items()},long_private=data[D["L"]]["sha256"],
                commands=schedules, max_rows=D["CAP"][n], release_after_denial="retire completed slot 0",
                max_tokens=64,stop_inclusive=S["STOPS"],limit=D["LIMIT"],reserve=D["RESERVE"],
                resident_limit_exclusive=12<<30, ack_required=True, p95_max_ratio=1.10, p95_pairs=100,
                release_if="Only an independently verified set of observations can be considered. "
                "No crossover, missing work, ID or active state drift. Zero misses, zero swap-outs. "
                "At least 100 matched arrivals per condition for a p95 decision.")


def load(root,pin,ctx):
    raw = read(root,"plan.json",pin)
    plan = ctx[0]["parse"](raw)
    check(raw==encode(make_plan(ctx,plan["n"],plan["profile"],plan["binary_sha256"])),"changed plan")
    return plan


def register(ctx,args):
    trusted(args.native)
    raw = encode(make_plan(ctx,args.n,args.profile,P["inspect"](ctx,args)))
    args.root.mkdir(mode=0o700,parents=True)
    with (args.root/"plan.json").open("xb") as f:
        f.write(raw)
    return digest(raw)


def relative(e,origin):
    def offset(d,k):
        if d[k] is not None:
            check(type(d[k]) is int and d[k]>origin,"invalid timestamp")
            d[k] -= origin

    def stamps(d,k):
        check(type(d[k]) is list and all(type(v) is int and v>origin for v in d[k]),"timestamp array")
        d[k] = [v-origin for v in d[k]]
    for k in (*H["CLOCKS"],"resume_ns"):
        offset(e,k)
    for k in ("layer_events_ns","token_times_ns"):
        stamps(e,k)
    for name in ("deferral","contract"):
        if e[name] is None:
            continue
        for k in e[name]:
            if k=="token_times_ns":
                stamps(e[name],k)
            elif k.endswith("_ns"):
                offset(e[name],k)
    return e


def receive(child,trace,start,driver,swaps):
    """Hold the reader alive for any in-flight poll. The acknowledgement is outside service time."""
    pending = bytearray()
    due = time.monotonic()+.75
    while True:
        ready,_,_ = select.select([child.stdout],[],[],max(0.0,due-time.monotonic()))
        check(time.monotonic_ns()-start < 630_000_000_000,"time limit")
        if ready:
            block = os.read(child.stdout.fileno(),65536)
            check(block and len(pending)+len(block)<1<<20,"missing or oversized combined event")
            pending.extend(block)
            if pending.endswith(b"\nready\n"):
                t = time.monotonic_ns()-start
                check(child.stdin.write(b"x")==1,"missing receipt")
                child.stdin.flush()
                child.wait(timeout=9)
                check(child.returncode==0 and not child.stdout.read(1),"trailing event or failed process")
                return t, pending[:-6].splitlines()
        if time.monotonic()>=due:
            check(driver.system_swaps()==swaps,"swap protection")
            trace["attempted"] += 1
            try:
                point = driver.observe(child.pid,start*1e-9)
                check("mapped file" in point["rows"],"missing memory row")
                trace["samples"].append(point)
            except (ValueError,KeyError,subprocess.SubprocessError,OSError):
                trace["missed"].append(round(time.monotonic()-start*1e-9,6))
            due = time.monotonic()+.75


def capture(ctx,args,plan):
    driver = ctx[0]["chat"]["load_driver"]()
    i = args.index
    command = plan["commands"][i]
    env = {k:os.environ[k] for k in ("PATH","HOME","TMPDIR","LANG","OS_LOCAL_M5_QUEUE") if k in os.environ}
    env.update(OS_CORE_QUEUE="1",OSCILLA_MODEL_DIR=str(args.model.resolve()),HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",OS_PROJECT_COMBINED_ACK="1")
    cmd = [args.binary.resolve(),args.fixtures.resolve(),str(plan["n"]),*command]
    trace = dict(command=command,binary_sha256=plan["binary_sha256"],power_start=driver.power(),
                 attempted=0,samples=[],missed=[])
    check(trace["power_start"]=="AC Power" and driver.platform()==plan["device"],"power or device")
    swaps = driver.system_swaps()
    with (args.root/f"{i:02}.stderr").open("xb") as stderr:
        wall = time.time_ns()
        start = time.monotonic_ns()
        with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr,
                              env=env,bufsize=0) as child:
            try:
                ack,rows = receive(child,trace,start,driver,swaps)
            except BaseException:
                if child.poll() is None:
                    child.kill()
                raise
        elapsed = time.monotonic_ns()-start
        end = time.time_ns()
    trace["power_end"] = driver.power()
    final = driver.system_swaps()
    trace.update(elapsed_s=elapsed*1e-9,wall_s=(end-wall)*1e-9,swapouts=final-swaps,
                 sampled_peak_bytes=max((driver.estimate(x)["estimated_resident_bytes"]
                                         for x in trace["samples"]),default=0))
    return dict(pin=args.pin,index=i,started_ns=wall,ended_ns=end,elapsed_ns=elapsed,ack_ns=ack,
                swap_before=swaps,swap_after=final,trace=trace,
                events=[relative(driver.verify["parse"](line),start) for line in rows])


def analyze(ctx,plan,pin,rows):
    for i,r in enumerate(rows):
        cmd = plan["commands"][i]
        if cmd[5]=="alone" and cmd[2]+"-"+cmd[6] in plan["original_controls"]:
            event, = r["events"]
            ctx[0]["classic"]["fields"](event,"earlier independent anchor",
                                        **plan["original_controls"][cmd[2]+"-"+cmd[6]])
    return A["analyze"](ctx,plan,pin,rows)


def run(ctx,args):
    check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1" and
          shutil.disk_usage(args.root).free>10<<30,"serial queue and free storage required")
    root,i = args.root,args.index
    plan = load(root,args.pin,ctx)
    check(0<=i<len(plan["commands"]),"unregistered command")
    P["verify_inputs"](root,i)
    past = P["records"](root,ctx[0],i)
    if past:
        analyze(ctx,plan,args.pin,past)
    trusted(args.native)
    check(P["inspect"](ctx,args)==plan["binary_sha256"],"changed launch inputs")
    with (root/f"{i:02}.started").open("xb") as f:
        f.write((args.pin+"\n").encode())
    record = capture(ctx,args,plan)
    raw = encode(record)
    with (root/f"{i:02}.json").open("xb") as f:
        f.write(raw)
    check(P["inspect"](ctx,args)==plan["binary_sha256"],"changed inputs during job")
    report = analyze(ctx,plan,args.pin,past+[record])
    x = report["runs"][-1]
    return dict(index=i,sha256=digest(raw),peak_gib=x["sampled_peak_bytes"]/2**30,
                polls_missed=x["missed_polls"],emitted=x["emitted"],deferred=x["deferred"],
                done_s=x["done_ns"]/1e9,ticket_ms=x["ticket_ns"]/1e6 if x["ticket_ns"] else None)


def calculate(root,pin,ctx):
    plan = load(root,pin,ctx)
    rows = P["records"](root,ctx[0],len(plan["commands"]))
    report = analyze(ctx,plan,pin,rows)
    check(report["complete"],"incomplete")
    files = {f"{i:02}.json":digest(encode(r)) for i,r in enumerate(rows)}
    return report,dict(schema=1,pin=pin,files=files,report_sha256=digest(encode(report)))


def replay(root,stamp,ctx):
    raw = read(root,"registry.json",stamp)
    report,index = calculate(root,ctx[0]["parse"](raw)["pin"],ctx)
    check(raw==encode(index) and read(root,"verified.json")==encode(report),"archive drift")
    check({p.name for p in root.iterdir()}==set(index["files"])|{"registry.json","verified.json","plan.json"},
          "unexpected archive entry")
    return report


def seal(ctx,args):
    pin,root,out = args.pin,args.root,args.out
    plan = load(root,pin,ctx)
    P["verify_inputs"](root,len(plan["commands"]))
    report,index = calculate(root,pin,ctx)
    stamp = digest(encode(index))
    out.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    check(not out.exists() and not out.is_symlink(),"target in use")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)/"sealed"
        folder.mkdir(mode=0o700)
        for k,h in dict(index["files"],**{"plan.json":pin}).items():
            (folder/k).write_bytes(read(root,k,h))
        (folder/"registry.json").write_bytes(encode(index))
        (folder/"verified.json").write_bytes(encode(report))
        replay(folder,stamp,ctx)
        folder.rename(out)
    return stamp


def main():
    q = ArgumentParser(description=__doc__)
    stages = q.add_subparsers(dest="action",required=True)
    for name in ("init","run","seal","replay","partial"):
        p = stages.add_parser(name)
        p.add_argument("root",type=Path)
        p.add_argument("--tokenizer",type=Path,required=True)
        if name in ("init","run"):
            p.add_argument("--model",type=Path,required=True)
            p.add_argument("--fixtures",type=Path,required=True)
            p.add_argument("--binary",type=Path,required=True)
            p.add_argument("--native",type=Path,default=ROOT.parent/"project-combined")
        if name=="init":
            p.add_argument("--n",type=int,choices=D["CAP"],required=True)
            p.add_argument("--profile",choices=D["PROFILES"],required=True)
        if name=="run":
            p.add_argument("--index",type=int,required=True)
        if name=="seal":
            p.add_argument("out",type=Path)
        if name in ("run","seal","partial"):
            p.add_argument("--pin",required=True)
        if name=="replay":
            p.add_argument("--stamp",required=True)
    args = q.parse_args()
    ctx = S["context"](ROOT,args.tokenizer)
    if args.action=="init":
        print(register(ctx,args))
    elif args.action=="run":
        print(json.dumps(run(ctx,args),allow_nan=False))
    elif args.action=="seal":
        print(seal(ctx,args))
    elif args.action=="partial":
        p = load(args.root,args.pin,ctx)
        rows = P["records"](args.root,ctx[0],len(list(args.root.glob("[0-9]*.json"))))
        print(json.dumps(analyze(ctx,p,args.pin,rows),allow_nan=False))
    else:
        print(json.dumps(replay(args.root,args.stamp,ctx),allow_nan=False))


if __name__=="__main__":
    main()
