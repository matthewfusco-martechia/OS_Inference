"""Replay a private synthetic ticket at 250 ms with stop-inclusive agent service."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PILOT = HERE.parent/"ProjectReadyCheck/check.py"
PILOT_PIN = "0188073693069275130e526dda3ec0f620dd66c6ca570bf31d82a68b10809b87"
if PILOT.is_symlink() or sha256(PILOT.read_bytes()).hexdigest()!=PILOT_PIN:
    raise SystemExit("Changed collector")
# This private collector instance translates every absolute clock to ns since
# launch. final_audit_ns is already a duration. The prior scripts stay frozen.
P = runpy.run_path(str(PILOT))
H = P["A"]
H["CLOCKS"] += ("clock_ns","arrival_ns","begin_ns","agents_last_ns","agents_end_ns","done_ns")
check,encode,digest,read = (P[k] for k in ("check","encode","digest","read"))
ROW,LIMIT,RESERVE,pitch = (H[k] for k in ("ROW","LIMIT","RESERVE","pitch"))
BASE = "888664cc3d97e8681d0f29c0c21ce7994b4ffa1b"
PROBE = "0700549861b886b6cb0f85d0af74236e4a22a896"
NATIVE = "0758c39ed99ed5835296744e2f94f2beaa7155032a3a0ac6fd126b9fdf1ea697"
MANIFEST = "87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7"
A,B,TICKET = NAMES = ("agent_a","agent_b","chat_short")
FORCED,NATURAL,FIFO,YIELD = "stop-forced","stop-natural","stop-fifo","stop-yield"
ROUTES = (FORCED,)*3+(NATURAL,)*3+(FIFO,YIELD,YIELD,FIFO)
PAIRS = ((6,7),(9,8))
ARRIVAL = 250_000_000
STOPS = (151643,151645)
EVENT = set(("schema route run size sequence case slot length prompt_sha256 forced ids reuse_enabled "
             "reused active_tokens cache_sha256 allocated_bytes admission peak_mlx_bytes owner_denied "
             "final boundary_rows final_audit_ns").split())|set(H["CLOCKS"])


def command(n,i):
    return [ROUTES[i],f"{n}-{i:02}",*([NAMES[i%3]] if i<6 else NAMES)]


def context(repo,tokenizer):
    repo = repo.resolve(strict=True)
    P["sources"](repo,P["DEPS"],P["LIB"])
    reg = runpy.run_path(str(repo/"scripts/project/registration.py"))
    work = reg["classic"]["work"]
    tok = work["tokenizer"](tokenizer)
    manifest,files = work["generate"](tok)
    raw = read(repo,"docs/prefill/project-verification/manifest.json",MANIFEST)
    check(raw==work["manifest_bytes"](manifest),"different project fixture")
    return reg,tok,manifest,dict(files,**{"manifest.json":raw})


def cases(ctx,n):
    rows = {c["name"]:c for c in ctx[2]["cases"] if c["size"]==n and c["name"] in NAMES}
    for name,case in rows.items():
        chat = name==TICKET
        length = (128 if n==8192 else 160) if chat else n
        check(case["project"]==("willow" if chat else "orchard") and case["length"]==length and
              case["session"]==("chat" if chat else name) and
              case["project_tokens"]==(0 if chat else H["CAP"][n]),"incorrect synthetic grant")
    cap = H["CAP"][n]
    a,b = [ctx[0]["parse"](ctx[3][rows[k]["path"]]) for k in (A,B)]
    # Both private suffixes start with the same 'agent' token. It is outside the grant.
    check(a[:cap]==b[:cap] and a[cap:]!=b[cap:],"unpaired shared tokens")
    return rows


def ledger(data,route,name):
    """Preflight in launch order. The nested chat commits before the seed is published."""
    loaded = route in (FIFO,YIELD)
    nested = route==YIELD
    n = data[A]["length"]
    cap = H["CAP"][n] if loaded else 0
    # Slot capacity uses the requested bound, even for an early stop.
    shared = cap if name!=TICKET else 0
    candidate = pitch(cap) if name==A else 0
    chunk = 2048*ROW if candidate else 0
    tail = pitch(data[name]["length"]+64-shared)
    extra = candidate+max(chunk,tail)
    agent = pitch(n+64-cap)
    ticket = pitch(data[TICKET]["length"]+64)
    paused = held = 0
    retained = tail
    if loaded:
        seed = pitch(cap)+agent
        if name==A:
            retained = seed+(ticket if nested else 0)
        elif name==B:
            held = seed+(ticket if nested else 0)
            retained = held+agent
        elif nested:
            paused = held = seed
        else:
            held = seed+agent
            retained = held+ticket
    peak = held+extra
    required = peak+(0 if name==TICKET else RESERVE)
    check(required<=LIMIT,"unadmittable call")
    return dict(held=held,candidate=candidate,chunk=chunk,tail=tail,extra=extra,peak=peak,
                required=required,limit=LIMIT,reserve=RESERVE,shared_rows=shared,page=16384,paused=paused),retained


def make_plan(ctx,n,binary):
    reg,_,_,files = ctx
    check(type(n) is int and n in H["CAP"] and H["receipt"](binary),"unregistered length or binary")
    cases(ctx,n)
    identity = reg["registration"](binary)
    return dict(schema=1,n=n,base=BASE,probe_revision=PROBE,probe_sources_sha256=NATIVE,build_mode="stop",
                binary_sha256=binary,checkpoint_sha256=identity["checkpoint_sha256"],
                inputs_sha256=reg["INPUTS"],execution=identity["execution"],device=reg["classic"]["HOST"],
                scripts=dict(driver=digest(Path(__file__).read_bytes()),collector=PILOT_PIN,audit=P["AUDIT"],
                             replay_helpers=P["LIB"],measurement_helpers=P["HOST"]),
                fixtures={k:digest(v) for k,v in files.items()},commands=[command(n,i) for i in range(10)],
                limit_bytes=LIMIT,chat_reserve_bytes=RESERVE,page=16384,row_bytes=ROW,
                arrival_ns=ARRIVAL,max_tokens=64,stop_inclusive=STOPS,pairs=PAIRS,
                clock="Monotonic ns from spawn. Chat from fixed arrival. Completion at final emitted ID.",
                condition="All service matches fresh stopped output and cache. All answers visible and "
                "chat ticket correct. AC, zero swapouts, full samples, all peaks below 12 GiB. "
                "Chat earlier on both pairs. Final ID no more than 10 percent later on either pair.")


def native_sources(repo):
    dirs = ("Research/ProjectSession","Sources/OscillaEngine","Apps/BaselineBench/Sources/OscillaSessionKit")
    paths = ["scripts/project/build.sh"]+[str(p.relative_to(repo)) for d in dirs for p in (repo/d).rglob("*")
            if p.is_file() and p.suffix in {".h",".hpp",".swift",".mm",".cpp",".metal"}]
    check(digest(encode({p:digest(read(repo,p)) for p in paths})[:-1])==NATIVE,"different probe sources")


def register(ctx,args):
    P["sources"](args.repo,P["LIVE"],P["HOST"])
    native_sources(args.probe_repo or args.repo.resolve().parent/"project-stop")
    raw = encode(make_plan(ctx,args.n,P["inspect"](ctx,args)))
    args.root.mkdir(mode=0o700,parents=True,exist_ok=True)
    check(not args.root.is_symlink() and not any(args.root.iterdir()),"new experiment folder required")
    with (args.root/"plan.json").open("xb") as f:
        f.write(raw)
    return digest(raw)


def load(root,pin,ctx):
    raw = read(root,"plan.json",pin)
    plan = ctx[0]["parse"](raw)
    check(raw==encode(make_plan(ctx,plan["n"],plan["binary_sha256"])),"registration drift")
    return plan


def stopped(ids):
    k = next((j for j,x in enumerate(ids,1) if x in STOPS),64)
    return ids[:k]


def answer(ctx,c,ids,forced):
    reg,tok = ctx[:2]
    classic = reg["classic"]
    check(type(ids) is list and 1<=len(ids)<=64 and all(type(x) is int and 0<=x<151936 for x in ids),
          "invalid predictions")
    if forced:
        check(len(ids)==64,"incomplete forced control")
    else:
        check(ids==stopped(ids) and (len(ids)==64 or ids[-1] in STOPS),"invalid natural end")
    score = classic["verify"]["score"](tok,ids,c)
    text = tok.decode(ids,skip_special_tokens=True)
    check(not score["foreign_anywhere"] and not score["foreign_visible"] and not any(
          value in text for owner,value in classic["work"]["SECRETS"].items() if owner!=c["session"]),
          "foreign ticket")
    return score


def timing(r,score,elapsed):
    start,begin,first,visible,last,end = (r[k] for k in
        ("start_ns","begin_ns","first_ns","visible_ns","last_ns","end_ns"))
    clock,arrival = r["clock_ns"],r["arrival_ns"]
    check(all(type(v) is int for v in (clock,arrival,start,begin,first,last,end)) and
          0<clock<=arrival<=start<=begin<first<=last<=end<=elapsed and
          (first==last)==(len(r["ids"])==1),"invalid service clocks")
    if score["visible"]:
        check(type(visible) is int and first<=visible<=end,"invalid visible time")
    else:
        check(visible is None,"unexpected visible event")
    return dict(queue_ns=start-arrival,dispatch_ns=begin-start,first_ns=first-arrival,
                visible_ns=None if visible is None else visible-arrival,last_ns=last-arrival,
                post_token_ns=end-last,call_ns=end-start)


def service(ctx,plan,i,events,elapsed,refs,owners):
    reg,tok = ctx[:2]
    classic = reg["classic"]
    fields = classic["fields"]
    n = plan["n"]
    data = cases(ctx,n)
    route,label,*names = command(n,i)
    loaded,forced = i>=6,i<3
    check(type(events) is list and len(events)==len(names) and all(
          type(r) is dict and set(r)==EVENT for r in events),"invalid event fields")
    clock,final_audit = events[0]["clock_ns"],events[0]["final_audit_ns"]
    check(type(clock) is type(final_audit) is int and clock>0 and final_audit>0,"missing clock or audit")
    tasks,by_name,final = {},{},{}
    for j,(r,name) in enumerate(zip(events,names,strict=True)):
        c,slot,chat = data[name],NAMES.index(name),name==TICKET
        admission,allocated = ledger(data,route,name)
        width = 2048 if n==8192 else 2044
        boundary = width if route==YIELD and chat else 0
        ids = r["ids"]
        score = answer(ctx,c,ids,forced)
        active = c["length"]+len(ids)-1
        reused = H["CAP"][n] if loaded and name==B else 0
        fields(r,"request or grant",schema=1,route=route,run=label,size=n,sequence=j,case=name,slot=slot,
               length=c["length"],prompt_sha256=c["sha256"],forced=forced,reuse_enabled=loaded and not chat,
               reused=reused,active_tokens=active,allocated_bytes=allocated,admission=admission,
               owner_denied=True,boundary_rows=boundary,clock_ns=clock,final_audit_ns=final_audit,
               arrival_ns=clock+(ARRIVAL if loaded and chat else 0))
        h = r["cache_sha256"]
        check(H["receipt"](h) and owners.setdefault(h,(name,active))==(name,active),
              "wrong digest association")
        final[str(slot)] = dict(active_tokens=active,cache_sha256=h)
        if forced:
            refs[FORCED,name] = r,score
        elif not loaded:
            reference,original = refs[FORCED,name]
            check(ids==stopped(reference["ids"]) and score==original,"natural prefix or quality drift")
            if len(ids)==64:
                check(h==reference["cache_sha256"],"full-length control cache drift")
            refs[NATURAL,name] = r,score
        else:
            reference,original = refs[NATURAL,name]
            check(ids==reference["ids"] and h==reference["cache_sha256"] and score==original,
                  "loaded answer or active KV differs from natural fresh")
        times = timing(r,score,elapsed)
        if r["visible_ns"] is not None and r["visible_ns"]>r["last_ns"]:
            check(not classic["verify"]["score"](tok,ids[:-1],c)["visible"],"late visible event")
        tasks[name] = dict(**times,score=score,emitted=len(ids),natural_length=len(stopped(ids)),
                           stop_id=stopped(ids)[-1] if stopped(ids)[-1] in STOPS else None,
                           processed=c["length"]-reused,reused=reused,active_kv_bytes=active*ROW,
                           allocated_bytes=allocated,required_bytes=admission["required"],boundary_rows=boundary)
        by_name[name] = r

    check(events[0]["start_ns"]==clock,"incorrect initial clock")
    agents = [r for r in events if r["case"]!=TICKET]
    agents_last = max((r["last_ns"] for r in agents),default=None)
    agents_end = max((r["end_ns"] for r in agents),default=None)
    done = max(r["end_ns"] for r in events)
    finish = max(r["last_ns"] for r in events)
    check(done+final_audit<=elapsed,"audit outside process")
    for r in events:
        fields(r,"final state or clocks",final=final,agents_last_ns=agents_last,agents_end_ns=agents_end,done_ns=done)
    if loaded:
        a,b,t = [by_name[x] for x in NAMES]
        check(a["begin_ns"]<t["arrival_ns"]<a["first_ns"] and a["end_ns"]<=b["start_ns"],
              "agent order or late arrival")
        if route==FIFO:
            check(b["end_ns"]<=t["start_ns"],"early FIFO chat")
        else:
            check(t["end_ns"]<a["first_ns"],"chat outside agent A prefill")
    peak = 0
    for r in sorted(events,key=lambda x:x["end_ns"]):
        x = r["peak_mlx_bytes"]
        check(type(x) is int and 0<x<=48<<30 and x>=peak,"invalid lifetime MLX peak")
        peak = x
    count = sum(v["emitted"] for v in tasks.values())
    elapsed_to_last = finish-clock
    exact = sum(v["score"]["exact"] for v in tasks.values())
    return dict(tasks=tasks,processed=sum(v["processed"] for v in tasks.values()),emitted=count,
                exact=exact,all_visible=all(v["visible_ns"] is not None for v in tasks.values()),
                agent_last_ns=None if agents_last is None else agents_last-clock,
                agent_end_ns=None if agents_end is None else agents_end-clock,
                finish_ns=elapsed_to_last,return_ns=done-clock,final_audit_ns=final_audit,
                sum_post_token_ns=sum(v["post_token_ns"] for v in tasks.values()),
                exact_per_minute=exact*60e9/elapsed_to_last,peak_mlx_bytes=peak),done+final_audit


def process(ctx,plan,pin,i,r,prior,seen,refs,owners):
    classic = ctx[0]["classic"]
    keys = {"pin","index","trace","events","started_ns","ended_ns","elapsed_ns","swap_before","swap_after"}
    check(type(r) is dict and set(r)==keys and set(r["trace"])==H["TRACE"],"process evidence fields")
    classic["fields"](r,"process registration",index=i,pin=pin)
    start,end,elapsed = (r[k] for k in ("started_ns","ended_ns","elapsed_ns"))
    check(type(start) is type(end) is type(elapsed) is int and prior<start<end and
          0<elapsed<=640_000_000_000,"wrong process times or order")
    a,b,trace = r["swap_before"],r["swap_after"],r["trace"]
    check(type(a) is type(b) is int and a==b and a>=0,"swap activity")
    classic["fields"](trace,"power or clock",power_start="AC Power",power_end="AC Power",
                      elapsed_s=elapsed*1e-9,wall_s=(end-start)*1e-9,swapouts=0)
    info,last = service(ctx,plan,i,r["events"],elapsed,refs,owners)
    proc = classic["process"](trace,command(plan["n"],i),plan["binary_sha256"],last*1e-9)
    samples = digest(encode(trace["samples"]))
    check(proc["samples"] and samples not in seen,"missing or duplicated process samples")
    seen.add(samples)
    return dict(proc,**info,peak_swapped_or_compressed_bytes=max(
        t["rows"]["TOTAL"]["swapped_or_compressed_bytes"] for t in trace["samples"]))


def policy(classic,runs):
    memory = classic["memory"](runs)
    visible = all(p["all_visible"] for p in runs)
    correct = all(p["tasks"][TICKET]["score"]["exact"] for p in runs if TICKET in p["tasks"])
    coverage = memory["sampled_below_12_gib"] is True and memory["missed_polls"]==0
    return dict(processes=len(runs),memory=memory,visible=visible,chat_correct=correct,
                complete_sampling_and_below_limit=coverage,eligible=visible and correct and coverage)


def pair(runs,i,j):
    fifo,yielded = runs[i],runs[j]
    left,right = (r["tasks"][TICKET]["visible_ns"] for r in (fifo,yielded))
    saved = left-right if None not in (left,right) else None
    finish,other = fifo["finish_ns"],yielded["finish_ns"]
    return dict(fifo=i,yielding=j,fifo_visible_ns=left,yield_visible_ns=right,chat_visible_saved_ns=saved,
                earlier=saved is not None and saved>0,
                fifo_last_ns=finish,yield_last_ns=other,completion_delta_ns=other-finish,
                completion_ratio=other/finish,within_ten_percent=other*10<=finish*11,
                agents_last_delta_ns=yielded["agent_last_ns"]-fifo["agent_last_ns"],
                return_delta_ns=yielded["return_ns"]-fifo["return_ns"])


def analyze(ctx,plan,pin,records):
    check(0<len(records)<=10,"wrong number of processes")
    classic = ctx[0]["classic"]
    refs,seen,owners,runs = {},set(),{},[]
    prior = 0
    for i,r in enumerate(records):
        runs.append(process(ctx,plan,pin,i,r,prior,seen,refs,owners))
        prior = r["ended_ns"]
    report = dict(n=plan["n"],completed=len(runs),complete=len(runs)==10,release_qualified=False,
                  memory=classic["memory"](runs),runs=runs)
    if len(runs)<10:
        return report
    controls = {name:runs[k+3]["tasks"][name] for k,name in enumerate(NAMES)}
    scores = [t["score"] for t in controls.values()]
    count = sum(t["emitted"] for t in controls.values())
    check(all(p["emitted"]==count for p in runs[6:]),"different demand")
    evidence = {"controls":policy(classic,runs[:6]),"fifo":policy(classic,[runs[6],runs[9]]),
                "yield":policy(classic,[runs[7],runs[8]])}
    contrasts = [pair(runs,i,j) for i,j in PAIRS]
    passed = all(t["eligible"] for t in evidence.values()) and all(
        p["earlier"] and p["within_ten_percent"] for p in contrasts)
    report.update(fresh_quality=dict(requests=3,exact=sum(t["exact"] for t in scores),
                                     fields=sum(len(t["correct"]) for t in scores),
                                     correct=sum(sum(t["correct"].values()) for t in scores)),
                  controls=dict(forced_ids=192,natural_ids=count,forced_tail_ids=192-count,
                                matched_prefix_ids=count,natural_counts={k:t["emitted"] for k,t in controls.items()}),
                  loaded_matched_ids=4*count,loaded_matched_caches=12,policies=evidence,pairs=contrasts,
                  provisional_screen_passed=passed,
                  scope="Natural output includes the first ordinary stop, capped at 64. Timed completion ends "
                        "at the final emitted ID across all three requests. Calls on one serial reader include "
                        "prior in-call audits. The final repeat audit is separate. No p95 or concurrency claim.")
    return report


def run(ctx,args):
    check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1" and
          shutil.disk_usage(args.root).free>10<<30,"serial queue and free disk required")
    root,i = args.root,args.index
    plan = load(root,args.pin,ctx)
    P["verify_inputs"](root,i)
    past = P["records"](root,ctx[0],i)
    if past:
        analyze(ctx,plan,args.pin,past)
    P["sources"](args.repo,P["LIVE"],P["HOST"])
    driver = ctx[0]["chat"]["load_driver"]()
    check(P["inspect"](ctx,args)==plan["binary_sha256"],"different binary")
    with (root/f"{i:02}.started").open("xb") as f:
        f.write((args.pin+"\n").encode())
    r = P["capture"](driver,args,plan)
    check(P["inspect"](ctx,args)==plan["binary_sha256"],"binary drift")
    data = encode(r)
    with (root/f"{i:02}.json").open("xb") as f:
        f.write(data)
    result = analyze(ctx,plan,args.pin,past+[r])
    p = result["runs"][-1]
    return dict(index=i,sha256=digest(data),sampled_peak_bytes=p["sampled_peak_bytes"],
                missed=p["missed_polls"],emitted=p["emitted"],verified_processes=result["completed"])


def calculate(root,pin,ctx):
    plan = load(root,pin,ctx)
    records = P["records"](root,ctx[0],10)
    report = analyze(ctx,plan,pin,records)
    check(report["complete"],"incomplete study")
    files = {f"{i:02}.json":digest(encode(r)) for i,r in enumerate(records)}
    return report,dict(schema=1,pin=pin,files=files,report_sha256=digest(encode(report)))


def replay(root,stamp,ctx):
    raw = read(root,"registry.json",stamp)
    result,index = calculate(root,ctx[0]["parse"](raw)["pin"],ctx)
    check(raw==encode(index) and read(root,"verified.json")==encode(result),"report or registry changed")
    check({p.name for p in root.iterdir()}==set(index["files"])|{"registry.json","verified.json","plan.json"},
          "unexpected public artifact")
    return result


def seal(root,out,pin,ctx):
    check(not out.exists() and not out.is_symlink(),"new destination required")
    P["verify_inputs"](root,10)
    result,index = calculate(root,pin,ctx)
    stamp = digest(encode(index))
    out.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)/"sealed"
        folder.mkdir(mode=0o700)
        for name,h in dict(index["files"],**{"plan.json":pin}).items():
            (folder/name).write_bytes(read(root,name,h))
        (folder/"registry.json").write_bytes(encode(index))
        (folder/"verified.json").write_bytes(encode(result))
        replay(folder,stamp,ctx)
        folder.rename(out)
    return stamp


def main():
    p = ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="action",required=True)
    for mode in ("init","run","seal","replay"):
        cmd = modes.add_parser(mode)
        cmd.add_argument("root",type=Path)
        cmd.add_argument("--repo",type=Path,default=ROOT)
        cmd.add_argument("--tokenizer",type=Path,required=True)
        if mode in ("init","run"):
            for key in ("binary","fixtures","model"):
                cmd.add_argument("--"+key,type=Path,required=True)
        if mode=="init":
            cmd.add_argument("--n",type=int,required=True,choices=tuple(H["CAP"]))
            cmd.add_argument("--probe-repo",type=Path)
        elif mode=="replay":
            cmd.add_argument("--stamp",required=True)
        else:
            cmd.add_argument("--pin",required=True)
            if mode=="run":
                cmd.add_argument("index",type=int,choices=range(10))
            else:
                cmd.add_argument("output",type=Path)
    args = p.parse_args()
    ctx = context(args.repo,args.tokenizer)
    if args.action=="init":
        print(register(ctx,args))
    elif args.action=="run":
        print(json.dumps(run(ctx,args),sort_keys=True))
    elif args.action=="seal":
        print(seal(args.root,args.output,args.pin,ctx))
    else:
        print(json.dumps(replay(args.root,args.stamp,ctx),sort_keys=True,indent=2,allow_nan=False))


if __name__=="__main__":
    os.umask(0o077)
    try:
        main()
    except (OSError,KeyError,TypeError,ValueError,IndexError,ArithmeticError,subprocess.SubprocessError) as exc:
        raise SystemExit("Stop check failed ("+type(exc).__name__+")") from None
