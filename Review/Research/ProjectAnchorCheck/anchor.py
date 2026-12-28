"""Register and replay a fixed shared prefix with separately balanced private chunks."""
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
    raise SystemExit("Collector changed")
P = runpy.run_path(str(PILOT))
A = P["A"]
check,encode,digest,read = (P[k] for k in ("check","encode","digest","read"))
ROW,LIMIT,RESERVE,SLOT,pitch = (A[k] for k in ("ROW","LIMIT","RESERVE","SLOT","pitch"))
BASE,CHAT,B,C = CASES = A["CASES"]
EVENT = A["EVENT"]|{"profile","chunks","executed_chunks"}
REVISION = "750bd6dbc71e3d26e3e38ed661273488d3b94786"
NATIVE = "82d8912dcdd2e958caf30e944cdc3c0aa3ca28a434ba1c12e5d7da3afb9c9b92"
COUNT = 10


def command(n,i):
    route = ("anchor-original" if i<4 else "anchor-fresh" if i<8 else
             "anchor-bc" if i==8 else "anchor-cb")
    names = [CASES[i%4]] if i<8 else [BASE,CHAT,B,C] if i==8 else [BASE,CHAT,C,B]
    return [route,f"{n}-{i:02}",*names]


def balanced(rows):
    count = (rows+2047)//2048
    width = (rows+count-1)//count
    return [min(width,rows-j) for j in range(0,rows,width)]


def geometry(case,n,i):
    """Compute boundaries without reading reported chunks or reusing the native planner."""
    name,m = case["name"],case["length"]
    cap = case["project_tokens"]
    check(cap==(0 if name==CHAT else A["CAP"][n]),"unexpected grant")
    ordinary = [] if name==CHAT else balanced(m-1)
    public = [] if name==CHAT else balanced(cap)
    stable = [] if name==CHAT else public+balanced(m-1-cap)
    check((ordinary==stable)==(name!=B),"wrong changed case")
    enabled = i>=8 and name!=CHAT
    reused = cap if enabled and name in (B,C) else 0
    if reused:
        check(case["project"]=="orchard" and case["common_tokens"]==cap,"unauthorized overlap")
    chunks = ordinary if i<4 else stable
    executed = chunks[len(public):] if reused else chunks
    check(name==CHAT or sum(executed)==m-1-reused,"uncovered positions")
    return dict(profile="balanced" if i<4 else "balanced_private",
                chunks=chunks,executed_chunks=executed,reuse_enabled=enabled,reused=reused)


def admission(case,shape,held):
    creating = case["name"]==BASE and shape["reuse_enabled"]
    shared = case["project_tokens"] if creating else shape["reused"]
    candidate = pitch(shared) if creating else 0
    chunk = 2048*ROW if creating else 0
    tail = pitch(case["length"]+64-shared)
    extra = candidate+max(chunk,tail)
    peak = held+extra
    required = peak+(0 if case["name"]==CHAT else RESERVE)
    check(required<=LIMIT,"cannot admit this request")
    return dict(limit=LIMIT,page=16384,held=held,shared_rows=shared,chunk=chunk,tail=tail,
                candidate=candidate,reserve=RESERVE,extra=extra,peak=peak,required=required)


def cases(ctx,n):
    return {r["name"]:r for r in ctx[2]["cases"] if r["size"]==n}


def make_plan(ctx,n,binary):
    reg,_,_,files = ctx
    check(type(n) is int and n in A["CAP"] and A["receipt"](binary),"wrong identity")
    data = cases(ctx,n)
    commands = [command(n,i) for i in range(COUNT)]
    schedules = [[geometry(data[k],n,i) for k in cmd[2:]] for i,cmd in enumerate(commands)]
    identity = reg["registration"](binary)
    execution = identity["execution"]
    return dict(schema=1,n=n,source_base=P["PROBE"],probe_revision=REVISION,probe_sources_sha256=NATIVE,
                build_mode="anchored",binary_sha256=binary,inputs_sha256=reg["INPUTS"],
                checkpoint_sha256=identity["checkpoint_sha256"],device=reg["classic"]["HOST"],
                execution=dict(balanced=execution,balanced_private=execution+"-research-balanced-private-v1"),
                scripts=dict(driver=digest(Path(__file__).read_bytes()),collector=PILOT_PIN,audit=P["AUDIT"],
                             generator=P["GEN"],replay_helpers=P["LIB"],measurement_helpers=P["HOST"]),
                fixtures={k:digest(v) for k,v in files.items()},commands=commands,schedules=schedules,
                page=16384,row_bytes=ROW,limit_bytes=LIMIT,chat_reserve_bytes=RESERVE,max_tokens=64,
                clocks="Relative to process spawn, monotonic ns, 640 seconds maximum. AC, no swapouts.",
                comparison="Compare all served IDs and active KV to separately balanced fresh controls. "
                "B alone may differ from the old controls. Record all differences including after stop. "
                "Reversed service is a state check. Queue waiting and owner release time are unknown.")


def native_sources(repo):
    dirs = ("Research/ProjectSession","Sources/OscillaEngine","Apps/BaselineBench/Sources/OscillaSessionKit")
    paths = ["scripts/project/build.sh"]+[str(p.relative_to(repo)) for d in dirs for p in (repo/d).rglob("*")
            if p.is_file() and p.suffix in {".h",".hpp",".swift",".mm",".cpp",".metal"}]
    hashes = {p:digest(read(repo,p)) for p in paths}
    check(digest(encode(hashes)[:-1])==NATIVE,"different anchored probe sources")


def register(ctx,args):
    P["sources"](args.repo,P["LIVE"],P["HOST"])
    native_sources(args.probe_repo or args.repo.resolve().parent/"project-anchored")
    raw = encode(make_plan(ctx,args.n,P["inspect"](ctx,args)))
    args.root.mkdir(mode=0o700,parents=True,exist_ok=True)
    check(not args.root.is_symlink() and not any(args.root.iterdir()),"new folder required")
    with (args.root/"plan.json").open("xb") as f:
        f.write(raw)
    return digest(raw)


def load(root,pin,ctx):
    raw = read(root,"plan.json",pin)
    plan = ctx[0]["parse"](raw)
    check(raw==encode(make_plan(ctx,plan["n"],plan["binary_sha256"])),"registration drift")
    return plan


def difference(tok,old,new,before,after):
    def visible(r):
        ids = r["ids"]
        k = next((j for j,v in enumerate(ids) if v in (151643,151645)),len(ids))
        return ids[:k],ids[k] if k<len(ids) else None,tok.decode(ids[:k],skip_special_tokens=True).strip()
    a,eos_a,text_a = visible(old)
    b,eos_b,text_b = visible(new)
    changed = [j for j,(x,y) in enumerate(zip(old["ids"],new["ids"],strict=True)) if x!=y]
    first = changed[0] if changed else None
    keys = before["correct"]
    return dict(chunks_changed=old["chunks"]!=new["chunks"],matched_ids=64-len(changed),
                first_different_id_index=first,cache_identical=old["cache_sha256"]==new["cache_sha256"],
                first_different_ids=None if first is None else [old["ids"][first],new["ids"][first]],
                first_difference_after_both_stops=first is not None and first>max(len(a),len(b)),
                before_stop_ids_identical=a==b,visible_text_identical=text_a==text_b,
                before_stop_counts=[len(a),len(b)],stop_ids=[eos_a,eos_b],
                gained=[k for k in keys if after["correct"][k] and not before["correct"][k]],
                lost=[k for k in keys if before["correct"][k] and not after["correct"][k]],
                original=before,anchored=after)


def actions(ctx,n,i,events,elapsed,fresh,cache_owners,contrasts):
    reg,tok = ctx[:2]
    classic = reg["classic"]
    data = cases(ctx,n)
    route,label,*names = command(n,i)
    check(type(events) is list and len(events)==len(names),"missing or extra requests")
    prefix,sizes,branches = 0,{},{}
    last_end,mlx,items = 0,0,[]
    for j,(name,r) in enumerate(zip(names,events,strict=True)):
        check(type(r) is dict and set(r)==EVENT,"wrong request schema")
        c,slot = data[name],str(SLOT[name])
        shape = geometry(c,n,i)
        alloc = admission(c,shape,prefix+sum(sizes.values()))
        classic["fields"](r,"dispatch or memory",schema=1,route=route,run=label,size=n,sequence=j,
                          action="serve",case=name,slot=SLOT[name],length=c["length"],prompt_sha256=c["sha256"],
                          owner_denied=True,before=branches,active_tokens=c["length"]+63,admission=alloc,**shape)
        score = A["quality"](classic,tok,c,r["ids"])
        start,first,visible,last,end = (r[k] for k in A["CLOCKS"])
        check(all(type(t) is int for t in (start,first,last,end)) and last_end<start<first<last<=end<=elapsed,
              "bad request clocks")
        if score["visible"]:
            check(type(visible) is int and first<=visible<=end,"visible clock")
            if visible>last:
                check(not classic["verify"]["score"](tok,r["ids"][:-1],c)["visible"],"late visibility")
        else:
            check(visible is None,"unexpected visible event")
        last_end = end
        peak = r["peak_mlx_bytes"]
        check(type(peak) is int and 0<peak<=48<<30 and peak>=mlx,"invalid lifetime peak")
        mlx = peak
        h = r["cache_sha256"]
        check(A["receipt"](h) and cache_owners.setdefault(h,name)==name,"active digest on unrelated input")
        profile = shape["profile"]
        if i<8:
            check((profile,name) not in fresh,"duplicate fresh control")
            if i>=4:
                old,prior_score = fresh["balanced",name]
                delta = difference(tok,old,r,prior_score,score)
                check(name==B or (delta["matched_ids"]==64 and delta["cache_identical"]),
                      "unchanged shape differs from original")
                contrasts[name] = delta
            fresh[profile,name] = r,score
        else:
            base,_ = fresh["balanced_private",name]
            classic["fields"](r,"anchored fresh mismatch",ids=base["ids"],cache_sha256=base["cache_sha256"])
        prefix += alloc["candidate"]
        sizes[slot],branches[slot] = alloc["tail"],h
        classic["fields"](r,"wrong branch or capacity",after=branches,allocated_bytes=prefix+sum(sizes.values()))
        items.append(dict(case=name,profile=profile,processed=c["length"]-shape["reused"],
                          retained_bytes=r["allocated_bytes"],active_kv_bytes=r["active_tokens"]*ROW,
                          requirement_bytes=alloc["required"],reused=shape["reused"],
                          evaluated_chunks=len(shape["executed_chunks"]),action_ns=end-start,first_ns=first-start,
                          visible_ns=None if visible is None else visible-start,last_ns=last-start,score=score))
    return items


def process(ctx,plan,pin,i,record,previous,samples,fresh,cache_owners,contrasts):
    n = plan["n"]
    classic = ctx[0]["classic"]
    keys = {"pin","index","trace","events","started_ns","ended_ns","elapsed_ns","swap_before","swap_after"}
    check(type(record) is dict and set(record)==keys and set(record["trace"])==A["TRACE"],"record schema")
    classic["fields"](record,"wrong process",index=i,pin=pin)
    start,end,elapsed = (record[k] for k in ("started_ns","ended_ns","elapsed_ns"))
    check(type(start) is type(end) is type(elapsed) is int and previous<start<end and
          0<elapsed<=640_000_000_000,"overlap or duration")
    a,b = record["swap_before"],record["swap_after"]
    check(type(a) is type(b) is int and a==b and a>=0,"swap drift")
    trace,events = record["trace"],record["events"]
    classic["fields"](trace,"power or time",power_start="AC Power",power_end="AC Power",swapouts=b-a,
                      elapsed_s=elapsed*1e-9,wall_s=(end-start)*1e-9)
    items = actions(ctx,n,i,events,elapsed,fresh,cache_owners,contrasts)
    proc = classic["process"](trace,command(n,i),plan["binary_sha256"],events[-1]["end_ns"]*1e-9)
    signature = digest(encode(trace["samples"]))
    check(proc["samples"] and signature not in samples,"missing or repeated process samples")
    samples.add(signature)
    proc.update(actions=items,peak_mlx_bytes=events[-1]["peak_mlx_bytes"],
                peak_swapped_or_compressed_bytes=max(t["rows"]["TOTAL"]["swapped_or_compressed_bytes"]
                                                      for t in trace["samples"]),
                processed=sum(t["processed"] for t in items),active_ns=sum(t["action_ns"] for t in items),
                largest_requirement_bytes=max(t["requirement_bytes"] for t in items))
    if i>=8:
        proc.update(pair_active_ns=sum(t["action_ns"] for t in items[2:]),
                    pair_processed=sum(t["processed"] for t in items[2:]))
    return proc


def ready_model(ctx,n,i):
    """Independent of any measured policy timings. Replay the previous CPU ledger."""
    index = cases(ctx,n)
    held,prefix,total,denied = {},0,0,0
    for action,name,enable in A["expected"](n,i):
        if action=="release_all":
            prefix,held = 0,{}
        elif action=="release_b":
            del held[1]
        else:
            c = index[name]
            alloc,reused = A["projection"](n,c,enable,prefix,prefix+sum(held.values()))
            check((alloc["required"]>LIMIT)==(action=="defer"),"incorrect modeled refusal")
            if action=="defer":
                denied += 1
                continue
            prefix += alloc["candidate"]
            held[SLOT[name]] = alloc["tail"]
            total += c["length"]-reused
    return dict(processed=total,deferrals=denied)


def summarize(scores):
    return dict(queries=len(scores),strict=sum(t["exact"] for t in scores),
                fields=sum(len(t["correct"]) for t in scores),correct=sum(sum(t["correct"].values()) for t in scores))


def analyze(ctx,plan,pin,records):
    n = plan["n"]
    check(0<len(records)<=COUNT,"invalid process count")
    fresh,cache_owners,contrasts,samples,runs = {},{},{},set(),[]
    prior = 0
    for i,item in enumerate(records):
        runs.append(process(ctx,plan,pin,i,item,prior,samples,fresh,cache_owners,contrasts))
        prior = item["ended_ns"]
    memory = ctx[0]["classic"]["memory"](runs)
    result = dict(n=n,completed=len(runs),complete=len(runs)==COUNT,release_qualified=False,
                  runs=runs,memory=memory,original_vs_anchored=contrasts)
    if not result["complete"]:
        return result
    bc,cb = [r["events"][-1] for r in records[8:]]
    check(bc["after"]==cb["after"] and set(bc["after"])=={"0","1","2"} and
          bc["allocated_bytes"]==cb["allocated_bytes"],"different end states")
    full = sum(t["processed"] for t in runs[4:8])
    for p in runs[8:]:
        check(full-p["processed"]==2*A["CAP"][n],"unexpected repeated work")
    strict = all(d["cache_identical"] and d["matched_ids"]==64 for d in contrasts.values())
    quality = {profile:summarize([fresh[profile,name][1] for name in CASES])
               for profile in ("balanced","balanced_private")}
    result.update(quality=quality,matching_loaded_ids=512,matching_loaded_caches=8,
                  loaded_end_states_equal=True,final_allocated_bytes=bc["allocated_bytes"],
                  original_equivalent_on_four_cases=strict,
                  sampled_memory_gate=memory["missed_polls"]==0 and memory["sampled_below_12_gib"] is True,
                  measured_work=dict(fresh_processed=full,each_loaded_processed=runs[8]["processed"],
                                     repeated_rows_avoided=full-runs[8]["processed"],
                                     bc_pair_active_ns=runs[8]["pair_active_ns"],
                                     cb_pair_active_ns=runs[9]["pair_active_ns"]),
                  previous_policy_model=dict(fifo=ready_model(ctx,n,4),bypass=ready_model(ctx,n,5)),
                  scope="Active serial calls include in-call auditing. Opposite orders test the same final state. "
                        "The previous queue policy is token accounting only, with different release points. "
                        "No owner waiting, interactive delay or release claim. Resident samples can miss peaks.")
    return result


def run(ctx,args):
    check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1" and
          shutil.disk_usage(args.root).free>10<<30,"serial lock and free disk required")
    root,i = args.root,args.index
    plan = load(root,args.pin,ctx)
    P["verify_inputs"](root,i)
    prior = P["records"](root,ctx[0],i)
    if prior:
        analyze(ctx,plan,args.pin,prior)
    P["sources"](args.repo,P["LIVE"],P["HOST"])
    driver = ctx[0]["chat"]["load_driver"]()
    check(P["inspect"](ctx,args)==plan["binary_sha256"],"binary drift")
    with (root/f"{i:02}.started").open("xb") as f:
        f.write((args.pin+"\n").encode())
    row = P["capture"](driver,args,plan)
    check(P["inspect"](ctx,args)==plan["binary_sha256"],"binary drift after measurement")
    data = encode(row)
    with (root/f"{i:02}.json").open("xb") as f:
        f.write(data)
    result = analyze(ctx,plan,args.pin,prior+[row])
    last = result["runs"][-1]
    return dict(index=i,sha256=digest(data),sampled_peak_bytes=last["sampled_peak_bytes"],
                missed=last["missed_polls"],processed=last["processed"],verified_processes=result["completed"])


def calculate(root,pin,ctx):
    plan = load(root,pin,ctx)
    items = P["records"](root,ctx[0],COUNT)
    result = analyze(ctx,plan,pin,items)
    check(result["complete"],"missing processes")
    files = {f"{i:02}.json":digest(encode(row)) for i,row in enumerate(items)}
    return result,dict(schema=1,pin=pin,files=files,report_sha256=digest(encode(result)))


def replay(root,stamp,ctx):
    raw = read(root,"registry.json",stamp)
    result,index = calculate(root,ctx[0]["parse"](raw)["pin"],ctx)
    check(raw==encode(index) and read(root,"verified.json")==encode(result),"report or manifest changed")
    check({p.name for p in root.iterdir()}==set(index["files"])|{"registry.json","verified.json","plan.json"},
          "unexpected public artifact")
    return result


def seal(root,out,pin,ctx):
    check(not out.exists() and not out.is_symlink(),"new package folder required")
    P["verify_inputs"](root,COUNT)
    result,index = calculate(root,pin,ctx)
    stamp = digest(encode(index))
    out.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)/"evidence"
        folder.mkdir(mode=0o700)
        for name,h in dict(index["files"],**{"plan.json":pin}).items():
            (folder/name).write_bytes(read(root,name,h))
        (folder/"registry.json").write_bytes(encode(index))
        (folder/"verified.json").write_bytes(encode(result))
        replay(folder,stamp,ctx)
        folder.rename(out)
    return stamp


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action",required=True)
    for mode in ("init","run","seal","replay"):
        p = modes.add_parser(mode)
        p.add_argument("root",type=Path)
        p.add_argument("--repo",type=Path,default=ROOT)
        p.add_argument("--tokenizer",type=Path,required=True)
        if mode in ("init","run"):
            for flag in ("binary","fixtures","model"):
                p.add_argument("--"+flag,type=Path,required=True)
        if mode=="init":
            p.add_argument("--n",type=int,choices=tuple(A["CAP"]),required=True)
            p.add_argument("--probe-repo",type=Path)
        elif mode=="replay":
            p.add_argument("--stamp",required=True)
        else:
            p.add_argument("--pin",required=True)
            if mode=="run":
                p.add_argument("index",type=int,choices=range(COUNT))
            else:
                p.add_argument("output",type=Path)
    args = parser.parse_args()
    ctx = P["context"](args.repo,args.tokenizer)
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
        raise SystemExit("Anchored check failed ("+type(exc).__name__+")") from None
