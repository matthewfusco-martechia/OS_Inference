"""Seal the numeric reclaim study or replay an already redacted package.

No model loads, process launches, Git commands or private credentials.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import tempfile


HERE = Path(__file__).resolve().parent
REGISTRAR = "bc89e365f688f2353e9b749708710ccd421b19bd2451a78c03504e884622c189"
REG = HERE/"register.py"
if REG.is_symlink() or sha256(REG.read_bytes()).hexdigest()!=REGISTRAR:
    raise SystemExit("Changed registration source")
R = runpy.run_path(str(REG))
check,encode,pretty,digest = (R[k] for k in ("check","encode","pretty","digest"))
LIMIT = R["LIMIT"]
TRACE = set(("attempted binary_sha256 command elapsed_s missed power_end power_start sampled_peak_bytes "
             "samples swapouts wall_s").split())
SNAPSHOTS = ("before","after","boundary_before","boundary_after")
FIXED = {"plan.json","registration.json","clocks.jsonl","snapshots.json"}
CAPS = {8192:6144,32704:30660}


def read(root,name,expected=None):
    path = root
    check(not root.is_symlink() and not Path(name).is_absolute(),"unsafe folder")
    for part in Path(name).parts:
        path /= part
        check(part!=".." and not path.is_symlink(),"unsafe file")
    check(path.is_file() and path.stat().st_size<16<<20,"missing or oversized input")
    data = path.read_bytes()
    check(expected is None or digest(data)==expected,"changed input "+name)
    check(not re.search(rb"/(?:Users|home|private|var)/|-----BEGIN |(?:AKIA|ASIA)[A-Z0-9]{16}|@oscilla\.",data),
          "unregistered private content")
    return data


def load(root,pin,lib):
    raw = read(root,"plan.json",pin)
    spec = lib["parse"](raw)
    plan,sidecar = R["plan"](lib,spec["n"],spec["binary_sha256"])
    check(raw==encode(plan) and read(root,"registration.json")==sidecar,"changed plan or sidecar")
    return plan


def phase(plan,run):
    name = run["name"]
    kind = "ceiling" if name.isdigit() else name
    label = f'{plan["n"]}-{kind}'
    return kind,label,(name+"/" if kind=="ceiling" else "")+label


def expected_files(lib,plan):
    files = set(FIXED)
    for run in plan["runs"]:
        kind,label,path = phase(plan,run)
        files.update((path+"/plan.json",path+"/results.jsonl"))
        for i in range(len(lib["classic"]["PHASES"][kind])):
            files.add(f"{path}/{label}-{i:02}.trace.json")
    return files


def collect(root,lib,plan):
    """Keep only schema-checked numeric snapshots. Never copy a stderr stream."""
    result = {}
    check({p.name for p in root.iterdir() if p.name.isdigit()}==
          {t["name"] for t in plan["runs"] if t["name"].isdigit()},"unregistered arm")
    for run in plan["runs"]:
        kind,label,path = phase(plan,run)
        groups = []
        count = len(lib["classic"]["PHASES"][kind])
        for suffix in (".stderr",".trace.json"):
            check({p.name for p in (root/path).glob("*"+suffix)}==
                  {f"{label}-{i:02}"+suffix for i in range(count)},"missing or extra process evidence")
        for i in range(count):
            raw = read(root,f"{path}/{label}-{i:02}.stderr")
            check(len(raw)<8192,"unexpected diagnostic volume")
            rows = [lib["parse"](s) for s in raw.splitlines()]
            check(raw==b"".join(map(encode,rows)),"unexpected diagnostic encoding")
            groups.append(rows)
        result[run["name"]] = groups
    return result


def clocks(raw,lib,plan):
    rows = [lib["parse"](line) for line in raw.splitlines()]
    check(raw==b"".join(map(encode,rows)) and len(rows)==len(plan["runs"]),"incomplete clock record")
    last = 0
    for row,run in zip(rows,plan["runs"],strict=True):
        check(set(row)=={"name","mode","started_ns","ended_ns"} and
              row["name"]==run["name"] and row["mode"]==run["mode"],"wrong arm order")
        a,b = row["started_ns"],row["ended_ns"]
        check(type(a) is type(b) is int and last<a<b,"repeated, reversed or overlapping runs")
        last = b
    return rows


def stable(rows):
    """Include every non-timing field, both live-slot maps and the complete 64 IDs."""
    return encode([{k:v for k,v in row.items() if k!="peak_mlx_bytes" and not k.endswith("_s")} for row in rows])


def baseline(lib,repo,n,tokenizer):
    """Verify the historical trial and all its original same-probe controls."""
    old = repo/"docs/prefill/project-cycle/evidence"/f"ceiling-{n}"
    for name,pin in R["OLD"][n].items():
        read(old,f"{n}-ceiling/"+name,pin)
    plan_pin = R["OLD"][n]["plan.json"]
    report = lib["replay"](old,n,plan_pin,tokenizer)
    registry = lib["parse"](read(old,"registry.json"))
    check(registry["kind"]=="ceiling" and registry["selection"]==[str(n)]
          and registry["plan_sha256"]==plan_pin and registry["input_sha256"]==report["evidence_sha256"]
          and read(old,"verified.json",registry["report_sha256"])==pretty(report),"legacy replay mismatch")
    if n==32704:
        check(report["process"]["sampled_peak_bytes"]==R["OLD_PEAK"],"different original peak")
    sources = {}
    for kind in ("controls","edits","ceiling"):
        data = read(old,f"{n}-{kind}/results.jsonl")
        sources[kind] = [lib["parse"](line) for line in data.splitlines()]
    return sources,report


def window(lib,trace,row):
    start = row["request_from_spawn_s"]
    end = start+row["wall_s"]
    samples = [(lib["classic"]["estimate"](s),s["seconds"]) for s in trace["samples"]
               if start<=s["seconds"]<end]
    peak,when = max(samples,default=(None,None))
    return dict(samples=len(samples),peak_bytes=peak,
                peak_offset_s=None if when is None else when-start,
                above_or_equal=sum(x>=LIMIT for x,t in samples),
                missed=sum(start<=t<end for t in trace["missed"]))


def snapshot(value,row,mode):
    """Counter surprises are findings. Missing or misaligned evidence is invalid."""
    n = row["size"]
    check(type(value) is dict and set(value)==set(SNAPSHOTS)|{
          "schema","mode","matched","authorized","prompt_count","window_ns"},"wrong diagnostic fields")
    fixed = dict(schema=1,mode=mode,matched=row["reused"],authorized=CAPS[n],prompt_count=n)
    check(encode({k:value[k] for k in fixed})==encode(fixed),"wrong mode or edit boundary")
    ns = value["window_ns"]
    check(type(ns) is int and 0<=ns<=row["ttft_s"]*1e9,"invalid clear clock")
    for key in SNAPSHOTS:
        sample = value[key]
        check(type(sample) is dict and set(sample)=={"active","cache"}
              and all(type(x) is int and 0<=x<=48<<30 for x in sample.values())
              and sample["active"]>0,"invalid allocator counters")
    before,after,first,last = (value[k] for k in SNAPSHOTS)
    freed = before["cache"]-after["cache"]
    stable_active = before["active"]==after["active"] and first["active"]==last["active"]
    pool = (freed==0 if mode=="baseline" else after["cache"]==0) and last["cache"]==0
    return dict(value,released_bytes=freed,boundary_released_bytes=first["cache"]-last["cache"],
                active_stable=stable_active,cache_as_expected=pool)


def process(lib,trace,rows,events,run,spec,last,binary):
    classic = lib["classic"]
    check(set(trace)==TRACE and type(events) is list,"unregistered trace or snapshots")
    proc = classic["process"](trace,spec,binary,last)
    check(proc["power"]=="AC Power" and proc["samples"]>0 and proc["elapsed_s"]<=640,
          "power, timeout or process coverage")
    transitions = []
    pending = iter(events)
    for row in rows:
        used = row.get("reused",0)
        partial = row["route"] in ("ceiling","shared") and 0<used<CAPS[row["size"]]
        observation = snapshot(next(pending,None),row,run["mode"]) if partial else None
        view = window(lib,trace,row)
        if partial:
            check(view["samples"]>0,"no sample during partial replacement")
        transitions.append(dict(sequence=row["sequence"],command=row.get("command",row["case"]),
                                state=row.get("state","complete"),reused=row.get("reused"),
                                ttft_s=row["ttft_s"],visible_s=row["visible_s"],wall_s=row["wall_s"],
                                memory=view,allocator=observation))
    check(len(events)==sum(t["allocator"] is not None for t in transitions),"extra snapshot")
    proc["requests"] = transitions
    proc["at_or_above_limit"] = sum(classic["estimate"](s)>=LIMIT for s in trace["samples"])
    times = [0]+[s["seconds"] for s in trace["samples"]]+[proc["elapsed_s"]]
    proc["longest_sample_gap_s"] = max(b-a for a,b in zip(times,times[1:]))
    return proc


def evaluate(root,repo,lib,plan,tokenizer,snapshots):
    n,binary = plan["n"],plan["binary_sha256"]
    classic = lib["classic"]
    old,original = baseline(lib,repo,n,tokenizer)
    check(type(snapshots) is dict and set(snapshots)=={r["name"] for r in plan["runs"]},"wrong diagnostics")
    stamps = clocks(read(root,"clocks.jsonl"),lib,plan)
    phases = [root/f"{n}-{kind}" for kind in ("controls","edits")]
    base = classic["report"](phases,tokenizer)["lengths"][str(n)]
    check(not base["failures"] and not base["missing_fresh"] and base["fresh_cases"]==8
          and base["comparisons"]==base["matching_caches"]==5 and base["matched_ids"]==320,
          "invalid control or edit comparison")
    index = classic["verify"]["fixture"](lib["work"]["tokenizer"](tokenizer),lib["work"]["FROZEN"])
    controls,seen,summary = {},set(),{}
    for run,clock in zip(plan["runs"],stamps,strict=True):
        kind,label,path = phase(plan,run)
        key = run["name"]
        read(root,path+"/plan.json",plan["phases"][kind])
        _,_,probe,rows,traces = classic["load_phase"](root/path,{})
        check(probe==binary and stable(rows)==stable(old[kind]),"output or state differs from original "+key)
        if kind=="ceiling":
            check(len(controls)==8,"missing fresh reference")
            transitions,_ = lib["compare"](n,rows,index,controls)
            for trial,row in zip(transitions,rows,strict=True):
                if trial["state"]=="complete":
                    check((row["visible_s"] is None)==(controls[row["case"]]["visible_s"] is None),
                          "visible response mismatch")
        else:
            controls.update({r["case"]:r for r in rows if r["route"]=="fresh"})
        start,procs = 0,[]
        schedule = classic["PHASES"][kind]
        check(type(snapshots[key]) is list and len(snapshots[key])==len(schedule),"wrong process count")
        for trace,events,spec in zip(traces,snapshots[key],schedule,strict=True):
            take = len(spec)-1
            group = rows[start:start+take]
            start += take
            last = group[-1]["entry_from_spawn_s"]+group[-1]["since_entry_s"]
            procs.append(process(lib,trace,group,events,run,spec,last,binary))
            identity = digest(encode(trace["samples"]))
            check(identity not in seen,"replayed process evidence")
            seen.add(identity)
        matches = [t["allocator"]["matched"] for p in procs for t in p["requests"] if t["allocator"]]
        expected = {"controls":[],"edits":plan["shared_edit_matches"],"ceiling":plan["ceiling_matches"]}[kind]
        check(matches==expected,"unregistered partial edits")
        elapsed = sum(p["elapsed_s"] for p in procs)
        check(elapsed<=(clock["ended_ns"]-clock["started_ns"])*1e-9+.1,"campaign clock too short")
        summary[key] = dict(mode=run["mode"],matched_ids=64*sum(bool(r["ids"]) for r in rows),
                            active_cache_checks=sum(bool(r["ids"]) for r in rows),
                            deferred=sum(r.get("state")=="deferred" for r in rows),
                            phase_memory=classic["memory"](procs),elapsed_s=elapsed,processes=procs)
    raw = lib["parse"](read(repo/"docs/prefill/project-cycle/evidence"/f"ceiling-{n}",
                           f"{n}-ceiling/{n}-ceiling-00.trace.json"))
    target = window(lib,raw,old["ceiling"][8])
    if n==32704:
        check(target["peak_bytes"]==R["OLD_PEAK"] and target["above_or_equal"]==2,"wrong prior interval")
    old_summary = dict(evidence_sha256=original["evidence_sha256"],process=original["process"],
                       dropchat_edit_before=target)
    return dict(schema=1,n=n,reference=old_summary,runs=summary,**decision(plan,summary),
                scope="Serial audited commands with historical and fresh controls. Sampling can miss peaks. "
                      "The pre-tail and first-boundary MLX counters are sequential reads, not process residency. "
                      "Audit work and explicit releases are included. No throughput or release claim.")


def contrast(baseline,clear):
    left,right = baseline["processes"][0],clear["processes"][0]
    phases = []
    for a,b in zip(left["requests"],right["requests"],strict=True):
        check(a["command"]==b["command"] and a["state"]==b["state"],"unmatched phases")
        def delta(field):
            return b[field]-a[field] if a[field] is not None and b[field] is not None else None
        pa,pb = a["memory"]["peak_bytes"],b["memory"]["peak_bytes"]
        phases.append(dict(command=a["command"],sequence=a["sequence"],
                           saved_bytes=pa-pb if pa and pb else None,visible_delta_s=delta("visible_s"),
                           ttft_delta_s=delta("ttft_s"),wall_delta_s=delta("wall_s")))
    return dict(process_saved_bytes=left["sampled_peak_bytes"]-right["sampled_peak_bytes"],
                process_delta_s=right["elapsed_s"]-left["elapsed_s"],phases=phases)


def decision(plan,runs):
    pairs = []
    coverage = all(v["phase_memory"]["missed_polls"]==0 for v in runs.values())
    for i,j in plan["pair_indices"]:
        a,b = runs[f"{i:02}"],runs[f"{j:02}"]
        check(a["mode"]=="baseline" and b["mode"]=="clear","wrong pair direction")
        pair = contrast(a,b)
        target = pair["phases"][8]
        check(target["command"]=="dropchat/edit_before" and target["saved_bytes"] is not None,
              "missing target window")
        views = [v["processes"][0]["requests"][8]["allocator"] for v in (a,b)]
        pair.update(baseline=i,clear=j,target_saved_bytes=target["saved_bytes"],
                    before_cache_bytes=[v["before"]["cache"] for v in views],
                    clear_released_bytes=views[1]["released_bytes"],
                    clear_window_delta_ns=views[1]["window_ns"]-views[0]["window_ns"])
        pairs.append(pair)
    repeated = len(pairs)==2 and all(p["process_saved_bytes"]>0 and p["target_saved_bytes"]>0 for p in pairs)
    below = all(r["phase_memory"]["sampled_peak_bytes"]<LIMIT for r in runs.values() if r["mode"]=="clear")
    consistent = all(t["allocator"]["active_stable"] and t["allocator"]["cache_as_expected"]
                     for v in runs.values() for p in v["processes"] for t in p["requests"] if t["allocator"])
    needed = plan["needed_bytes"]
    enough = all(min(*p["before_cache_bytes"],p["clear_released_bytes"])>=needed for p in pairs)
    if plan["n"]==8192:
        interpretation = "short_diagnostic_only"
    elif not enough:
        interpretation = "insufficient_pre_tail_pool_for_original_excess"
    elif not consistent or not coverage:
        interpretation = "inconsistent_counters_or_incomplete_sampling"
    else:
        interpretation = "capacity_sufficient_only"
    return dict(pairs=pairs,complete_sampling=coverage,all_clear_peaks_below_12_gib=below,
                repeated_peak_savings=repeated,trial_qualified=repeated and below and coverage,
                needed_bytes=needed,allocator_checks_matched=consistent,capacity_check=interpretation,
                causality_established=False,release_qualified=False)


def file_hashes(root,names):
    return {path:digest(read(root,path)) for path in sorted(names)}


def calculate(root,pin,repo,tokenizer):
    lib = R["helpers"](repo)
    plan = load(root,pin,lib)
    files = expected_files(lib,plan)
    hashes = file_hashes(root,files)
    snapshots = lib["parse"](read(root,"snapshots.json"))
    report = evaluate(root,repo,lib,plan,tokenizer,snapshots)
    check(hashes==file_hashes(root,files),"record changed during replay")
    return report,dict(schema=1,verifier=digest(Path(__file__).read_bytes()),pin=pin,
                       files=hashes,report_sha256=digest(pretty(report)))


def replay(root,stamp,tokenizer,repo=R["ROOT"]):
    lib = R["helpers"](repo)
    raw = read(root,"registry.json",stamp)
    info = lib["parse"](raw)
    report,rebuilt = calculate(root,info["pin"],repo,tokenizer)
    check(raw==pretty(rebuilt) and read(root,"verified.json")==pretty(report),"changed registry or display")
    contents = set()
    for p in root.rglob("*"):
        check(not p.is_symlink(),"linked package entry")
        if not p.is_dir():
            contents.add(str(p.relative_to(root)))
    check(contents==set(rebuilt["files"])|{"registry.json","verified.json"},"unexpected archived content")
    return report


def seal(source,out,pin,tokenizer,repo=R["ROOT"]):
    lib = R["helpers"](repo)
    plan = load(source,pin,lib)
    check(not out.exists() and not out.is_symlink(),"choose a new output directory")
    events = collect(source,lib,plan)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)/"package"
        folder.mkdir(mode=0o700)
        for rel in expected_files(lib,plan):
            dest = folder/rel
            dest.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            dest.write_bytes(encode(events) if rel=="snapshots.json" else read(source,rel))
        report,registry = calculate(folder,pin,repo,tokenizer)
        stamp = digest(pretty(registry))
        (folder/"verified.json").write_bytes(pretty(report))
        (folder/"registry.json").write_bytes(pretty(registry))
        replay(folder,stamp,tokenizer,repo)
        folder.rename(out)
    return stamp


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action",required=True)
    for action in ("seal","replay"):
        p = modes.add_parser(action)
        p.add_argument("root",type=Path)
        p.add_argument("--tokenizer",type=Path,required=True)
        p.add_argument("--repo",type=Path,default=R["ROOT"])
        if action=="seal":
            p.add_argument("out",type=Path)
            p.add_argument("--pin",required=True)
        else:
            p.add_argument("--stamp",required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.action=="seal":
            print(seal(args.root,args.out,args.pin,args.tokenizer,args.repo))
        else:
            print(json.dumps(replay(args.root,args.stamp,args.tokenizer,args.repo),indent=2,allow_nan=False))
    except Exception as exc:
        raise SystemExit(str(exc) if isinstance(exc,R["Invalid"]) else "Reclaim check failed ("+type(exc).__name__+")") from None
