"""One M5 resident attention comparison. All replay functions are CPU only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
import time
from types import FunctionType

HERE = Path(__file__).resolve().parent
RECEIPT = "7bc31e119d7250c574df456786203d27645b90dfee6604e5a3c568f0f202e4f0"
BUDGET = "4fc8fa1ac651faafb2c5abbcde1ee3626e71e80530241186263f2a80a2401b27"
CAP = 12 << 30


def checked(path, pin):
    if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError("Changed dependency "+path.name)
    return path


JOURNAL = checked(HERE/"journal.json", RECEIPT).read_bytes()
meta = json.loads(JOURNAL)
SOURCE = meta["source"]
checked(HERE/"Trace.swift.in", meta["capture"])
budget = json.loads(checked(HERE.parent/"ProjectAttentionBudget"/"report.json", BUDGET).read_bytes())
gen = runpy.run_path(str(checked(HERE/"sources.py", meta["generator"])))
check, read, encode, digest, PROBE, METHODS, ROUNDS, OBJECTS, adj = (
    gen[k] for k in ("check","read","encode","digest","PROBE","METHODS","ROUNDS","OBJECTS","adj"))
api, parse, CASES, ORDER, TIMEOUT, write = (adj[k] for k in (
    "api","parse","CASES","ORDER","TIMEOUT","write"))
LIMIT = TIMEOUT * 10**9


def generated(parent):
    files = gen["generate"](parent)
    check(files["manifest.json"] == JOURNAL,"Unregistered probe source")
    return files


def inherit(name, **bindings):
    # Reuse the pinned file/object checks and exclusive creation, with a
    # distinct stage identity. The original harness is never rewritten.
    fn = adj[name]
    env = dict(fn.__globals__, PROBE=PROBE, METHODS=METHODS, RECEIPT=RECEIPT,
               SOURCE=SOURCE, __file__=str(HERE/"stagger.py"), generated=generated)
    return FunctionType(fn.__code__, dict(env, **bindings), name, fn.__defaults__)


def trace_shape(p):
    n, start, m = (p[k] for k in ("n","start","m"))
    slabs = (start+m+31)//32
    head = (start//(2048 if n==8192 else 2044)*7)%40
    return dict(head=head, slabs=slabs, visible=(start+1984)//32,
                fp32_words=(360*slabs+66)*128, route_words=slabs*128, tile_bf16=(m-1984)*128)


def work(p):
    # Valid causal pairs, 128 products each for QK and PV, 40 query heads.
    return 4*128*40*(p["start"]*p["m"]+p["m"]*(p["m"]+1)//2)


_layout = inherit("layout")


def layout(manifest, executable, objects):
    plan = _layout(manifest, executable, objects)
    plan.update(scope="Synthetic resident attention, single unconditional full-slab rendezvous",
                arithmetic="Four independent groups. Identical ordered K16, softmax and masked suffix.",
                trace=[trace_shape(p) for p,_ in CASES], prior_budget=BUDGET,
                progress="18 ordered shapes, audit then 2 warmups and 16 completed observations each")
    plan["gate"].update(both_orders="strictly faster", extra_growth_per_shape_bytes=0,
                        active_peak_exclusive_limit=CAP, fallback_count=3, unsupported_checks=18*18,
                        fp32_trace_words=sum(trace_shape(p)["fp32_words"] for p,_ in CASES),
                        require_whole_reader_afterwards=True, allow_promotion=False)
    return plan


stage = inherit("stage")
inputs = inherit("inputs", layout=layout)
register = inherit("register", inputs=inputs)


def run(root, out, pin):
    check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1","Exclusive queue required")
    records = out/"records"
    plan = inputs(root)
    check(not out.is_symlink() and not records.is_symlink() and digest(plan)==pin
          and {f.name for f in records.iterdir()}=={"plan.json"}
          and read(records/"plan.json")==plan,"Reused or changed registration")
    power, before = adj["status"]()
    check(power=="AC Power","AC required")
    path = records/"samples.jsonl"
    with path.open("xb") as stream:
        start, wall = time.monotonic_ns(), time.time_ns()
        try:
            exitcode = subprocess.run([root/PROBE/"bench","full"], cwd=root, stdin=subprocess.DEVNULL,
                                      stdout=stream, timeout=TIMEOUT).returncode
        except subprocess.TimeoutExpired:
            exitcode = "timeout"
        except OSError:
            exitcode = "launch_error"
        elapsed, observed = time.monotonic_ns()-start, time.time_ns()-wall
    try:
        end, after = adj["status"]()
        final = "AC Power" if end=="AC Power" else "other"
        delta = after-before
    except (ValueError, IndexError, OSError, subprocess.SubprocessError):
        final, delta = "unknown", None
    try:
        unchanged = inputs(root)==plan
    except (ValueError, OSError):
        unchanged = False
    clock = dict(elapsed_ns=elapsed, wall_ns=observed, start_power=power, end_power=final,
                 swapouts=delta, samples_sha256=digest(read(path)), registration=pin,
                 exit=exitcode, unchanged=unchanged)
    write(records/"clock.json", encode(clock))


def check_clock(clock, raw, pin):
    if clock is None:
        return ["interrupted"]
    api["fields"](clock, "clock", ("elapsed_ns","wall_ns","end_power","swapouts","exit","unchanged"),
                  start_power="AC Power", registration=pin, samples_sha256=digest(raw))
    code, elapsed, wall = clock["exit"], clock["elapsed_ns"], clock["wall_ns"]
    check((type(code) is int and -128<=code<=255 or code in ("timeout","launch_error"))
          and type(elapsed) is type(wall) is int and elapsed>0
          and type(clock["unchanged"]) is bool and clock["end_power"] in ("AC Power","unknown","other")
          and (type(clock["swapouts"]) is int or
               (clock["swapouts"] is None and clock["end_power"]=="unknown")),"Bad clock")
    return [reason for reason, ok in (
        ("exit", code==0), ("source",clock["unchanged"]), ("power",clock["end_power"]=="AC Power"),
        ("swap",clock["swapouts"]==0), ("time", elapsed<=LIMIT and wall>0 and abs(wall-elapsed)<500_000_000))
        if not ok]


def totals(rows, indices):
    def twice(values):
        times = sorted(values[i] for i in indices)
        return sum(times[len(indices)//2-1:len(indices)//2+1])
    a,b = [sum(twice(row["times"][m]) for row in rows) for m in METHODS]
    ops = sum(work(row) for row in rows)
    return dict(resident_x2_ns=a,staggered_x2_ns=b, saved_pct=100*(a-b)/a,
                faster=b<a,at_least_ten_percent=10*b<=9*a,
                useful_ops=ops, useful_tops=[ops/(500*t) for t in (a,b)])


def describe(long, growth):
    all_pairs = totals(long,range(8))
    orders = {name+"_first":totals(long,[i for i,pair in enumerate(ROUNDS) if pair[0]==j])
              for j,name in enumerate(METHODS)}
    passed = all_pairs["at_least_ten_percent"] and all(r["faster"] for r in orders.values()) and not growth
    scale = all_pairs["saved_pct"]/100 * budget["ac_current_s"]/budget["dictionary_profile_s"]
    # Two accounting scenarios. Neither bounds the true critical path.
    projected = {k:v*scale for k,v in budget["combined_with_converter_s"].items()}
    return dict(long_totals=all_pairs, long_by_order=orders, extra_growth_shapes=growth,
                advance_to_first_reads=passed, scenario_saved_s_if_proportional=projected)


def analyze(raw, clock, pin, partial=False):
    issues = check_clock(clock,raw,pin)
    cut = raw.rfind(b"\n")+1
    clean = bool(clock is not None and clock["exit"]==0)
    check((clock is not None or partial) and (cut==len(raw) or (not clean and partial)),
          "Missing clock or partial event")
    events = iter(map(parse,raw[:cut].splitlines()))
    progress = dict(started=0,shapes=0,kv_words=0,fp32_words=0,route_words=0,
                    short_fallback_words=0,unsupported_checks=0,output_words=0,
                    completed_timed_samples=0,timed_ns=0,converter_only_ns=0,peak=0)
    rows, growth = [], []
    expected = "start"
    failure = None

    def take(event, varying=(), **fixed):
        nonlocal expected
        expected = event
        r = next(events)
        api["fields"](r,event,varying,event=event,**fixed)
        for k in varying:
            check(type(r[k]) is int and r[k]>=0,"Bad "+event+" "+k)
        if "ns" in r:
            check(0<r["ns"]<=LIMIT,"Invalid interval")
        if "peak" in r:
            check(0<r["peak"]<=48<<30,"Invalid allocator counter")
            progress["peak"]=max(progress["peak"],r["peak"])
        return r

    class Rejected(Exception):
        pass

    def exact(r, bounds):
        nonlocal failure
        check(all(r[k]<=v for k,v in bounds.items()),"Count out of bounds")
        if any(r[k] for k in bounds) or r.get("peak",0)>=CAP:
            failure = dict(shape=progress["started"]-1,observed=r)
            raise Rejected

    try:
        for pos,geo in CASES:
            take("start", source=SOURCE, phase="full", methods=METHODS, device=api["M5"],
                 ram_bytes=48<<30, **pos, **geo)
            progress["started"]+=1
            end = pos["start"]+pos["m"]
            dense = take("dense",("ns","diff"),words=2048*end)
            progress["converter_only_ns"]+=dense["ns"]
            exact(dense,dict(diff=dense["words"]))
            progress["kv_words"]+=dense["words"]
            short = geo["values"] if pos["n"]==8192 else 0
            take("guards", unsupported=18, short=short)
            progress["short_fallback_words"]+=short
            progress["unsupported_checks"]+=18
            z=trace_shape(pos)
            r=take("trace",("resident_diff","staggered_diff","bad32","bad_route","nonfinite","peak"),**z)
            check(r["peak"] >= 2*4*(z["fp32_words"]+z["route_words"]),"Missing trace storage")
            exact(r,dict(resident_diff=z["tile_bf16"], staggered_diff=z["tile_bf16"],
                         bad32=z["fp32_words"], nonfinite=z["fp32_words"], bad_route=z["route_words"]))
            for k in ("fp32_words","route_words"):
                progress[k]+=z[k]
            limit=dict(diff=geo["values"],bad=geo["values"])
            for name in METHODS:
                exact(take("warm",("diff","bad","peak"),method=name),limit)
            times = {name:[] for name in METHODS}
            extra = [0,0]
            for i,j in enumerate(ORDER):
                name = METHODS[j]
                r=take("sample",("ns","diff","bad","before","peak"),trial=i,method=name)
                check(r["peak"] >= r["before"] + 2*geo["values"], "Missing output allocation")
                extra[j]=max(extra[j],r["peak"]-r["before"])
                progress["completed_timed_samples"]+=1
                progress["timed_ns"]+=r["ns"]
                exact(r,limit)
                times[name].append(r["ns"])
            if extra[1]>extra[0]:
                growth.append(dict(**pos,delta_bytes=extra[1]-extra[0]))
            progress["shapes"]+=1
            progress["output_words"]+=geo["values"]
            rows.append(dict(**pos,times=times,peak_growth_bytes=dict(zip(METHODS,extra)),
                             converter_only_ns=dense["ns"]))
        take("done")
        expected = "exit"
    except StopIteration:
        check(not clean, "Unreported early exit")
        issues.append("interrupted_at_"+expected)
    except Rejected:
        check(not clean,"Ignored validation failure")
        issues.append("mismatch_or_memory_at_"+expected)
    sentinel=object()
    check(next(events,sentinel) is sentinel,"Extra records after stop")
    if clock is not None:
        check(progress["timed_ns"]+progress["converter_only_ns"] < clock["elapsed_ns"],
              "Claimed work exceeds process time")
    good = not issues
    result = dict(complete=good,synthetic=True,promotion=False,eligible_for_release=False,
                  advance_to_first_reads=False,progress=progress,failures=issues,
                  first_failure=failure,by_shape=rows,clock=clock,trailing_bytes=len(raw)-cut)
    if good:
        check(progress["shapes"]==18 and cut==len(raw),"Missing shapes")
        long=[r for r in rows if r["n"]==32704]
        check(len(long)==15 and sum(map(work,long))*39==budget["ops"],"Attention work drift")
        result.update(describe(long,growth))
    return result


def replay(out,pin,evidence=None,partial=False):
    records=Path(out)/"records"
    check(not records.is_symlink() and records.is_dir(),"Missing archive")
    names={p.name for p in records.iterdir()}
    essential={"plan.json","samples.jsonl"}
    check(names==essential|{"clock.json"} or (partial and names==essential),"Unexpected records")
    files={}
    for f in records.iterdir():
        check(not f.is_symlink() and f.is_file() and f.stat().st_size<=1<<20,"Bad archive leaf")
        files[f.name]=read(f)
    check(digest(files["plan.json"])==pin,"Wrong plan pin")
    plan=parse(files["plan.json"])
    check(type(plan) is dict and set(plan)>={"stage","executable","objects"}
          and encode(layout(plan["stage"],plan["executable"],plan["objects"]))==files["plan.json"],
          "Different registration")
    stamp=digest(encode({k:digest(v) for k,v in files.items()}))
    check(evidence is None or stamp==evidence,"Different evidence")
    clock=parse(files["clock.json"]) if "clock.json" in files else None
    check("clock.json" not in names or type(clock) is dict,"Invalid clock")
    return dict(analyze(files["samples.jsonl"],clock,pin,partial),pin=pin,evidence_sha256=stamp)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest="mode",required=True)
    for label in ("dry","stage","register","run","replay"):
        sub=modes.add_parser(label)
        if label!="replay":
            sub.add_argument("root",type=Path)
        if label not in ("dry","stage"):
            sub.add_argument("out",type=Path)
        if label in ("run","replay"):
            sub.add_argument("--pin",required=True)
        if label=="replay":
            sub.add_argument("--evidence",required=True)
            sub.add_argument("--partial",action="store_true")
    # A killed run can leave samples without a closing clock. Seal only
    # for diagnostic replay. This never dispatches nor resumes the run.
    sub=modes.add_parser("seal")
    sub.add_argument("out",type=Path)
    sub.add_argument("--pin",required=True)
    args=p.parse_args()
    if args.mode=="dry":
        generated(args.root.resolve()/"sourcem5attnl")
        print(RECEIPT)
    elif args.mode=="stage":
        print(stage(args.root.resolve()))
    elif args.mode=="register":
        print(register(args.root.resolve(),args.out))
    else:
        launch=args.mode=="run"
        if launch:
            run(args.root.resolve(),args.out,args.pin)
        report=replay(args.out,args.pin,getattr(args,"evidence",None),
                      args.mode in ("seal","run") or args.partial)
        print(json.dumps(report,indent=2,sort_keys=True,allow_nan=False))
        if not report["complete"] and (launch or (args.mode=="replay" and not args.partial)):
            raise SystemExit("Stopped diagnostic. Preserve all records.")
