"""Single-use synthetic M5 Pro attention screen. Replay is independent of MLX and the SDK."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
RECEIPT = "6c6aa8b2de993555b5ded8064a92743dbdbc0c072792c22283880d6a6ea0e11e"
MAPPING = "441f0dc6546c3292473aca28d1c05642dce6b413eb1d40b740e6bd7a7b478f77"


def local(name,pin):
    f = HERE/name
    if f.is_symlink() or sha256(f.read_bytes()).hexdigest()!=pin:
        raise ValueError("Changed probe "+name)
    return f


JOURNAL = local("journal.json",RECEIPT).read_bytes()
journal = json.loads(JOURNAL)
SOURCE = journal["source"]
mapping = runpy.run_path(str(local("mapping.py",MAPPING)))
gen = runpy.run_path(str(local("sources.py",journal["generator"])))
adj = gen["adj"]
check, digest, encode, read, PROBE, METHODS, ROUNDS, OBJECTS = (
    gen[k] for k in ("check","digest","encode","read","PROBE","METHODS","ROUNDS","OBJECTS"))
CASES, ORDER, api, inspect, parse, TIMEOUT = (
    adj[k] for k in ("CASES","ORDER","api","inspect","parse","TIMEOUT"))
check([(p["n"],p["start"],p["m"],g["capacity"]) for p,g in CASES]==list(mapping["cases"]()),
      "Synthetic and integer schedules disagree")
PROOF = mapping["proof"]()
CAP = 12<<30


def generated(parent):
    data = gen["generate"](parent)
    check(data["manifest.json"]==JOURNAL,"Different staged source")
    return data


def inherit(name,**bindings):
    # Give each frozen function its own globals. Retain the original
    # exclusive files, source and binary verification, sampler and timeout.
    fn = adj[name]
    shared = dict(PROBE=PROBE,METHODS=METHODS,RECEIPT=RECEIPT,SOURCE=SOURCE,
                  __file__=str(HERE/"panels.py"),generated=generated)
    return FunctionType(fn.__code__,dict(fn.__globals__,**shared,**bindings),name,fn.__defaults__)


_layout = inherit("layout")


def layout(manifest,executable,objects):
    plan = _layout(manifest,executable,objects)
    plan.update(scope="Synthetic two 16-row query panels in each SIMD group. Only fully visible slabs.",
                arithmetic="Immutable NAX RHS, two ordered accumulators, separate original causal drains",
                proof=PROOF,proof_sha256=MAPPING,budget_sha256=mapping["BUDGET"])
    plan["gate"].update(order_check="strictly faster sum of medians in both order strata",
                        fallback_count=3,unsupported_checks=18*18,
                        mlx_active_exclusive_limit=CAP,allow_promotion=False)
    return plan


def twice(rows,indices):
    def middle(row,method):
        v = sorted(row["times"][method][i] for i in indices)
        k = len(v)//2
        return v[k-1]+v[k]
    a,b = [sum(middle(r,m) for r in rows) for m in METHODS]
    return dict(resident_x2_ns=a,paired_x2_ns=b,saved_pct=100*(a-b)/a,
                faster=b<a,at_least_ten_percent=10*b<=9*a)


def summarize(raw,clock,pin):
    check(type(clock) is dict and set(clock)=={"samples_sha256","registration","elapsed_ns","wall_ns",
          "start_power","end_power","swapouts"} and clock["samples_sha256"]==digest(raw)
          and clock["registration"]==pin and clock["start_power"]==clock["end_power"]=="AC Power"
          and type(clock["swapouts"]) is int and clock["swapouts"]==0
          and all(type(clock[k]) is int and 0<clock[k]<=TIMEOUT*10**9 for k in ("elapsed_ns","wall_ns"))
          and abs(clock["elapsed_ns"]-clock["wall_ns"])<500_000_000,"Invalid or interrupted run")
    lines = raw.splitlines()
    check(len(lines)==len(CASES)==18 and raw.endswith(b"\n"),"Missing shape")
    rows,failures = [],[]
    fallback = elapsed = peak = 0
    for line,(pos,geo) in zip(lines,CASES):
        dense = (pos["start"]+pos["m"])*2048
        short = geo["values"] if pos["n"]==8192 else 0
        record = parse(line)
        proof = dict(geo,source=SOURCE,unsupported_checks=18,kv_words=dense,short_fallback_words=short)
        row = inspect(record,pos,proof,"full",api["M5"],METHODS,failures)
        rows.append(row)
        fallback += short
        peak = max(peak,max(record["mlx_peak_active"]))
        elapsed += sum(sum(v) for v in row["times"].values())
    check(elapsed<clock["elapsed_ns"],"Durations exceed run")
    lengths = {}
    for n in (8192,32704):
        stats = api["summarize"]([r for r in rows if r["n"]==n],METHODS)
        del stats["vs_paired"],stats["faster_than_both"]
        lengths[str(n)] = stats
    long = [r for r in rows if r["n"]==32704]
    totals = twice(long,range(8))
    orders = {METHODS[k]+"_first":twice(long,[i for i,order in enumerate(ROUNDS) if order[0]==k])
              for k in (0,1)}
    passed = (totals["at_least_ten_percent"] and all(v["faster"] for v in orders.values())
              and peak<CAP and not failures)
    return dict(synthetic=True,eligible_for_release=False,source=SOURCE,methods=METHODS,
                shapes=len(rows),trials=len(rows)*len(ORDER),pairs=len(rows)*len(ROUNDS),
                unsupported_checks=18*len(rows),short_fallbacks=3,short_fallback_words=fallback,
                kv_words=PROOF["kv_words"],attention_words_per_pass=PROOF["output_words"],
                exact=not failures,failures=failures,lengths=lengths,minimum_long_saving_pct=10,
                max_mlx_active=peak,mlx_active_below_cap=peak<CAP,
                long_totals=totals,long_by_order=orders,advance_to_first_reads=passed,
                by_shape=[{k:v for k,v in row.items() if k!="times"} for row in rows],
                elapsed_s=clock["elapsed_ns"]/1e9,swapouts=0,power=clock["start_power"],
                proxy_if_proportional=mapping["sensitivity"](totals["saved_pct"]/100) if passed else None,
                scope="Synchronized host time for conversion and attention. No model, process footprint, "
                      "register occupancy, physical traffic or first-token timing.")


stage = inherit("stage")
inputs = inherit("inputs",layout=layout)
register = inherit("register",inputs=inputs)
run = inherit("run",inputs=inputs)
replay = inherit("replay",layout=layout,summarize=summarize)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode",required=True)
    for name in ("dry","stage","register","run","replay"):
        sub = modes.add_parser(name)
        if name!="replay":
            sub.add_argument("root",type=Path)
        if name not in ("dry","stage"):
            sub.add_argument("out",type=Path)
        if name in ("run","replay"):
            sub.add_argument("--pin",required=True)
        if name=="replay":
            sub.add_argument("--evidence")
    args = parser.parse_args()
    if args.mode=="dry":
        generated(args.root.resolve()/"sourcem5attnl")
        print(RECEIPT)
    elif args.mode=="stage":
        print(stage(args.root.resolve()))
    elif args.mode=="register":
        print(register(args.root.resolve(),args.out))
    else:
        if args.mode=="run":
            run(args.root.resolve(),args.out,args.pin)
        report = replay(args.out,args.pin,getattr(args,"evidence",None))
        print(json.dumps(report,indent=2,sort_keys=True,allow_nan=False))
        if not report["exact"] or not report["mlx_active_below_cap"]:
            raise SystemExit("Numerical or allocator gate failed")
