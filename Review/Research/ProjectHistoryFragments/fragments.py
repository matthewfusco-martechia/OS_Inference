"""Model-free M5 Pro fragment-ABI screen. Replay needs only the offline checkout and records."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
RECEIPT = "c48e98517c1b68d3d147d87235d712972aa4732d340378c154f7ca863c1eda07"
MAPPING = "2e0f25bb2e4d96db4921b6b27d14984a0b7b7af95c930699e2809498b2b24ae5"


def local(path,pin):
    p = HERE/path
    data = p.read_bytes()
    if p.is_symlink() or sha256(data).hexdigest()!=pin:
        raise ValueError("Changed history study "+path)
    return data


JOURNAL = local("journal.json",RECEIPT)
journal = json.loads(JOURNAL)
SOURCE = journal["source"]
local("sources.py",journal["generator"])
local("audit.swift",journal["staged"]["FragmentAudit.swift"])
local("mapping.py",MAPPING)
mapping = runpy.run_path(str(HERE/"mapping.py"))
gen = runpy.run_path(str(HERE/"sources.py"))
adj = gen["adj"]
check, digest, encode, read, PROBE, METHODS, ROUNDS, OBJECTS = (
    gen[k] for k in ("check","digest","encode","read","PROBE","METHODS","ROUNDS","OBJECTS"))
CASES, ORDER, api, inspect, parse = (adj[k] for k in ("CASES","ORDER","api","inspect","parse"))
check([(p["n"],p["start"],p["m"],g["capacity"]) for p,g in CASES]==list(mapping["cases"]()),
      "Driver does not match integer proof")
PROOF = mapping["prove"]()


def generated(parent):
    data = gen["generate"](parent)
    check(data["manifest.json"]==JOURNAL, "Stage digest mismatch")
    return data


def inherit(name, **bindings):
    """Reuse the pinned single-use path, clocks, object proof and evidence envelope."""
    fn = adj[name]
    shared = dict(PROBE=PROBE, METHODS=METHODS, RECEIPT=RECEIPT, SOURCE=SOURCE,
                  __file__=str(HERE/"fragments.py"), generated=generated)
    return FunctionType(fn.__code__,dict(fn.__globals__, **shared, **bindings),name,fn.__defaults__)


_base_layout = inherit("layout")


def layout(manifest,executable,objects):
    plan = _base_layout(manifest,executable,objects)
    plan.update(scope="Synthetic 32-row history fragments in complete old slabs only",
                arithmetic="Original BF16 conversion, QK and PV reductions, causal mask and MLX oracle",
                coverage="18 shapes, host inverse and alignment, dense K/V, 3 short selector bypasses",
                proof=PROOF, proof_sha256=MAPPING, prior_budget_sha256=mapping["BUDGET"])
    plan["gate"].update(order_check="strictly faster in each of the two order strata",
                        inverse_words=PROOF["words"], converted_fragment_words=PROOF["packed_words"],
                        fallback_count=3, aligned_planes=72, unsupported_checks=18*18,
                        allow_promotion=False)
    return plan


def twice_medians(rows, rounds):
    # Sum of medians in half-nanoseconds. Every length in a stratum has an
    # even number of pairs, so the gate including equality is integer exact.
    def twice(row,method):
        x = sorted(row["times"][method][i] for i in rounds)
        j = len(x)//2
        return x[j-1]+x[j]
    a,b = [sum(twice(r,m) for r in rows) for m in METHODS]
    return dict(resident_x2_ns=a, fragments_x2_ns=b, saved_pct=100*(a-b)/a,
                faster=b<a, at_least_ten_percent=10*b<=9*a)


def summarize(raw,clock,pin):
    check(type(clock) is dict and set(clock)=={"samples_sha256","registration","elapsed_ns","wall_ns",
          "start_power","end_power","swapouts"} and clock["samples_sha256"]==digest(raw)
          and clock["registration"]==pin and clock["start_power"]==clock["end_power"]=="AC Power"
          and type(clock["swapouts"]) is int and clock["swapouts"]==0
          and all(type(clock[k]) is int and 0<clock[k]<=adj["TIMEOUT"]*10**9 for k in ("elapsed_ns","wall_ns"))
          and abs(clock["elapsed_ns"]-clock["wall_ns"])<500_000_000, "Unverified run or interrupted clock")
    lines = raw.splitlines()
    check(len(lines)==len(CASES)==18 and raw.endswith(b"\n"), "Missing shape")
    rows, failures = [], []
    fallback = elapsed = 0
    for line,(pos,geo) in zip(lines,CASES):
        dense = (pos["start"]+pos["m"])*2048
        short = geo["values"] if pos["n"]==8192 else 0
        proof = dict(geo,source=SOURCE,unsupported_checks=18,kv_words=dense,short_fallback_words=short,
                     inverse_words=dense,aligned_planes=4,fragment_words=pos["start"]//32*65536,
                     seam_rows=pos["start"]%32)
        row = inspect(parse(line),pos,proof,"full",api["M5"],METHODS,failures)
        rows.append(row)
        fallback += short
        elapsed += sum(sum(v) for v in row["times"].values())
    check(elapsed<clock["elapsed_ns"],"Durations exceed run")
    lengths = {}
    for n in (8192,32704):
        subset = [r for r in rows if r["n"]==n]
        stats = api["summarize"](subset,METHODS)
        del stats["vs_fragments"],stats["faster_than_both"]
        lengths[str(n)] = stats
    long = [r for r in rows if r["n"]==32704]
    totals = twice_medians(long,range(8))
    orders = {METHODS[first]+"_first":twice_medians(long,[i for i,pair in enumerate(ROUNDS) if pair[0]==first])
              for first in (0,1)}
    passes = totals["at_least_ten_percent"] and all(o["faster"] for o in orders.values()) and not failures
    return dict(synthetic=True, eligible_for_release=False, source=SOURCE, methods=METHODS,
                shapes=len(rows), trials=len(rows)*len(ORDER), pairs=len(rows)*len(ROUNDS),
                unsupported_checks=18*len(rows), short_fallbacks=3, short_fallback_words=fallback,
                kv_words=PROOF["words"], inverse_words=PROOF["words"], aligned_planes=len(rows)*4,
                fragment_words=PROOF["packed_words"], attention_words_per_pass=sum(r["values"] for r in rows),
                exact=not failures, failures=failures, lengths=lengths, minimum_long_saving_pct=10,
                long_totals=totals, long_by_order=orders, advance_to_first_reads=passes,
                by_shape=[{k:v for k,v in row.items() if k!="times"} for row in rows],
                elapsed_s=clock["elapsed_ns"]/1e9, swapouts=0, power=clock["start_power"],
                proxy_if_proportional=mapping["sensitivity"](totals["saved_pct"]/100) if passes else None,
                scope="Host intervals include converter, attention and synchronization. "
                      "No model, process footprint, bandwidth or first-token observation.")


stage = inherit("stage")
inputs = inherit("inputs",layout=layout)
register = inherit("register",inputs=inputs)
run = inherit("run",inputs=inputs)
replay = inherit("replay",layout=layout,summarize=summarize)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode",required=True)
    for name in ("stage","register","run","replay"):
        sub = modes.add_parser(name)
        if name!="replay":
            sub.add_argument("root",type=Path)
        if name!="stage":
            sub.add_argument("out",type=Path)
        if name in ("run","replay"):
            sub.add_argument("--pin",required=True)
        if name=="replay":
            sub.add_argument("--evidence")
    args = parser.parse_args()
    if args.mode=="stage":
        print(stage(args.root.resolve()))
    elif args.mode=="register":
        print(register(args.root.resolve(),args.out))
    else:
        if args.mode=="run":
            run(args.root.resolve(),args.out,args.pin)
        result = replay(args.out,args.pin,getattr(args,"evidence",None))
        print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))
        if not result["exact"]:
            raise SystemExit("Nonfinite or mismatched BF16 output")
