"""Preregister and replay the synthetic M5 Pro paired-block attention study.

Run from pbench, with ADJ pointing to Research/ProjectAdjacent and OUT a
fresh private folder. The queue owner supplies both flags to build and run.

    python3 -I -B -S "$ADJ/adjacent.py" stage .
    bash adjacentprobe/build.sh
    PIN=$(python3 -I -B -S "$ADJ/adjacent.py" register . "$OUT")
    python3 -I -B -S "$ADJ/adjacent.py" run . "$OUT" --pin "$PIN"
    python3 -I -B -S "$ADJ/adjacent.py" replay "$OUT" --pin "$PIN"

The CPU-only API replay(out, pin, evidence=None) requires only the records
folder and checkout. See README.md for semantics, pins and rejection rules.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import time
from types import FunctionType


HERE = Path(__file__).resolve().parent
GENERATOR = "04aca0d9fd841bc48d3947b115438dc36d9a6475137ff4491e1464083107a61b"
RECEIPT = "92a38c742dc3acc9f6f96e49044de9d0ee83110b7829be8d83ab8f8ca117d689"
SOURCE = "c08a3289ee4edb9aacfdf0ef18e23a26a5fcea2d936610934fd9e52ce3522203"
if sha256((HERE/"sources.py").read_bytes()).hexdigest() != GENERATOR:
    raise ValueError("Changed adjacent generator")
gen = runpy.run_path(str(HERE/"sources.py"))
check, read, digest, encode = (gen[k] for k in ("check","read","digest","encode"))
METHODS, ROUNDS, PROBE = (gen[k] for k in ("METHODS","ROUNDS","PROBE"))
OBJECTS = gen["OBJECTS"]
JOURNAL = read(HERE/"journal.json")
check(digest(JOURNAL)==RECEIPT and json.loads(JOURNAL)["source"]==SOURCE
      and json.loads(JOURNAL)["object_set"]==digest(encode(OBJECTS)), "Changed static journal")
for key, pin in gen["SCRIPTS"].items():
    check(digest(read(gen["SRC"]/key))==pin, "Changed study input "+key)
api = runpy.run_path(str(gen["SRC"]/"m5_next_verify.py"))
parse = api["parse"]
ORDER = tuple(i for pair in ROUNDS for i in pair)
# Keep the original strict field, RAM, method order, timing and finite-word
# checks. Only the number and order of methods differ for this experiment.
_original = api["inspect"]
inspect = FunctionType(_original.__code__, dict(_original.__globals__, ORDER=ORDER))
CASES = list(api["attention_cases"](False))
TIMEOUT = 360


def write(path, raw):
    with path.open("xb") as fp:
        fp.write(raw)


def generated(parent):
    files = gen["generate"](parent)
    meta = files["manifest.json"]
    check(meta==JOURNAL, "Wrong source stage")
    return files


def stage(root):
    files = generated(root/"sourcem5attnl")
    folder = root/PROBE
    folder.mkdir(mode=0o700)
    for key, data in files.items():
        write(folder/key, data)
    return RECEIPT


def layout(manifest, executable, objects):
    check(digest(encode(manifest))==RECEIPT, "Stage receipt drift")
    check(objects==OBJECTS, "Unexpected objects")
    check(all(type(x) is str and x!="0"*64 and re.fullmatch(r"[0-9a-f]{64}",x)
              for x in [executable,*objects.values()]), "Invalid executable or object hash")
    return dict(schema=1, stage_sha256=RECEIPT, stage=manifest, executable=executable, objects=objects,
                driver=digest(read(Path(__file__))), device=api["M5"], ram_bytes=48<<30,
                phase="full", methods=METHODS, pairs=ROUNDS, cases=[dict(**p,**g) for p,g in CASES],
                host_timeout_s=TIMEOUT, power="AC Power", permitted_swapouts=0,
                scope="Synthetic two adjacent query blocks, share complete history slabs only",
                arithmetic="Same resident converter, ordered QK, exp2, PV. Causal MLX BF16 oracle.",
                coverage="18 raw shapes, every dense K/V word, 3 short selector declines and MLX fallbacks",
                gate=dict(n=32704, shapes=15, minimum_pct=10, statistic="sum of 8-sample medians",
                          require_all_shapes_finite_and_bf16_exact=True),
                clock="completed host ns including conversion, attention, dispatch and synchronization")


def inputs(root):
    folder = root/PROBE
    check(folder.is_dir() and not folder.is_symlink(), "Unexpected stage path")
    files = generated(root/"sourcem5attnl")
    check(all(read(folder/k)==v for k,v in files.items()), "Staged input changed")
    objects = {p.name:digest(read(p)) for p in (root/"lib").glob("*.o")}
    executable = folder/"bench"
    check(os.access(executable,os.X_OK), "Expected executable bench")
    return encode(layout(parse(files["manifest.json"]),digest(read(executable)),objects))


def register(root,out):
    plan = inputs(root)
    out.mkdir(mode=0o700,parents=True)
    records = out/"records"
    records.mkdir(mode=0o700)
    write(records/"plan.json",plan)
    return digest(plan)


def status():
    power = subprocess.check_output(["/usr/bin/pmset","-g","batt"],text=True,timeout=10)
    vmstat = subprocess.check_output(["/usr/bin/vm_stat"],text=True,timeout=10)
    entries = re.findall(r"^Swapouts:\s+(\d+)",vmstat,re.M)
    check(len(entries)==1,"Missing swap-out counter")
    return power.splitlines()[0].split("'")[1],int(entries[0])


def run(root,out,pin):
    check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1", "Serial queue required")
    records = out/"records"
    plan = inputs(root)
    check(not records.is_symlink() and {p.name for p in records.iterdir()}=={"plan.json"} and digest(plan)==pin
          and read(records/"plan.json")==plan, "Wrong registration or reused run")
    start_power, before = status()
    check(start_power=="AC Power","AC power required")
    samples = records/"samples.jsonl"
    with samples.open("xb") as stream:
        start,wall = time.monotonic_ns(),time.time_ns()
        subprocess.run([root/PROBE/"bench","full"],cwd=root,stdin=subprocess.DEVNULL,
                       stdout=stream,check=True,timeout=TIMEOUT)
        elapsed,observed = time.monotonic_ns()-start,time.time_ns()-wall
    end_power, after = status()
    check(inputs(root)==plan, "Sources or executable changed during the trial")
    clock = dict(elapsed_ns=elapsed,wall_ns=observed,start_power=start_power,end_power=end_power,
                 swapouts=after-before,samples_sha256=digest(read(samples)),registration=pin)
    write(records/"clock.json",encode(clock))


def summarize(raw,clock,pin):
    check(type(clock) is dict and set(clock)=={"samples_sha256","registration","elapsed_ns","wall_ns",
          "start_power","end_power","swapouts"} and clock["samples_sha256"]==digest(raw)
          and clock["registration"]==pin and clock["start_power"]==clock["end_power"]=="AC Power"
          and type(clock["swapouts"]) is int and clock["swapouts"]==0
          and all(type(clock[k]) is int and 0<clock[k]<=TIMEOUT*10**9 for k in ("elapsed_ns","wall_ns"))
          and abs(clock["elapsed_ns"]-clock["wall_ns"])<500_000_000, "Unverified run or interrupted clock")
    lines = raw.splitlines()
    check(len(lines)==len(CASES)==18 and raw.endswith(b"\n"), "Need all 18 complete shapes")
    rows, failures = [], []
    fallback = words = elapsed = 0
    for line,(pos,geo) in zip(lines,CASES):
        record = parse(line)
        dense = 2048*(pos["start"]+pos["m"])
        short = geo["values"] if pos["n"]==8192 else 0
        proof = dict(geo,source=SOURCE,unsupported_checks=13,kv_words=dense,short_fallback_words=short)
        row = inspect(record,pos,proof,"full",api["M5"],METHODS,failures)
        rows.append(row)
        fallback += short
        words += dense
        elapsed += sum(sum(v) for v in row["times"].values())
    check(elapsed < clock["elapsed_ns"],"Reported timings exceed elapsed run")
    details = {}
    for n,count in ((8192,3),(32704,15)):
        chosen = [r for r in rows if r["n"]==n]
        check(len(chosen)==count,"Wrong length coverage")
        summary = api["summarize"](chosen,METHODS)
        summary.pop("faster_than_both")
        summary.pop("vs_adjacent")
        details[str(n)] = summary
    # Twice each median keeps the threshold exact, including equality
    # and half-nanosecond medians. Every long history occurs once per layer.
    long = [r for r in rows if r["n"]==32704]
    totals = [sum(sum(sorted(r["times"][method])[3:5]) for r in long) for method in METHODS]
    signal = 10*totals[1] <= 9*totals[0]
    return dict(synthetic=True,eligible_for_release=False,methods=METHODS,source=SOURCE,
                shapes=len(rows), trials=len(rows)*len(ORDER), pairs=len(rows)*len(ROUNDS),
                unsupported_checks=13*len(rows), short_fallbacks=3, short_fallback_words=fallback,
                kv_words=words, attention_words_per_pass=sum(r["values"] for r in rows),
                exact=not failures, failures=failures, lengths=details, minimum_long_saving_pct=10,
                advance_to_first_reads=signal and not failures,
                by_shape=[{k:v for k,v in row.items() if k!="times"} for row in rows],
                elapsed_s=clock["elapsed_ns"]/1e9, swapouts=0, power=clock["start_power"],
                scope="Synthetic, synchronized host ns including KV expansion. MLX allocation increments "
                      "exclude process footprint. Short shapes validate the selector and kernel only.")


def replay(out,pin,evidence=None):
    records = Path(out)/"records"
    check(not records.is_symlink() and records.is_dir()
          and {p.name for p in records.iterdir()}=={"plan.json","clock.json","samples.jsonl"}
          and all(not p.is_symlink() and p.is_file() and 0<p.stat().st_size<=2**20
                  for p in records.iterdir()),
          "Expected one complete registered trial")
    files = {p.name:read(p) for p in records.iterdir()}
    plan = files["plan.json"]
    check(digest(plan)==pin,"Wrong registration receipt")
    registered = parse(plan)
    check(type(registered) is dict and set(registered)>={"stage","executable","objects"},
          "Missing build proof")
    check(encode(layout(registered["stage"],registered["executable"],registered["objects"]))==plan,
          "Registration drift")
    receipt = digest(encode({k:digest(v) for k,v in files.items()}))
    check(evidence is None or receipt==evidence,"Evidence drift")
    return dict(summarize(files["samples.jsonl"],parse(files["clock.json"]),pin),
                registration=pin,evidence_sha256=receipt)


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
        report = replay(args.out,args.pin,getattr(args,"evidence",None))
        print(json.dumps(report,indent=2,allow_nan=False))
        if not report["exact"]:
            raise SystemExit("DISQUALIFIED   BF16 mismatch or nonfinite output")
