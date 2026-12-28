"""Register, launch once or replay the two-shape M5 square descriptor test.

    python3 -I -B -S "$SQUARE/run.py" DEST --init
    python3 -I -B -S "$SQUARE/run.py" DEST --pin PIN --run
    python3 -I -B -S "$SQUARE/run.py" DEST --pin PIN [--evidence SHA]

Only --run uses the coordinator's already locked M5. CPU replay can use a
checkout with the three recorded files alone in DEST/records.
"""
from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import os
from pathlib import Path
import re
import runpy
from statistics import median
import subprocess
import time


HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]/"scripts/first_read"
PINS = {
    "project_collective_run.py":"b93d492305f7d5a97bef8bd69eeeaaec7fa05a93256b2a0a847d4c78b1421ba6",
    "project_hot_run.py":"69afe84d2c1476fc38058ba286d42369d07e3d410d7697b3b31d89770981c13a",
    "backend_verify.py":"cddb9b80b200096698c8719f2710032de17416c541a9feace028c576745d048d",
}
STAGE = "e8f86c802866730fd7ac672a538ac9858eef0cecb6da72ed391872448d59d8e7"
MANIFEST = "bba92dd86a5032d6b8d9ed104eb1842ff9a32a13a60d586eb34de4a2cc962e3e"
MSL = "3c5ff6ae7acb1cba44aaa615ef955e214da155ad2b91759515c46ab72b06c81e"
if (sha256((HERE/"stage.py").read_bytes()).hexdigest()!=STAGE or
        any(sha256((SRC/k).read_bytes()).hexdigest()!=v for k,v in PINS.items())):
    raise ValueError("Changed arithmetic study dependencies")
gen = runpy.run_path(str(HERE/"stage.py"))
check,encode,digest,settings,order,methods = (gen[k] for k in
    ("check","encode","digest","settings","ORDER","METHODS"))
prior = runpy.run_path(str(SRC/"project_collective_run.py"))
parse,dyadic = prior["parse"],prior["dyadic"]
hot = prior["base"]
# First two records of collective-01. Each binds the eight unique 64-row
# FP32 outputs produced by the installed helper on mixed-exponent inputs.
ORACLE = {
    "proj5120":"8feda9e70a8b23ac1bd3e55727588d01aac51858a71f9dc65f9f2deb2f94ce9b",
    "down17408":"158f393b5c1707858c8a0547516bd6cd8e943d9f9b18785cf48ecdbbe45e2590",
}
PRIOR = "d9b4faca9743efcd924371d7f4a9c31e4fe3a196f945b0776da3172c33c074e0"
BUDGET = "3eae1ef9208aea805d1ffb4aa12747dd2a864cd16a936f42338575ae85eb9258"
# Upper projection-only scenario for the 30% target rounded up to .01.
CENTI_TOPS = {8192:4466,32704:5449}
MIN_WINS = 6


def weights(n):
    return {k:v for k,v in hot["useful_ops"](n,True).items() if k in ORACLE}


def read(path):
    check(path.is_file() and not path.is_symlink(),"Expected regular file "+path.name)
    return path.read_bytes()


def layout(binary):
    check(hot["is_sha"](binary) and binary!="0"*64,"Wrong binary SHA-256")
    return dict(schema=1,binary=binary,manifest=MANIFEST,metal=MSL,device="Apple M5 Pro",
                ram_bytes=48<<30,power="AC Power",swapouts=0,settings=settings(),dependencies=PINS,
                files={k:digest(read(HERE/k)) for k in ("run.py","stage.py","square.metal")},
                dyadic="exact CPU eighths",prior_trials_sha256=PRIOR,mixed_helper=ORACLE,
                gate=dict(min_wins_per_shape=MIN_WINS,both_medians_faster=True,
                          all_words_exact=True,rate_centi_tops=CENTI_TOPS,
                          budget_sha256=BUDGET,projection_ops={n:weights(n) for n in CENTI_TOPS}))


def plan(root):
    gen["sdk_check"]()
    raw = read(root/"manifest.json")
    check(digest(raw)==MANIFEST, "Wrong stage")
    files = {k:read(root/k) for k in parse(raw)["staged"]}
    check(digest(files["hot.metal"])==MSL and encode(gen["manifest"](files))==raw,
          "Changed staged program or SDK")
    check(os.access(root/"bench",os.X_OK),"Build required")
    return encode(layout(digest(read(root/"bench"))))


def register(root):
    data = plan(root)
    folder = root/"records"
    folder.mkdir(mode=0o700)
    with (folder/"plan.json").open("xb") as fp:
        fp.write(data)
    return digest(data)


def clock(label):
    source = subprocess.check_output(["/usr/bin/pmset","-g","batt"],text=True,timeout=10)
    return {label+"_power":source.splitlines()[0].split("'")[1],label+"_unix":time.time(),
            label+"_uptime_s":time.monotonic()}


def swapouts():
    src = subprocess.check_output(["/usr/bin/vm_stat"],text=True,timeout=10)
    counts = re.findall(r"^Swapouts:\s+(\d+)",src,re.M)
    check(len(counts)==1,"Missing swap counter")
    return int(counts[0])


def execute(root,pin):
    check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1","Serial M5 queue required")
    folder = root/"records"
    before = plan(root)
    check(digest(before)==pin and read(folder/"plan.json")==before and
          {p.name for p in folder.iterdir()}=={"plan.json"},"Changed or used registration")
    initial = swapouts()
    times = clock("start")
    check(times["start_power"]=="AC Power","AC required")
    path = folder/"trials.jsonl"
    with path.open("xb") as out:
        subprocess.run(["./bench"],cwd=root,stdin=subprocess.DEVNULL,stdout=out,check=True,timeout=180)
    times.update(clock("end"),swapouts=swapouts()-initial,trials_sha256=digest(read(path)))
    check(plan(root)==before,"Changed executable or sources during test")
    with (folder/"clock.json").open("xb") as fp:
        fp.write(encode(times))


def sample(row,s):
    name = s["name"]
    count = (len(order)+6)*4096*s["groups"]
    expected = dict(name=name,source=MSL,device="Apple M5 Pro",ram_bytes=48<<30,
                    dyadic=dyadic(64,s["k"]),mixed=ORACLE[name],checked_words=count)
    check(type(row) is dict and set(row)==set(expected)|{"trials"}
          and all(type(row[k]) is type(v) and row[k]==v for k,v in expected.items()),
          "Unexpected shape, control digest or coverage")
    trials = row["trials"]
    check(type(trials) is list and len(trials)==len(order),"Incomplete pairs")
    for t,m in zip(trials,order):
        check(type(t) is list and len(t)==3 and all(type(x) is int for x in t)
              and t[0]==m and 0<t[1]<=t[2],"Wrong order or duration")
    timings = {}
    for i,method in enumerate(methods):
        gpu = [g for m,g,_ in trials if m==i]
        host = [h for m,_,h in trials if m==i]
        timings[method] = dict(median_gpu_ns=median(gpu),median_host_ns=median(host),
                               range_gpu_ns=[min(gpu),max(gpu)],
                               useful_tops=s["useful_ops_per_dispatch"]/median(gpu)/1000)
    pairs = [{m:g for m,g,_ in trials[j:j+2]} for j in range(0,len(order),2)]
    a,b = [timings[m]["median_gpu_ns"] for m in methods]
    return dict(timings,checked_words=count,wins=sum(t[1]<t[0] for t in pairs),
                saved_pct=100*(a-b)/a,median_pair_saved_pct=median(100*(t[0]-t[1])/t[0] for t in pairs))


def decision(rows,n):
    ops = weights(n)
    work = {s["name"]:s["useful_ops_per_dispatch"] for s in settings()["shapes"]}
    rates = {}
    for method in methods:
        # Each 8-sample median is an integer or half-integer ns. Preserve
        # exact ratios until after the comparison with the fixed gate.
        ns = sum(Fraction(w,work[k])*Fraction(rows[k][method]["median_gpu_ns"]) for k,w in ops.items())
        rates[method] = sum(ops.values())/ns/1000
    wins = min(r["wins"] for r in rows.values())
    faster = all(r["square"]["median_gpu_ns"]<r["rect"]["median_gpu_ns"] for r in rows.values())
    passed = rates["square"] >= Fraction(CENTI_TOPS[n],100)
    return dict(weighted_tops={k:float(v) for k,v in rates.items()},minimum_tops=CENTI_TOPS[n]/100,
                fewest_pair_wins=wins,both_medians_faster=faster,rate_pass=passed,
                proceed_to_operator_test=passed and faster and wins>=MIN_WINS)


def replay(raw,times):
    t = dict(times)
    swaps = t.pop("swapouts",None)
    check(type(swaps) is int and swaps==0,"Swap-out or missing counter")
    meta = hot["validate_clocks"](t,raw)
    check(meta["power"]=="AC Power" and meta["awake_s"]<=181,"Wrong power or interrupted run")
    records = [parse(line) for line in raw.splitlines()]
    check(len(records)==2 and raw.endswith(b"\n"),"Two complete records required")
    rows = {s["name"]:sample(r,s) for s,r in zip(settings()["shapes"],records,strict=True)}
    check(sum(t[2] for r in records for t in r["trials"])<meta["awake_s"]*1e9,"Invalid elapsed time")
    return dict(meta,synthetic=True,eligible_for_release=False,swapouts=0,source=MSL,
                measurements=2*len(order),checked_words=sum(r["checked_words"] for r in rows.values()),
                by_shape=rows,lengths={str(n):decision(rows,n) for n in CENTI_TOPS},
                scope="Single-SIMD-group arithmetic, two repeated BF16 panels, completed GPU commands. "
                      "No packed loader, prompt, attention, process footprint or hardware peak measurement.")


def verify(folder,pin,evidence=None):
    folder = Path(folder)
    check({f.name for f in folder.iterdir()}=={"trials.jsonl","clock.json","plan.json"},"Incomplete records")
    data = read(folder/"plan.json")
    check(digest(data)==pin and data==encode(layout(parse(data)["binary"])),"Wrong registration")
    raw,times = read(folder/"trials.jsonl"),read(folder/"clock.json")
    checksum = digest(encode(dict(pin=pin,clock=digest(times),samples=digest(raw))))
    check(evidence is None or checksum==evidence,"Changed evidence")
    return dict(replay(raw,parse(times)),registration=pin,evidence_sha256=checksum)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--init",action="store_true")
    group.add_argument("--pin")
    p.add_argument("--run",action="store_true")
    p.add_argument("--evidence")
    args = p.parse_args()
    if args.init:
        if args.run or args.evidence:
            p.error("Register separately")
        print(register(args.root))
    else:
        if args.run:
            execute(args.root,args.pin)
        print(encode(verify(args.root/"records",args.pin,args.evidence)).decode(),end="")
