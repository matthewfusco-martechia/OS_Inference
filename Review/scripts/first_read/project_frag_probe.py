"""Register or replay the isolated feed-forward comparison from private pbench.

python3 -I -B -S "$SRC/project_frag_probe.py" OUT --init
python3 -I -B -S "$SRC/project_frag_probe.py" OUT --pin PIN --run
python3 -I -B -S "$SRC/project_frag_probe.py" OUT --pin PIN [--evidence SHA]
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
from statistics import median
import subprocess
import time


HERE = Path(__file__).resolve().parent
stage = runpy.run_path(str(HERE/"project_frag_stage.py"))
api = runpy.run_path(str(HERE/"backend_verify.py"))
check,digest,encode = (stage[k] for k in ("check","digest","encode"))
parse,positive = api["parse"],api["positive"]
RECEIPT = "34de9ad3c4e0faf6769d2d56d3610f0e1210d806a82725038199c253ee6c3db7"
SOURCE = "b01cd9502a15f4aa579dd6b5b61e73e4007a80d414e90061058ff3841a226751"
OBJECTS = {"Cmlx":"9cea858977cc300ed47b576cd83742a50ad0f2ca0ac55ac3a5207d2e3348e0bd",
           "MLX":"b4ff6db7be07e4e7714a644b43b16ed094f8b8999b999c61bcd38343ea696c2e",
           "MLXLMCommon":"85ecaa0e1fcb26e5fa5263c09fca18d29560d1230b2ca23d706ec334043fd33d"}
SEEDS = [(7091,1),(7193,.125),(7211,8)]
ROWS = [2048,2047,2044,2043]
ORDER = [[0,1,2],[2,1,0],[1,2,0],[0,2,1],[2,0,1],[1,0,2]]
NAMES = ["separate","fused","fragments"]
DRIVER = HERE.parent/"project/campaign.py"
K,F = 5120,17408
MINIMUM = .01


def valid(x):
    return type(x) is str and x!="0"*64 and re.fullmatch(r"[0-9a-f]{64}",x)


def layout(binary):
    check(valid(binary),"bad executable digest")
    return dict(version=2,stage=RECEIPT,source=SOURCE,objects=OBJECTS,bench=binary,
                probe=stage["PROBE"],candidate=stage["BUILD"],
                scripts={k:digest(HERE/k) for k in ("project_frag_probe.py","project_frag_stage.py",
                          "backend_verify.py","../project/campaign.py","../context_capacity.py")},
                device="Apple M5 Pro",ram=48<<30,seeds=SEEDS,rows=ROWS,rounds=ORDER,methods=NAMES,
                comparison="All BF16 FFN outputs and inverse against MLX with seeded synthetic affine4 weights",
                threshold=dict(weighted_duration_saving=MINIMUM,shape_wins=4,full_row_wins=2))


def inputs(root):
    meta = root/stage["MARK"]
    check(digest(meta)==RECEIPT,"wrong native stage")
    info = parse(meta.read_bytes())
    check(info["identity"]==SOURCE and all(digest(HERE/k)==v for k,v in info["sources"].items())
          and all(digest(root/k)==v for k,v in info["staged"].items()),"changed source")
    check(all(digest(root/"lib"/(k+".o"))==v for k,v in OBJECTS.items()),"changed MLX objects")
    return encode(layout(digest(root/stage["PROBE"]/"bench")))


def register(out):
    raw = inputs(Path.cwd())
    out.mkdir(mode=0o700,parents=True)
    (out/"records").mkdir(mode=0o700)
    (out/"records/plan.json").write_bytes(raw)
    print(sha256(raw).hexdigest())


def run(out,pin):
    check(os.environ.get("OS_CORE_QUEUE")==os.environ.get("OS_LOCAL_M5_QUEUE")=="1",
          "use the existing serial hardware lock")
    root = Path.cwd()
    folder = out/"records"
    before = inputs(root)
    check(digest(folder/"plan.json")==pin and (folder/"plan.json").read_bytes()==before and
          {k.name for k in folder.iterdir()}=={"plan.json"},"changed registration or existing trial")
    guard = runpy.run_path(str(DRIVER))
    check(guard["power"]()=="AC Power","AC required")
    base = guard["system_swaps"]()
    path = folder/"samples.jsonl"
    with path.open("xb") as stream:
        start,wall = time.monotonic(),time.time()
        subprocess.run([root/stage["PROBE"]/"bench"],stdin=subprocess.DEVNULL,stdout=stream,
                       check=True,timeout=360)
        elapsed,observed = time.monotonic()-start,time.time()-wall
    clock = dict(elapsed_s=elapsed,wall_s=observed,swapouts=guard["system_swaps"]()-base,
                 start_power="AC Power",end_power=guard["power"](),samples_sha256=digest(path))
    with (folder/"clock.json").open("xb") as f:
        f.write(encode(clock))
    check(inputs(root)==before,"inputs changed during benchmark")


def case(r,seed,gain,m):
    fixed = dict(device="Apple M5 Pro",ram=48<<30,source=SOURCE,seed=seed,m=m,guards=6,
                 inverse_words=2048*F,checked_activation_words=(2*m+2048)*F,
                 checked_output_words=22*m*K)
    check(type(r) is dict and set(r)==set(fixed)|{"input","weights","gain","activation","output","times"}
          and all(type(r[k]) is type(v) and r[k]==v for k,v in fixed.items()) and
          positive(r["gain"]) and r["gain"]==gain,"incorrect shape, guard or coverage")
    w = r["weights"]
    check(type(w) is list and len(w)==9 and all(valid(x) for x in w+[r["input"],r["activation"],r["output"]]),
          "invalid fixture identity")
    times = r["times"]
    check(type(times) is list and len(times)==18,"missing timings")
    for t,arm in zip(times,[m for order in ORDER for m in order],strict=True):
        check(type(t) is list and len(t)==3 and all(type(x) is int for x in t)
              and t[0]==arm and t[1]>0 and 0<=t[2]<12<<30,"shape timing or order")
    medians = {name:median(ns for arm,ns,_ in times if arm==i) for i,name in enumerate(NAMES)}
    peak = {name:max(b for arm,_,b in times if arm==i) for i,name in enumerate(NAMES)}
    return dict(m=m,seed=seed,gain=gain,median_ns=medians,max_mlx_growth=peak)


def selection(rows,n):
    width,full = (2048,3) if n==8192 else (2044,15)
    chosen = [r for r in rows if r["m"] in (width,width-1)]
    check(len(chosen)==6,"missing FFN shapes")
    totals = {name:sum(r["median_ns"][name]*(full if r["m"]==width else 1) for r in chosen)
              for name in NAMES}
    result = dict(weighted_mean_ms={k:v/(full+1)/3e6 for k,v in totals.items()})
    for arm in NAMES[:2]:
        wins = [r for r in chosen if r["median_ns"][arm]>r["median_ns"]["fragments"]]
        whole = sum(r["m"]==width for r in wins)
        saving = 1-totals["fragments"]/totals[arm]
        result[arm] = dict(saving=saving,shape_wins=len(wins),full_row_wins=whole,
                           signal=saving>=MINIMUM and len(wins)>=4 and whole>=2)
    result["advance"] = result["fused"]["signal"] and (n==32704 or result["separate"]["signal"])
    return result


def summarize(raw,t):
    check(set(t)=={"samples_sha256","start_power","end_power","elapsed_s","wall_s","swapouts"}
          and t["start_power"]==t["end_power"]=="AC Power" and type(t["swapouts"]) is int
          and t["swapouts"]==0 and t["samples_sha256"]==sha256(raw).hexdigest()
          and positive(t["elapsed_s"]) and positive(t["wall_s"]) and t["elapsed_s"]<=360
          and abs(t["elapsed_s"]-t["wall_s"])<.5,"incomplete sample or interrupted run")
    records = [parse(line) for line in raw.splitlines()]
    check(len(records)==12,"need all synthetic matrices")
    rows,weights,hashes = [],{},set()
    for r,(seed,gain,m) in zip(records,((s,g,m) for s,g in SEEDS for m in ROWS),strict=True):
        rows.append(case(r,seed,gain,m))
        check(weights.setdefault(seed,r["weights"])==r["weights"],"changed weight set")
        hashes.update((r["input"],r["activation"],r["output"]))
    hashes.update(x for group in weights.values() for x in group)
    check(len(hashes)==63,"repeated result, input or affine tensor")
    check(sum(t[1] for r in records for t in r["times"])<1e9*t["elapsed_s"],"inflated elapsed timings")
    return dict(synthetic=True,eligible_for_release=False,trials=len(records)*18,shapes=rows,
                checked_bf16={name:sum(r["checked_"+name+"_words"] for r in records)
                              for name in ("activation","output")},
                lengths={str(n):selection(rows,n) for n in (8192,32704)},
                scope="Device-completed host times for one complete FFN, synthetic inputs and weights. "
                      "Peak increments are MLX allocations. Production first reads require separate trials.")


def replay(out,pin,evidence=None):
    folder = out/"records"
    check({k.name for k in folder.iterdir()}=={"plan.json","samples.jsonl","clock.json"},"unexpected records")
    files = {k.name:digest(k) for k in folder.iterdir()}
    plan = (folder/"plan.json").read_bytes()
    check(files["plan.json"]==pin and encode(layout(parse(plan)["bench"]))==plan,"registration drift")
    checksum = sha256(encode(files)).hexdigest()
    check(evidence is None or checksum==evidence,"evidence drift")
    report = summarize((folder/"samples.jsonl").read_bytes(),parse((folder/"clock.json").read_bytes()))
    return dict(report,evidence_sha256=checksum,registration=pin)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--init",action="store_true")
    mode.add_argument("--pin")
    p.add_argument("--run",action="store_true")
    p.add_argument("--evidence")
    args = p.parse_args()
    if args.init:
        check(not args.run and not args.evidence,"register separately")
        register(args.out)
    else:
        if args.run:
            run(args.out,args.pin)
        print(json.dumps(replay(args.out,args.pin,args.evidence),indent=2,allow_nan=False))
