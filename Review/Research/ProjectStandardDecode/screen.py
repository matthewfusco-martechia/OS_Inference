"""One registration, one locked synthetic screen, offline replay. No application change."""
from argparse import ArgumentParser
import json
from math import isfinite
import os
from pathlib import Path
import re
import runpy
from statistics import median
import subprocess
import time

HERE = Path(__file__).resolve().parent
G = runpy.run_path(str(HERE/"stage.py"))
digest, encode, check, ORDER = [G[k] for k in ("digest","encode","check","ORDER")]
STAGE = "7663f3674cc32a4ad1925ab64f1f7b6d29141c9cb2519a9f5ea3be07d09bfb55"
METAL = ["a6f3528ee8fade472498bc45d42fb3ea5ece9544a654e58a0a14bbcd2947bbcc",
         "5a13e38ab8e2b200f447ee3c2c593b1481c913b6df640670862bcc3f1325d3dd"]
HOST = "Apple M5 Pro"
BATCH, COUNT, WORDS = 40, 63, 18*40*40*128


def parse(raw):
    def unique(pairs):
        check(len(pairs) == len(dict(pairs)), "duplicate key")
        return dict(pairs)
    return json.loads(raw, object_pairs_hook=unique)


def get(path):
    check(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size < 4<<20, "invalid file")
    return path.read_bytes()


def valid(x):
    return type(x) is str and x != "0"*64 and re.fullmatch("[0-9a-f]{64}", x)


def plan(binary):
    check(valid(binary), "executable digest")
    return encode(dict(schema=1, stage=STAGE, executable=binary, metal=METAL,
                scripts={p:digest(get(HERE/p)) for p in ("probe.mm","stage.py","screen.py")},
                device=HOST, ram=48<<30, power="AC Power", n=[16385,16447], blocks=256,
                layers=BATCH, pitch=17664, heads=40, dim=128, warmups=2, order=ORDER,
                gate="Sum of position medians saves >=100000 ns per 40 dispatches. Both orders and "
                     "each leave-one-position-out improve. Win >=378 of 504 pairs. No release credit."))


def registration(root):
    manifest = get(root/"manifest.json")
    check(digest(manifest) == STAGE, "stage pin")
    staged = {k:get(root/k) for k in parse(manifest)["staged"]}
    check(manifest == G["manifest"](staged) and staged["probe.mm"] == get(HERE/"probe.mm")
          and [digest(staged[k+".metal"]) for k in ("stock","planes")] == METAL, "changed trial")
    return plan(digest(get(root/"bench")))


def state():
    # Only called by the owner on an explicitly locked run.
    def out(*args):
        return subprocess.check_output(args, text=True, timeout=10).strip()
    check(out("/usr/sbin/sysctl","-n","machdep.cpu.brand_string") == HOST
          and int(out("/usr/sbin/sysctl","-n","hw.memsize")) == 48<<30
          and out("/usr/bin/pmset","-g","batt").splitlines()[0].split("'")[1] == "AC Power",
          "host or power")
    return int(re.search(r"^Swapouts:\s+(\d+)", out("/usr/bin/vm_stat"), re.M)[1])


def run(root, pin):
    check(os.environ.get("OS_LOCAL_M5_QUEUE") == os.environ.get("OS_CORE_QUEUE") == "1",
          "caller must hold exclusive lock")
    box = root/"records"
    raw = registration(root)
    check(digest(raw) == pin and raw == get(box/"plan.json") and
          {p.name for p in box.iterdir()} == {"plan.json"}, "changed plan or prior attempt")
    before = state()
    with (box/"samples.json").open("xb") as f:
        t,wall = time.monotonic_ns(), time.time_ns()
        subprocess.run(["./bench"], cwd=root, stdout=f, stdin=subprocess.DEVNULL, check=True, timeout=120)
        elapsed,observed = time.monotonic_ns()-t, time.time_ns()-wall
    check(state() == before and registration(root) == raw, "changed input, power or swaps")
    clock = dict(elapsed_ns=elapsed, wall_ns=observed, power=["AC Power"]*2, swapouts=0,
                 pin=pin, samples=digest(get(box/"samples.json")))
    with (box/"clock.json").open("xb") as f:
        f.write(encode(clock))


def analyze(report):
    check(type(report) is dict, "report")
    rows = report.get("rows")
    fixed = dict(schema=1,device=HOST,partition="s",blocks=256,pitch=17664,heads=40,batch=BATCH,sources=METAL)
    check(encode({k:v for k,v in report.items() if k!="rows"}) == encode(fixed)
          and type(rows) is list and len(rows)==COUNT, "host or shape")
    seen = set()
    first, second, wins, positions, host, by_order = [],[],0,0,0,[[],[]]
    for i,row in enumerate(rows,16385):
        check(type(row) is dict and set(row)=={"n","input","oracle","words","times"}
              and type(row["n"]) is type(row["words"]) is int and row["n"]==i and row["words"]==WORDS
              and type(row["input"]) is list and len(row["input"])==3, "position or coverage")
        hashes = [*row["input"], row["oracle"]]
        check(all(valid(k) for k in hashes) and len(set(hashes))==4 and not seen.intersection(hashes),
              "missing or repeated numerical witness")
        seen.update(hashes)
        samples = row["times"]
        check(type(samples) is list and len(samples)==len(ORDER), "paired schedule")
        for sample,arm in zip(samples,ORDER,strict=True):
            check(type(sample) is list and len(sample)==3 and all(type(k) is int for k in sample)
                  and sample[0]==arm and 0<sample[1]<=sample[2]<=120_000_000_000, "bad clocks or order")
            host += sample[2]
        for offset in range(0,len(samples),2):
            pair = samples[offset:offset+2]
            old,new = sorted(pair)
            wins += old[1]>new[1]
            by_order[pair[0][0]].append(old[1]-new[1])
        first.append(median(t for a,t,_ in samples if a==0))
        second.append(median(t for a,t,_ in samples if a==1))
        positions += first[-1]>second[-1]
    delta = sum(first)-sum(second)
    drops = [(delta-x+y)/(COUNT-1) for x,y in zip(first,second)]
    order_medians = [median(group) for group in by_order]
    passed = delta >= 100000*COUNT and wins>=378 and min(drops+order_medians)>0
    return dict(positions=COUNT, positions_faster=positions, pairs=504, wins=wins, compared_bf16=WORDS*COUNT,
                stock_batch_us=sum(first)/COUNT/1000, candidate_batch_us=sum(second)/COUNT/1000,
                saved_batch_us=delta/COUNT/1000, saved_merge_us=delta/COUNT/1000/BATCH,
                saved_pct=100*delta/sum(first), median_pair_savings_us_by_first=[v/1000 for v in order_medians],
                worst_omission_batch_us=min(drops)/1000, host_measured_ns=host,
                allow_full_comparison=passed, release_qualified=False,
                scope="Warm command batches over identical synthetic partials. No observed decoder speedup.")


def replay(root, pin, evidence=None):
    box = root/"records"
    names = ("plan.json","samples.json","clock.json")
    check({p.name for p in box.iterdir()} == set(names), "incomplete or extra data")
    data = {name:get(box/name) for name in names}
    raw = data["plan.json"]
    check(digest(raw)==pin and plan(parse(raw)["executable"])==raw, "unknown registration")
    stamp = digest(encode({k:digest(v) for k,v in data.items()}))
    check(evidence is None or stamp == evidence, "evidence drift")
    clock = parse(data["clock.json"])
    elapsed, wall = clock["elapsed_ns"], clock["wall_ns"]
    check(type(elapsed) is type(wall) is int and 0<elapsed<=120_000_000_000 and wall>0
          and abs(elapsed-wall)<500_000_000 and data["clock.json"] == encode(dict(
              elapsed_ns=elapsed, wall_ns=wall, power=["AC Power"]*2, swapouts=0,
              pin=pin, samples=digest(data["samples.json"]))), "clock or evidence mismatch")
    result = analyze(parse(data["samples.json"]))
    check(result["host_measured_ns"] < elapsed, "inconsistent serial time")
    return dict(result, pin=pin, evidence=stamp, elapsed_s=elapsed/1e9)


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["init","run","replay"])
    parser.add_argument("root",type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--evidence")
    args = parser.parse_args()
    if args.mode == "init":
        check(args.pin is None and args.evidence is None,"new attempt only")
        raw = registration(args.root)
        out = args.root/"records"
        out.mkdir(mode=0o700)
        (out/"plan.json").write_bytes(raw)
        print(digest(raw))
    else:
        check(valid(args.pin), "pin required")
        if args.mode=="run":
            check(args.evidence is None, "unseen attempt")
            run(args.root,args.pin)
        print(json.dumps(replay(args.root,args.pin,args.evidence),allow_nan=False,sort_keys=True))
