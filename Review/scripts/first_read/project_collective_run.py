"""Register and replay the four-SIMD-group arithmetic test.

    python3 -I -B -S "$SRC/project_collective_run.py" "$TEST" --init
    python3 -I -B -S "$SRC/project_collective_run.py" "$TEST" --pin "$PIN" --run
    python3 -I -B -S "$SRC/project_collective_run.py" "$TEST" --pin "$PIN" [--evidence SHA]

Only --run launches the standalone synthetic host. A failure preserves
the attempted records. Replay requires neither private sources nor an SDK.
"""
from argparse import ArgumentParser
from functools import lru_cache
import os
from pathlib import Path
import runpy
import struct
import subprocess
from types import FunctionType


HERE = Path(__file__).resolve().parent
stage = runpy.run_path(str(HERE/"project_collective_stage.py"))
check,encode,digest = (stage[k] for k in ("check","encode","digest"))
check(digest((HERE/"project_hot_run.py").read_bytes())==
      "69afe84d2c1476fc38058ba286d42369d07e3d410d7697b3b31d89770981c13a","changed control verifier")
base = runpy.run_path(str(HERE/"project_hot_run.py"))
parse = base["parse"]
SCRIPTS = ("project_collective_run.py","project_collective_stage.py","project_collective.metal",
           "project_hot_run.py","backend_verify.py","schedule_run.py","../project/campaign.py",
           "../context_capacity.py")
MANIFEST = "997dec8cc6018a751da4d288feda1331305cde0cdea9f97abfcd10a3453e8d51"
MSL = "a4e8e39e79e97a83278117a24aac4a7d5098d12aad02243756430d0d29c5aaa8"
# Fixed-cost endpoints from project_backend_budget.py and the two AC traces.
RATE = {8192:40.896972228703376,32704:39.82185305880806}
MIN_WINS = 6


def layout(binary):
    check(base["is_sha"](binary) and binary!="0"*64,"wrong executable identity")
    return dict(stage=MANIFEST,msl=MSL,binary=binary,
        scripts={k:digest((HERE/k).read_bytes()) for k in (*SCRIPTS,*stage["PINS"])},
        device="Apple M5 Pro",ram_bytes=48<<30,power="AC Power",settings=stage["settings"](),
        gold="dyadic CPU result and pinned single-SIMD-group FP32 control for mixed exponents",
        decision=dict(require_all_six_exact=True,minimum_wins_per_weighted_shape=MIN_WINS,
                      minimum_weighted_tops=RATE,ops={n:base["useful_ops"](n,True) for n in RATE}))


def plan(root):
    stage["sdk_check"]()
    raw = (root/"manifest.json").read_bytes()
    check(digest(raw)==MANIFEST,"different stage receipt")
    files = {k:(root/k).read_bytes() for k in parse(raw)["staged"]}
    check(encode(stage["manifest"](files))==raw and digest(files["hot.metal"])==MSL,
          "changed candidate, control or host")
    bench = root/"bench"
    check(bench.is_file() and not bench.is_symlink() and os.access(bench,os.X_OK),"build required")
    return encode(layout(digest(bench.read_bytes())))


def register(root):
    payload = plan(root)
    folder = root/"records"
    folder.mkdir(mode=0o700)
    (folder/"plan.json").write_bytes(payload)
    print(digest(payload))


def execute(root,pin):
    check(os.environ.get("OS_LOCAL_M5_QUEUE")==os.environ.get("OS_CORE_QUEUE")=="1",
          "serial queue required")
    folder = root/"records"
    before = plan(root)
    check(digest(before)==pin and (folder/"plan.json").read_bytes()==before
          and {f.name for f in folder.iterdir()}=={"plan.json"},"existing or changed trial")
    clock = runpy.run_path(str(HERE/"schedule_run.py"))["clock"]
    swaps = runpy.run_path(str(HERE/"../project/campaign.py"))["system_swaps"]
    swap0 = swaps()
    start = clock("start")
    check(start["start_power"]=="AC Power","AC power required")
    path = folder/"trials.jsonl"
    with path.open("xb") as out:
        subprocess.run(["./bench"],cwd=root,stdin=subprocess.DEVNULL,stdout=out,check=True,timeout=180)
    times = dict(start,**clock("end"),swapouts=swaps()-swap0,trials_sha256=digest(path.read_bytes()))
    with (folder/"clock.json").open("xb") as f:
        f.write(encode(times))
    check(plan(root)==before,"changed stage during trial")


@lru_cache(None)
def dyadic(n,k):
    # Regenerate all eight 64-row fixtures independently in integer units.
    units = base["units"]
    rhs = [units(i,False) for i in range(8*n*32)]
    payload = bytearray()
    for i in range(8*64):
        a = [units(i*32+j,True) for j in range(32)]
        for j in range(n):
            off = ((i//64)*n+j)*32
            total = sum(a[t]*rhs[off+t] for t in range(32))
            payload.extend(struct.pack("<f",total*(k//32)/64))
    return digest(payload)


def sample(record,shape):
    # Same order, coverage and pairwise timing checks as the original host.
    # Only the shader digest and shared-RHS dyadic oracle differ.
    f = base["sample"]
    result = FunctionType(f.__code__,dict(f.__globals__,MSL=MSL,dyadic=dyadic))(record,shape)
    result["collective"] = result.pop("persistent")
    del result["local_signal"]  # apply the registered cross-role gate below
    return result


def decision(rows,n):
    weights = base["useful_ops"](n,True)
    rates = {m:sum(weights.values())/sum(w/rows[k][m]["useful_tops"] for k,w in weights.items())
             for m in stage["METHODS"]}
    wins = min(rows[k]["wins"] for k in weights)
    return dict(weighted_tops=rates,required_tops=RATE[n],fewest_pair_wins=wins,
                proceed_to_operator_test=wins>=MIN_WINS and rates["collective"]>=RATE[n])


def replay(raw,clock):
    t = dict(clock)
    swaps = t.pop("swapouts",None)
    check(type(swaps) is int and swaps==0,"swap-out or missing reading")
    meta = base["validate_clocks"](t,raw)
    check(meta["power"]=="AC Power","wrong power")
    records = [parse(r) for r in raw.splitlines()]
    rows = {s["name"]:sample(r,s) for s,r in zip(stage["settings"]()["shapes"],records,strict=True)}
    check(len(rows)==len({r["mixed"] for r in records})==6,"missing or repeated result")
    check(sum(u[2] for r in records for u in r["trials"])<meta["awake_s"]*1e9,"invalid host timing")
    return dict(meta,raw_sha256=digest(raw),swapouts=swaps,checked_words=sum(s["checked_words"] for s in rows.values()),
                measurements=sum(len(r["trials"]) for r in records),by_shape=rows,
                lengths={str(n):decision(rows,n) for n in RATE},
                scope="One synthetic test. Long QK/PV proxies omit the softmax and causal loop. "
                      "No estimate of production latency, device peak, or compiler lowering.")


def verify(folder,pin,evidence=None):
    check({p.name for p in folder.iterdir()}=={"plan.json","clock.json","trials.jsonl"},"incomplete trial")
    registration = (folder/"plan.json").read_bytes()
    check(digest(registration)==pin and registration==encode(layout(parse(registration)["binary"])),
          "registration drift")
    raw = (folder/"trials.jsonl").read_bytes()
    times = (folder/"clock.json").read_bytes()
    checksum = digest(encode(dict(pin=pin,clock=digest(times),samples=digest(raw))))
    check(evidence is None or checksum==evidence,"changed evidence")
    return dict(replay(raw,parse(times)),registration=pin,evidence_sha256=checksum)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--init",action="store_true")
    mode.add_argument("--pin")
    p.add_argument("--run",action="store_true")
    p.add_argument("--evidence")
    args = p.parse_args()
    if args.init:
        check(not args.run and not args.evidence,"register separately")
        register(args.root)
    else:
        if args.run:
            execute(args.root,args.pin)
        print(encode(verify(args.root/"records",args.pin,args.evidence)).decode(),end="")
