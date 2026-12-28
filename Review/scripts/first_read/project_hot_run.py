"""Register, run once on the serial M5 queue, or replay the hot tensor probe.

python3 -I -B -S "$SRC/project_hot_run.py" "$HOT" --init
python3 -I -B -S "$SRC/project_hot_run.py" "$HOT" --pin PIN --run
python3 -I -B -S "$SRC/project_hot_run.py" "$HOT" --pin PIN

Only --run uses hardware. CPU replay needs just HOT/records and the pinned scripts.
"""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
from statistics import median
import os
import re
import runpy
import struct
import subprocess


HERE = Path(__file__).resolve().parent
stage = runpy.run_path(str(HERE/"project_hot_stage.py"))
backend = runpy.run_path(str(HERE/"backend_verify.py"))
parse,positive = backend["parse"],backend["positive"]
digest,encode,check = (stage[k] for k in ("digest","encode","check"))
ORDER,METHODS = stage["ORDER"],stage["METHODS"]
MANIFEST = "b5ea652f3f8bf8c82e6d0127898be506aa654950835bbfd37817f1fb50427754"
MSL = "5807db036c17b01911eb156185bb3c09fb668949d6771aa531b557916d5945e4"
SCRIPTS = ("project_hot_run.py","project_hot_stage.py","project_hot.metal","project_hot.mm",
           "schedule_run.py","schedule_stage.py","memory_samples.py","backend_verify.py",
           "project_throughput.py")
# Frozen earlier means times 0.40 and the optimistic fixed-cost scenario
# from project_throughput.py on the two verified tail pairs.
GOALS = {8192:(3.618446175,74.34842251133715),32704:(19.5394222,69.77197637713444)}
MIN_WINS,MIN_GAIN = 6,0.03


def is_sha(text):
    return type(text) is str and bool(re.fullmatch(r"[0-9a-f]{64}",text))


def layout(binary):
    check(is_sha(binary),"Missing host binary SHA256")
    return dict(device="Apple M5 Pro",ram_bytes=48<<30,binary=binary,manifest=MANIFEST,metal=MSL,
                scripts={name:digest((HERE/name).read_bytes()) for name in SCRIPTS},
                settings=stage["settings"](),goals=GOALS,
                validation="Dyadic CPU reference, mixed helper reference, every FP32 word on every call",
                decision=dict(min_pair_wins=MIN_WINS,min_median_duration_saving=MIN_GAIN,
                              scope="Consider only further real-operand tests on matching shapes. "
                                    "Neither the model nor any production route is exercised."))


def plan(root):
    raw = (root/"manifest.json").read_bytes()
    check(digest(raw)==MANIFEST,"Wrong stage")
    files = {name:(root/name).read_bytes() for name in parse(raw)["staged"]}
    check(raw==encode(stage["manifest"](files)) and digest(files["hot.metal"])==MSL,"Changed sources")
    binary = root/"bench"
    check(binary.is_file() and not binary.is_symlink() and os.access(binary,os.X_OK),"Missing build")
    return encode(layout(digest(binary.read_bytes())))


def register(root):
    data = plan(root)
    folder = root/"records"
    folder.mkdir(mode=0o700)
    (folder/"plan.json").write_bytes(data)
    print(digest(data))


def execute(root,pin):
    check(os.environ.get("OS_CORE_QUEUE")==os.environ.get("OS_LOCAL_M5_QUEUE")=="1",
          "Run only on the serial M5 queue")
    folder = root/"records"
    before = plan(root)
    check(before==(folder/"plan.json").read_bytes() and digest(before)==pin,"Changed registration")
    clock = runpy.run_path(str(HERE/"schedule_run.py"))["clock"]
    file = folder/"trials.jsonl"
    with file.open("xb") as out:
        start = clock("start")
        subprocess.run(["./bench"],cwd=root,stdout=out,check=True)
        clocks = dict(start,**clock("end"))
    check(plan(root)==before,"Stage changed during measurement")
    clocks["trials_sha256"] = digest(file.read_bytes())
    with (folder/"clock.json").open("xb") as out:
        out.write(encode(clocks))


def validate_clocks(t,raw):
    check(set(t)=={event+"_"+field for event in ("start","end") for field in ("power","uptime_s","unix")}
          | {"trials_sha256"} and t["trials_sha256"]==digest(raw),"Unbound samples")
    check(t["start_power"]==t["end_power"] and t["start_power"] in ("AC Power","Battery Power"),
          "Power transition")
    for field in ("uptime_s","unix"):
        a,b = (t[e+"_"+field] for e in ("start","end"))
        check(positive(a) and positive(b) and b>a,"Invalid wall or awake interval")
    elapsed = t["end_uptime_s"]-t["start_uptime_s"]
    gap = t["end_unix"]-t["start_unix"]-elapsed
    check(abs(gap)<=0.5,"Sleep or clock adjustment")
    return dict(power=t["start_power"],awake_s=elapsed,clock_gap_s=gap)


def units(index,left):
    # C++ unsigned-32 generator, returned in eighths.
    mask = 2**32-1
    x = ((index+1)*747796405+(13 if left else 971)) & mask
    x = ((x ^ (x>>16))*2246822519) & mask
    return (x ^ (x>>13))%15 - 7


@lru_cache(None)
def dyadic(n,k):
    # Independent, exact integer arithmetic. Serialize 8 unique tiles.
    left = [units(i,True) for i in range(8*16*32)]
    right = [units(i,False) for i in range(8*n*32)]
    out = bytearray()
    for row in range(8*16):
        a = left[32*row:32*(row+1)]
        for col in range(n):
            offset = (row//16*n+col)*32
            total = sum(a[i]*right[offset+i] for i in range(32))
            out.extend(struct.pack("<f",total*(k//32)/64))
    return digest(out)


def sample(record,shape):
    n,k = shape["n"],shape["k"]
    fields = dict(name=shape["name"],device="Apple M5 Pro",ram_bytes=48<<30,source=MSL,
                  dyadic=dyadic(n,k),checked_words=shape["tiles"]*16*n*(len(ORDER)+4))
    check(type(record) is dict and set(record)==set(fields)|{"trials","mixed"}
          and all(type(record[key]) is type(value) and record[key]==value for key,value in fields.items()),
          "Wrong shape, source, host or exact CPU reference")
    check(is_sha(record["mixed"]) and record["mixed"]!=fields["dyadic"],"Missing mixed control")
    trials = record["trials"]
    check(type(trials) is list and len(trials)==len(ORDER),"Missing timed trials")
    for row,m in zip(trials,ORDER):
        check(type(row) is list and len(row)==3 and all(type(v) is int for v in row)
              and row[0]==m and 0<row[1]<=row[2],"Unexpected method order or command duration")
    rates = {}
    for i,method in enumerate(METHODS):
        times = [gpu for m,gpu,_ in trials if m==i]
        hosts = [host for m,_,host in trials if m==i]
        rates[method] = dict(median_gpu_ns=median(times),median_host_ns=median(hosts),
                             range_gpu_ns=[min(times),max(times)],
                             useful_tops=shape["useful_ops_per_dispatch"]/median(times)/1e3)
    deltas = []
    for i in range(0,len(trials),2):
        ab = {m:gpu for m,gpu,_ in trials[i:i+2]}
        deltas.append(1-ab[1]/ab[0])
    wins = sum(1 for x in deltas if x>0)
    gain = 1-rates["persistent"]["median_gpu_ns"]/rates["helper"]["median_gpu_ns"]
    return dict(rates,checked_words=record["checked_words"],wins=wins,
                median_pair_saving=median(deltas),median_time_saving=gain,
                local_signal=wins>=MIN_WINS and gain>=MIN_GAIN)


def useful_ops(n,sustained):
    # Count valid rows and causal pairs only, 39 multirow layers.
    base = 2*(n-1)*39*5120
    qk,pv = ("qk_chain4096","pv_chain4096") if sustained else ("qk128","pv32")
    return {"proj5120":base*(2*5120+2*1024+2*17408),"down17408":base*17408,
            qk:base*n//2,pv:base*n//2}


def sensitivity(rows,n,sustained):
    counts = useful_ops(n,sustained)
    work = sum(counts.values())
    goal,adjusted = GOALS[n]
    floor = work/goal/1e12
    result = dict(useful_ops=counts,bare_minimum_tops=floor,optimistic_fixed_cost_tops=adjusted)
    for method in METHODS:
        seconds = sum(count/rows[name][method]["useful_tops"]/1e12 for name,count in counts.items())
        rate = work/seconds/1e12
        result[method] = dict(weighted_tops=rate,reaches_bare_rate=rate>=floor,
                              reaches_fixed_cost_rate=rate>=adjusted)
    return result


def replay(raw,t):
    clocks = validate_clocks(t,raw)
    shapes = stage["settings"]()["shapes"]
    records = [parse(line) for line in raw.splitlines()]
    check(len(records)==len(shapes),"All registered shapes are required")
    rows = {s["name"]:sample(r,s) for r,s in zip(records,shapes)}
    check(len({r["mixed"] for r in records})==len(records),"Repeated mixed-control digest")
    check(sum(row[2] for r in records for row in r["trials"])<1e9*clocks["awake_s"],
          "Command waits exceed elapsed time")
    return dict(clocks,sha256=digest(raw),checked_words=sum(v["checked_words"] for v in rows.values()),
                measurements=len(rows)*len(ORDER),by_shape=rows,
                duration_sensitivity={str(n):dict(short_attention=sensitivity(rows,n,False),
                                                 sustained_proxy=sensitivity(rows,n,True))
                                      for n in GOALS},
                scope="Completed command intervals with synthetic operands. Short cases include output "
                      "stores and dispatch. Long attention chains omit intermediate softmax and resets. "
                      "These proxies establish neither a hardware limit nor application latency.")


def verify(folder,pin):
    raw = (folder/"plan.json").read_bytes()
    check(digest(raw)==pin and raw==encode(layout(parse(raw)["binary"])),"Invalid registration")
    return replay((folder/"trials.jsonl").read_bytes(),parse((folder/"clock.json").read_bytes()))


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--init",action="store_true")
    mode.add_argument("--pin")
    p.add_argument("--run",action="store_true")
    args = p.parse_args()
    if args.init:
        if args.run:
            p.error("Register before executing")
        register(args.root)
    else:
        if args.run:
            execute(args.root,args.pin)
        print(encode(verify(args.root/"records",args.pin)).decode(),end="")
