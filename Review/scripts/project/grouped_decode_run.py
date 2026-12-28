"""Register, run once on the locked M5 Pro, or replay the synthetic shared decode experiment.

    python3 -I -B -S grouped_decode_run.py init DIR
    python3 -I -B -S grouped_decode_run.py run DIR --pin PIN
    python3 -I -B -S grouped_decode_run.py replay DIR --pin PIN [--evidence SHA256]
"""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import re
import runpy
from statistics import median
import subprocess
import time


HERE = Path(__file__).resolve().parent
stage = runpy.run_path(str(HERE/"grouped_decode_stage.py"))
support = runpy.run_path(str(HERE/"support.py"))
check,digest,encode = (stage[k] for k in ("check","digest","encode"))
parse,positive = support["parse"],support["positive"]
STAGE = "1641cd920850d8b07093ff538cb4111fb78d6191821c6a01b85ae6556353d70d"
SOURCE = "4539501e7818943afca43ce5df6c6f8480b70422524c8f9aa5448972f31922af"
SCRIPTS = ("grouped_decode_run.py","grouped_decode_stage.py","grouped_decode.mm","grouped_decode.metal",
           "support.py","campaign.py","../context_capacity.py")
DEVICE = "Apple M5 Pro"
ORDER = stage["ORDER"]
MIN_SAVING,MIN_WINS = .03,6


def valid_hash(value):
    return type(value) is str and value!="0"*64 and bool(re.fullmatch("[0-9a-f]{64}",value))


def layout(binary):
    check(valid_hash(binary),"wrong executable digest")
    return dict(schema=1,binary=binary,stage=STAGE,source=SOURCE,device=DEVICE,ram=48<<30,
                scripts={k:digest((HERE/k).read_bytes()) for k in SCRIPTS},
                parameters=stage["parameters"](),minimum_saving=MIN_SAVING,minimum_wins=MIN_WINS,
                policy="Consider a real decode test only if both equal and staggered shapes pass for "
                       "the same length and session count. No speed credit on fallbacks.",
                validation="Stock contiguous oracle, mutated final private V, all intermediate and final bits")


def registration(root):
    data = (root/"manifest.json").read_bytes()
    check(digest(data)==STAGE,"unrecognized source manifest")
    files = {name:(root/name).read_bytes() for name in parse(data)["staged"]}
    check(encode(stage["manifest"](files))==data and digest(files["decode.metal"])==SOURCE,"changed source")
    bench = root/"bench"
    check(bench.is_file() and not bench.is_symlink() and os.access(bench,os.X_OK),"missing host")
    return encode(layout(digest(bench.read_bytes())))


def register(root):
    data = registration(root)
    folder = root/"records"
    folder.mkdir(mode=0o700)
    (folder/"plan.json").write_bytes(data)
    return digest(data)


def run(root,pin):
    check(os.environ.get("OS_LOCAL_M5_QUEUE")==os.environ.get("OS_CORE_QUEUE")=="1",
          "caller must hold the exclusive device lock")
    folder = root/"records"
    data = registration(root)
    check(digest(data)==pin and (folder/"plan.json").read_bytes()==data and
          {f.name for f in folder.iterdir()}=={"plan.json"},"changed plan or existing attempt")
    guard = runpy.run_path(str(HERE/"campaign.py"))
    host = guard["platform"]()
    check(host["device"]==DEVICE and host["ram"]==48<<30 and guard["power"]()=="AC Power","host or power")
    before = guard["system_swaps"]()
    raw = folder/"samples.jsonl"
    with raw.open("xb") as out:
        start,wall = time.monotonic(),time.time()
        subprocess.run(["./bench"],cwd=root,stdin=subprocess.DEVNULL,stdout=out,check=True,timeout=300)
        elapsed,observed = time.monotonic()-start,time.time()-wall
    info = dict(elapsed_s=elapsed,wall_s=observed,swapouts=guard["system_swaps"]()-before,
                start_power="AC Power",end_power=guard["power"](),samples_sha256=digest(raw.read_bytes()))
    with (folder/"clock.json").open("xb") as out:
        out.write(encode(info))
    check(registration(root)==data,"stage changed during experiment")


def blocks(gpu,length):
    # Restricted to positions 8193..32767 and GQA ratio five.
    check(gpu in ("s","d","other") and 8192<length<32768,"unsupported device class or length")
    return {"s":256,"d":128,"other":64}[gpu]


def route(case):
    s,p,n = case["sessions"],case["prefix"],case["prompt"]
    check(s in (1,2,4,8) and n in (8192,32704),"unsupported geometry")
    check(p==(0 if case["scenario"]=="unrelated" else {8192:6144,32704:30660}[n]) and
          case["pitch"]==(p+511)//512*512 and case["capacity"]==(n+64-p+511)//512*512,
          "invalid permission or pitch")
    check(len(case["lengths"])==s and all(type(v) is int and n<v<n+64 and 0<v-p<=case["capacity"]
                                         for v in case["lengths"]),"private tail bounds")
    return "unrelated" if not p else "singleton" if s==1 else "grouped"


def cost(case,partitions):
    # Logical row payload. The hardware may cache reads, duplicate loads,
    # spill registers or use different transaction sizes.
    grouped = route(case)=="grouped"
    p,s = case["prefix"],case["sessions"]
    total = sum(case["lengths"])
    tail = total-p*s
    shared = tail+p if grouped else total
    row = 8*2*(128//2 + 2*2*2)
    scratch = s*40*partitions*(128*2+4+4)
    barriers = 0
    if grouped:
        for b in range(partitions):
            steps = len(range(b,p,partitions))
            barriers += 8*2*((steps+s-1)//s)
    return dict(private_tokens=tail,logical_shared_storage_bytes=(p+tail)*row,
                allocated_cache_bytes=(case["pitch"]+s*case["capacity"])*row,
                separate_kv_payload_bytes=total*row,candidate_kv_payload_bytes=shared*row,
                avoided_kv_payload_bytes=(total-shared)*row,
                intermediate_bytes=scratch,query_and_final_bytes=s*2*40*128*2,
                group_scratch_bytes=s*32*32 if grouped else 0,
                expanded_shared_write_and_read_bytes=p*8*128*2*4*(1+s) if grouped else 0,
                group_barriers=barriers,score_and_value_ops=total*40*128*4,
                partial_bf16_words=s*40*partitions*128,reduction_fp32_words=s*40*partitions*2,
                output_bf16_words=s*40*128)


def analyze(row,case,gpu):
    check(type(row) is dict,"invalid observation")
    n = case["sessions"]
    selected = route(case)
    use = selected=="grouped"
    count = blocks(gpu,case["lengths"][0])
    check(all(blocks(gpu,k)==count for k in case["lengths"]),"different reduction partitions")
    fixed = dict(name=case["name"],device=DEVICE,ram=48<<30,source=SOURCE,**{"class":gpu},
                 route=selected,blocks=count,denials=7 if case["prefix"] else 6,
                 independent_oracles=n+2,grouped_dispatches=10 if use else 0,
                 fallback_dispatches=0 if use else 10,fallback_sessions=0 if use else 10*n,
                 verified_batches=20)
    check(set(row)==set(fixed)|{"oracle","output","private_change","times"} and
          all(type(row[k]) is type(v) and row[k]==v for k,v in fixed.items()),"wrong geometry or dispatch")
    hashes = [row[k] for k in ("oracle","output","private_change")]
    check(all(map(valid_hash,hashes)) and len(set(hashes))==3,"missing private intervention")
    values = row["times"]
    check(type(values) is list and len(values)==len(ORDER),"missing trials")
    for v,arm in zip(values,ORDER):
        check(type(v) is list and len(v)==3 and all(type(x) is int for x in v) and
              v[0]==arm and 0<v[1]<=v[2],"bad order or clocks")
    intervals = []
    for arm in (0,1):
        ts = [a for m,a,b in values if m==arm]
        hs = [b for m,a,b in values if m==arm]
        intervals.append(dict(median_gpu_us=median(ts)/1e3,median_host_us=median(hs)/1e3,
                              gpu_range_us=[min(ts)/1e3,max(ts)/1e3]))
    delta = []
    for i in range(0,len(values),2):
        pair = {m:ns for m,ns,_ in values[i:i+2]}
        delta.append(1-pair[1]/pair[0])
    saving = 1-intervals[1]["median_gpu_us"]/intervals[0]["median_gpu_us"]
    wins = sum(x>0 for x in delta)
    return dict(name=case["name"],blocks=count,route=selected,
                fallback_dispatches=row["fallback_dispatches"],fallback_sessions=row["fallback_sessions"],
                grouped_dispatches=row["grouped_dispatches"],cost=cost(case,count),
                separate=intervals[0],candidate=intervals[1],median_duration_saving=saving if use else None,
                median_paired_saving=median(delta) if use else None,paired_wins=wins if use else None,
                local_signal=use and saving>=MIN_SAVING and wins>=MIN_WINS)


def summary(raw,t):
    check(set(t)=={"start_power","end_power","elapsed_s","wall_s","swapouts","samples_sha256"}
          and t["start_power"]==t["end_power"]=="AC Power"
          and type(t["swapouts"]) is int and t["swapouts"]==0
          and positive(t["elapsed_s"]) and positive(t["wall_s"]) and t["elapsed_s"]<=300
          and abs(t["elapsed_s"]-t["wall_s"])<.5 and digest(raw)==t["samples_sha256"],
          "invalid clocks, power, swaps or sample digest")
    observations = [parse(line) for line in raw.splitlines()]
    cases = stage["fixtures"]()
    check(len(observations)==len(cases)==24,"incomplete screen")
    gpu = observations[0]["class"]
    rows = [analyze(row,case,gpu) for row,case in zip(observations,cases,strict=True)]
    check(len({r[k] for r in observations for k in ("oracle","output","private_change")})==3*len(rows),
          "reused independent result")
    check(sum(v[2] for r in observations for v in r["times"])<t["elapsed_s"]*1e9,
          "overlapping or inflated host times")
    signals = {r["name"] for r in rows if r["local_signal"]}
    advance = [f"{p}-{n}" for p in (8192,32704) for n in (2,4,8)
               if all(f"{p}-{n}-{s}" in signals for s in ("equal","staggered"))]
    metrics = {k:sum(r[k] for r in observations) for k in
               ("denials","verified_batches","independent_oracles","grouped_dispatches",
                "fallback_dispatches","fallback_sessions")}
    verified = {k:sum(r["cost"][k]*20 for r in rows) for k in
                ("partial_bf16_words","reduction_fp32_words","output_bf16_words")}
    return dict(schema=1,device=DEVICE,partition_class=gpu,registered_cases=len(cases),
                timed_commands=len(cases)*len(ORDER),verified_words=verified,counts=metrics,
                next_tests=advance,eligible_for_release=False,elapsed_s=t["elapsed_s"],
                scope="One synthetic attention layer per command. CPU staging and packed state creation "
                      "are outside command intervals. Payload and scratch traffic are logical counts. "
                      "No engine speedup, aggregate token rate or isolation guarantee follows.",rows=rows)


def replay(root,pin,evidence=None):
    folder = root/"records"
    check({f.name for f in folder.iterdir()}=={"plan.json","samples.jsonl","clock.json"},"unexpected records")
    files = {f.name:f.read_bytes() for f in folder.iterdir()}
    data = files["plan.json"]
    check(digest(data)==pin and encode(layout(parse(data)["binary"]))==data,"invalid registration")
    checksum = digest(encode({k:digest(v) for k,v in files.items()}))
    check(evidence is None or evidence==checksum,"changed archive")
    return dict(summary(files["samples.jsonl"],parse(files["clock.json"])),
                registration_sha256=pin,evidence_sha256=checksum)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="action",required=True)
    for name in ("init","run","replay"):
        cmd = modes.add_parser(name)
        cmd.add_argument("root",type=Path)
        if name!="init":
            cmd.add_argument("--pin",required=True)
        if name=="replay":
            cmd.add_argument("--evidence")
    args = p.parse_args()
    os.umask(0o077)
    if args.action=="init":
        print(register(args.root))
    else:
        if args.action=="run":
            run(args.root,args.pin)
        print(json.dumps(replay(args.root,args.pin,getattr(args,"evidence",None)),indent=2,allow_nan=False))
