"""One-shot M5 Pro FFN trial. See README.md for setup, criteria and scope."""
from argparse import ArgumentParser
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROBE = "devicematrix"
TIMEOUT = 360
CONTROL = {
    "M5Packed.swift": "2e55b64c0f896d4508e151156c7d6341d876995b0e3d1bfdcccb9839b12e6f5f",
    "M5PackedSource.swift": "af309b2600f33522a3c5b86a11dd6c46f2f1b622192dad2221e9f1fb0d6b8a9b",
    "M5UnifiedFusion.swift": "6b6a2b71847372e1de26ead9663ea51384586cc916ec928307e0a5d46de56b5b",
    "M5UnifiedFusionSource.swift": "8f8e2ef7837d9520a2540598f55def929783859cdfe077a687c4c1ea9dfc5c29",
    "M5UnifiedPair.swift": "ab1da695761c200df518a209a77cb827380d7ce0104c44953dce062310d04a6e",
}
DEPENDENCIES = {
    "Research/ProjectAdjacent/sources.py": "04aca0d9fd841bc48d3947b115438dc36d9a6475137ff4491e1464083107a61b",
    "scripts/first_read/M5UnifiedPairBench.swift": "130b7c02f91d27cc46d4684faba7320585711dc743c57a805ec7c4d587e8643d",
    "docs/prefill/metal-core/kernels/matrix.jsonl": "e38fbe456b539c5dc10227cdd7c8058b896aff958b7d749ff84c7ae1e0819c50",
    "Research/ProjectBlockBudget/report.json": "9ceb6b9f157db1d019760cbd2321d499742683f890d350b6e9bbf4ad16404964",
}
LOCAL = ("Bench.swift", "DeviceMatrix.swift", "device.metal", "probe.py")
# MPP descriptor and layout contracts from the same Metal 32023 SDK as
# ProjectSquare. The headers are read only during registration and device run.
HEADERS = {
    "MPPTensorOpsMatMul2d.h":"2f572492dbdd7328799522fb4dd00094f8d6c59537ed4b7a5734b6725303f1b0",
    "__impl/MPPTensorOpsMatMul2dImpl.h":"7b344600caeca7391f15b113654d77faf99832f445ac23cb764f28d92910bdbb",
    "metal_cooperative_tensor":"6741f8a5e601cd6d2d1ab9e9f25937f924765f9ffdcdbac54d964601e83e46a6",
    "metal_tensor":"f0e1bc0520109700013181f507da9355049c3068ec782f74c235ab508857e3c8",
}
DEVICE = "Apple M5 Pro"
SPECS = {8192: (2048, 3), 32704: (2044, 15)}
CASES = [(l, m) for l in (0,19,38) for m in (2048,2047,2044,2043)]
ORDER = [0,1, 0,1, 1,0, 1,0, 0,1]  # warmup, then AB BA BA AB
BUILD = rb'''#!/bin/bash
set -euo pipefail
test "$OS_CORE_QUEUE" = 1 && test "$OS_LOCAL_M5_QUEUE" = 1 || exit 1
bin=devicematrix
test ! -e "$bin/bench"
mkdir "$bin/modules"
for b in ../qwen/Apps/BaselineBench/.build/xcode/Build/Products/Release/*.bundle; do
    test -d "$b"
    ln -s "../$b" "$bin/$(basename "$b")"
done
swiftc -module-cache-path "$PWD/$bin/modules" -O -whole-module-optimization \
    -parse-as-library -swift-version 5 -package-name BaselineBench \
    -target arm64-apple-macos14.0 -I lib -I headers/Cmlx -I headers/shims -I headers/c \
    "$bin"/*.swift lib/*.o -Xlinker -dead_strip -Xlinker -rpath -Xlinker /usr/lib/swift \
    -lc++ -framework Accelerate -framework Metal -o "$bin/bench"
'''


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(raw):
    return sha256(raw).hexdigest()


def is_hash(x):
    return type(x) is str and x != "0" * 64 and re.fullmatch("[0-9a-f]{64}",x)


def read(p, pin=None):
    check(p.is_file() and not p.is_symlink(), "Expected regular file "+p.name)
    raw = p.read_bytes()
    check(pin is None or pin == digest(raw), "Changed input "+p.name)
    return raw


def write(p, data):
    with p.open("xb") as f:
        f.write(data)


def encode(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def parse(raw):
    def pairs(items):
        result = dict(items)
        check(len(result)==len(items),"Duplicate JSON field")
        return result
    def invalid(_):
        raise ValueError("Nonfinite JSON")
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=invalid)


def deps():
    obj,checkpoint,archive,budget = [read(ROOT/p,v) for p,v in DEPENDENCIES.items()]
    # Only a literal dictionary of the 22 linked object hashes. No imported code.
    objects, = [ast.literal_eval(node.value) for node in ast.parse(obj).body
                if isinstance(node,ast.Assign) and getattr(node.targets[0],"id","")=="OBJECTS"]
    check(len(objects)==22 and all(is_hash(v) for v in objects.values()), "Object manifest")
    refs = [parse(line) for line in archive.splitlines()]
    check(len(refs)==78, "Expected archived control geometry")
    return objects,checkpoint,refs,parse(budget)["lengths"]


def local_files():
    checkpoint = deps()[1].split(b"@main private enum PairProbe {")[0]
    for old,new in [(b"files: [MLXArray], n: Int)",b"files: [MLXArray], n: Int, k: Int)"),
                    (b"let columns = packed ? 640 : 80",b"let columns = packed ? k/8 : k/64")]:
        check(checkpoint.count(old)==1,"Reader ABI")
        checkpoint = checkpoint.replace(old,new)
    metal = read(HERE/"device.metal")
    check(b'"""###' not in metal and metal.endswith(b"\n"),"Metal literal")
    return {"Bench.swift":checkpoint+read(HERE/"Bench.swift"),
            "DeviceSource.swift":b'enum DeviceSource {\n    static let metal = ###"""\n'
                                 +metal+b'"""###\n}\n',
            "DeviceMatrix.swift":read(HERE/"DeviceMatrix.swift"), "build.sh":BUILD}


def manifest():
    staged = dict(CONTROL, **{k:digest(v) for k,v in local_files().items()})
    return dict(staged=staged,inputs=DEPENDENCIES,sdk=HEADERS,
                local={k:digest(read(HERE/k)) for k in LOCAL},
                controls={"8192":"m5extended","32704":"m5attnl"})


def generated(root):
    files = local_files()
    for name,pin in CONTROL.items():
        files[name]=read(root/"sourcem5attnl"/name,pin)
        if name.startswith("M5Packed"):
            read(root/"sourcem5extended"/name,pin)
    files["manifest.json"] = encode(manifest())
    return files


def stage(root):
    files = generated(root)
    folder = root/PROBE
    folder.mkdir(mode=0o700)
    for name,data in files.items():
        write(folder/name,data)
    return digest(files["manifest.json"])


def layout(executable):
    check(is_hash(executable),"Invalid bench hash")
    return dict(schema=1,stage=manifest(),objects=deps()[0],executable=executable,
                device=DEVICE,ram_bytes=48<<30,cases=CASES,order=ORDER,warmup_pairs=1,
                timeout_s=TIMEOUT,power="AC Power",swapouts=0,
                primary="block",exploratory="all",roles=["producer","down","block","all"],
                advance="Both lengths, exact producer, primary FFN, >=3% exclusive proxy per length, "
                        ">=4/6 shape wins including >=2/3 full. Never promote exploratory results.",
                oracle="MLX affine4 BF16, FP32 packed K16, real checkpoint, seeded normal BF16",
                clock="Host ns from graph creation through GPU completion, expansion inside every call")


def inputs(root):
    sdk = Path("/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/"
               "SDKs/MacOSX.sdk/System/Library/Frameworks/MetalPerformancePrimitives.framework/Headers")
    kit, = Path("/var/run/com.apple.security.cryptexd/mnt").glob(
        "com.apple.MobileAsset.MetalToolchain-v27.2.47.0.*/Metal.xctoolchain/"
        "usr/metal/32023/lib/clang/32023/include/metal")
    for header,pin in HEADERS.items():
        read((kit if header.startswith("metal_") else sdk)/header,pin)
    folder = root/PROBE
    files = generated(root)
    check(folder.is_dir() and not folder.is_symlink()
          and all(read(folder/k)==v for k,v in files.items())
          and {p.name for p in folder.glob("*.swift")}=={k for k in files if k.endswith(".swift")},
          "Study source drift")
    check({p.name:digest(read(p)) for p in (root/"lib").glob("*.o")}==deps()[0],"Object drift")
    check(os.access(folder/"bench",os.X_OK),"Executable required")
    return encode(layout(digest(read(folder/"bench"))))


def register(root,out):
    plan = inputs(root)
    out.mkdir(mode=0o700,parents=True)
    (out/"records").mkdir(mode=0o700)
    write(out/"records"/"plan.json",plan)
    return digest(plan)


def status():
    power = subprocess.check_output(["/usr/bin/pmset","-g","batt"],text=True,timeout=10)
    vmstat = subprocess.check_output(["/usr/bin/vm_stat"],text=True,timeout=10)
    entries = re.findall(r"^Swapouts:\s+(\d+)",vmstat,re.M)
    check(len(entries)==1,"Missing swap-out counter")
    return power.splitlines()[0].split("'")[1],int(entries[0])


def run(root,out,pin):
    check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1","Queue lock required")
    check(os.getenv("OSCILLA_MODEL_DIR")=="../qwen/profile","Expected installed checkpoint")
    plan = inputs(root)
    records = out/"records"
    check(not records.is_symlink() and {p.name for p in records.iterdir()}=={"plan.json"}
          and digest(plan)==pin and read(records/"plan.json")==plan, "Wrong registration or reused run")
    start_power,before = status()
    check(start_power=="AC Power","AC required")
    samples = records/"samples.jsonl"
    with samples.open("xb") as stream:
        start,wall = time.monotonic_ns(),time.time_ns()
        subprocess.run([root/PROBE/"bench"],cwd=root,stdin=subprocess.DEVNULL,stdout=stream,
                       check=True,timeout=TIMEOUT)
        elapsed,observed = time.monotonic_ns()-start,time.time_ns()-wall
    end_power,after = status()
    check(inputs(root)==plan,"Build changed")
    clock = dict(elapsed_ns=elapsed,wall_ns=observed,start_power=start_power,end_power=end_power,
                 swapouts=after-before,samples_sha256=digest(read(samples)),registration=pin)
    write(records/"clock.json",encode(clock))


def expected(archive,layer,m):
    """The archived down input was random. Only reuse its weight digest."""
    roles = {r["role"]:r for r in archive if (r["layer"],r["m"])==(layer,m)}
    refs = [None]*4
    if m>=2047:
        gate,up = roles["gate_proj"],roles["up_proj"]
        keys = gate["weights_sha256"]+up["weights_sha256"]
        refs[:2] = [gate["reference_sha256"],up["reference_sha256"]]
        x = gate["input_sha256"]
        check(up["input_sha256"]==x,"Archived input mismatch")
    else:
        pair = roles["gate_up_swiglu"]
        keys = pair["weights_sha256"]
        refs[2] = pair["reference_sha256"]
        x = pair["input_sha256"]
    return dict(device=DEVICE,ram_bytes=48<<30,layer=layer,m=m,seed=17+5120+m,guards=8,
                weights=keys+roles["down_proj"]["weights_sha256"],input=x,timed_errors=0),refs


def inspect(record,layer,m,archive):
    fixed,refs = expected(archive,layer,m)
    check(type(record) is dict and set(record)==set(fixed)|{"refs","expansion_errors",
          "producer_errors","down_errors","times"}
          and encode({k:record[k] for k in fixed})==encode(fixed),"Wrong shape or input")
    check(type(record["refs"]) is list and len(record["refs"])==4 and
          all(is_hash(value) and (ref is None or value==ref)
              for value,ref in zip(record["refs"],refs)),"Invalid BF16 reference")
    e,a,b = (record[k+"_errors"] for k in ("expansion","producer","down"))
    for field,limits in [(e,[5120*17408]*3),(a,[17408*m]*4),(b,[5120*m]*3)]:
        check(type(field) is list and len(field)==len(limits) and
              all(type(x) is int and 0<=x<=limit for x,limit in zip(field,limits)), "Invalid mismatch count")
    producer = not any(e[:2]+a)
    consumer = not any(e[2:]+b)
    allowed = ({"producer","block"} if producer else set()) | ({"down"} if consumer else set())
    if producer and consumer:
        allowed.add("all")
    check(type(record["times"]) is dict and set(record["times"])==allowed, "Untested or inexact branch")
    total = 0
    times = {}
    for role,samples in record["times"].items():
        check(type(samples) is list and len(samples)==len(ORDER),"Incomplete pairs")
        for triple,arm in zip(samples,ORDER):
            check(type(triple) is list and len(triple)==3 and all(type(x) is int for x in triple)
                  and triple[0]==arm and 0<triple[1]<TIMEOUT*10**9 and 0<=triple[2]<=48<<30,
                  "Invalid order, time or MLX growth")
            total += triple[1]
        measured = samples[2:]
        times[role] = [sum(sorted(t for i,t,_ in measured if i==arm)[1:3]) for arm in (0,1)]
    return dict(layer=layer,m=m,expansion=e,producer=a,down=b,twice_median_ns=times),total


def analyze(rows, n, ac):
    width,full = SPECS[n]
    chunk = [r for r in rows if r["m"] in (width,width-1)]
    check(len(chunk)==6,"Incomplete geometry")
    ffn = ac["measured_clocks"]["ffn"]
    exclusive = ffn["command_exclusive_ns"]
    window = ac["prompt_window_ns"]
    out = {}
    for role in ("producer","down","block","all"):
        if any(role not in r["twice_median_ns"] for r in chunk):
            out[role] = dict(eligible=False)
            continue
        pairs = [(r["m"]==width, *r["twice_median_ns"][role]) for r in chunk]
        old,new = [sum((full if r[0] else 1)*r[arm] for r in pairs) for arm in (1,2)]
        wins = sum(t<c for _,c,t in pairs)
        full_wins = sum(t<c and wide for wide,c,t in pairs)
        out[role] = dict(eligible=True,weighted_control_ns=old/6,weighted_candidate_ns=new/6,
                         saved_pct=100*(old-new)/old,wins=wins,full_wins=full_wins)
        if role in ("block","all"):
            # Shares bracket an attribution sensitivity, not a speed guarantee.
            fraction = (old-new)*exclusive/(old*window)
            ops = 6*17408*5120*(n-1)
            out[role].update(useful_control_tops=6*ops/old/1000, useful_candidate_tops=6*ops/new/1000,
                             estimated_exclusive_wait_saved_pct=100*fraction,
                             estimated_union_wait_saved_pct=100*(old-new)*ffn["command_union_ns"]/(old*window),
                             estimated_exclusive_wait_s=ac["clean_ttft_s"]*(1-fraction),
                             clears_threshold=(wins>=4 and full_wins>=2 and
                                               100*(old-new)*exclusive>=3*old*window))
    return dict(route=ac["route"],baseline_s=ac["clean_ttft_s"],stats=out,
                minimum_block_saving_pct=3*window/exclusive,
                historical_targets=ac["scenarios"]["historical_targets"],
                passed=out["block"].get("clears_threshold",False))


def summarize(raw,clock,pin):
    check(type(clock) is dict and set(clock)=={"samples_sha256","registration","elapsed_ns","wall_ns",
          "start_power","end_power","swapouts"} and clock["samples_sha256"]==digest(raw)
          and clock["registration"]==pin and clock["start_power"]==clock["end_power"]=="AC Power"
          and type(clock["swapouts"]) is int and clock["swapouts"]==0
          and all(type(clock[k]) is int and 0<clock[k]<=TIMEOUT*10**9 for k in ("elapsed_ns","wall_ns"))
          and abs(clock["elapsed_ns"]-clock["wall_ns"])<500_000_000, "Unverified or interrupted run")
    lines = raw.splitlines()
    check(len(lines)==len(CASES) and raw.endswith(b"\n"),"Need all 12 complete shapes")
    _,_,archive,budget = deps()
    rows,elapsed,growth,checks = [],0,0,0
    for line,(l,m) in zip(lines,CASES):
        rec = parse(line)
        row,ns = inspect(rec,l,m,archive)
        for series in rec["times"].values():
            growth = max(growth,max(t[2] for t in series))
            checks += len(series)
        rows.append(row)
        elapsed += ns
    for i in (0,4,8):
        check(all(rows[i]["expansion"]==r["expansion"] for r in rows[i:i+4]),"Expansion audit drift")
    check(elapsed<clock["elapsed_ns"],"Timings exceed process elapsed")
    results = {str(n):analyze(rows,n,budget[str(n)]) for n in SPECS}
    return dict(eligible_for_release=False,synthetic_inputs=True,real_checkpoint=True,
                lengths=results,per_case=rows,checked_warm_and_measured_outputs=checks,
                primary_exact=all("block" in r["twice_median_ns"] for r in rows),
                all_exact=all("all" in r["twice_median_ns"] for r in rows),
                advance_primary=all(v["passed"] for v in results.values()),
                elapsed_s=clock["elapsed_ns"]/1e9,peak_mlx_increment_bytes=growth,
                swapouts=0,power=clock["start_power"],
                scope="Synchronized host ns including expansion. Peak MLX growth is not footprint. "
                      "One layer at a time. Wait models are extrapolations from older AC controls.")


def replay(out,pin,evidence=None):
    records = Path(out)/"records"
    check(not records.is_symlink() and records.is_dir()
          and {p.name for p in records.iterdir()}=={"plan.json","clock.json","samples.jsonl"}
          and all(not p.is_symlink() and p.is_file() and 0<p.stat().st_size<=2**20
                  for p in records.iterdir()),"Expected exactly one complete trial")
    files = {p.name:read(p) for p in records.iterdir()}
    plan = files["plan.json"]
    check(digest(plan)==pin,"Wrong registration receipt")
    registered = parse(plan)
    check(type(registered) is dict and "executable" in registered
          and encode(layout(registered["executable"]))==plan,"Registration drift")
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
