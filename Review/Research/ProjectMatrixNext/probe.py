"""One synthetic native affine-U4 falsification. Offline replay needs no SDK or private inputs."""
from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DEVICE="Apple M5 Pro"
# Full chunks before narrow last chunks, gate/up geometry before down.
SHAPES=[[m,k,n] for m in (2048,2044,2047,2043) for k,n in ((5120,17408),(17408,5120))]
ORDER=[0,1, 0,1,1,0, 1,0,0,1, 1,0,0,1, 0,1,1,0]
LIMIT=150
METAL="414bcc2b9c914baafec89476bf8ef30876fdc9731632c0f0f0b0f37f9f13dd0e"
SOURCES={
    "M5PackedSource.swift":"af309b2600f33522a3c5b86a11dd6c46f2f1b622192dad2221e9f1fb0d6b8a9b",
    "M5Packed.swift":"2e55b64c0f896d4508e151156c7d6341d876995b0e3d1bfdcccb9839b12e6f5f",
    "utils.cpp":"5e6368a0c58aa115546589ba46a93b3bb28be2d630935f71bc50c1f0c65dba0b",
}
SDK=Path("/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks")
MPS="MetalPerformanceShaders.framework/Frameworks/"
MPP="MetalPerformancePrimitives.framework/Headers/"
HEADERS={
    MPP+"MPPTensorOpsMatMul2d.h":"2f572492dbdd7328799522fb4dd00094f8d6c59537ed4b7a5734b6725303f1b0",
    MPP+"__impl/MPPTensorOpsMatMul2dImpl.h":"7b344600caeca7391f15b113654d77faf99832f445ac23cb764f28d92910bdbb",
    MPS+"MPSCore.framework/Headers/MPSCoreTypes.h":"40193d240694abb1de0410e7aa6470270994eecdad55a928a409e302cfd99169",
    MPS+"MPSCore.framework/Headers/MPSNDArray.h":"def688e117d738abd495fd824cabba5628f3a4eac9e70b728d102e0fb370a909",
    MPS+"MPSNDArray.framework/Headers/MPSNDArrayQuantization.h":"fb2a2ba6bb3f9ce84f094117d3bddc5e48a248a0b0ee961ed6e7cdbf4bff4090",
    MPS+"MPSNDArray.framework/Headers/MPSNDArrayQuantizedMatrixMultiplication.h":"92bf749257f3d169cec772a633634286c7b34b2343efd147cae65b376bc3e433",
    MPS+"MPSNDArray.framework/Headers/MPSNDArrayMatrixMultiplication.h":"8af7dfd2a7929aaed64cb3f6ba08ff08cafd91a47fc1b4e4c75effc295a28679",
    MPS+"MPSNDArray.framework/Headers/MPSNDArrayKernel.h":"07282f0300710303add88ea3a0ba53cf69a9587cf5ab4bda785c1bbabed21748",
    "MetalPerformanceShadersGraph.framework/Headers/MPSGraphQuantizationOps.h":"a70eabb92e08911e3263fcbb71107d172457501745a5f90ff7a3519f4426b065",
}
ARCHIVE={
    "Research/ProjectBlockBudget/report.json":"9ceb6b9f157db1d019760cbd2321d499742683f890d350b6e9bbf4ad16404964",
    "Research/ProjectArithmeticRates/report.json":"5ed046ab119e0e156fa9cb7f508f1a8eaa93a96c5b47bad2a828762d2eb8f146",
}
BUILD=b"""#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test "$OS_LOCAL_M5_QUEUE" = 1 && test "$OS_CORE_QUEUE" = 1 || exit 1
test ! -e bench && test ! -L bench || exit 1
xcrun clang++ -std=c++20 -O3 -fobjc-arc -fblocks -mmacosx-version-min=26.0 probe.mm \\
    -framework Foundation -framework Metal -framework MetalPerformanceShaders -o bench
"""


def check(ok,why):
    if not ok:
        raise ValueError(why)


def valid(x):
    return type(x) is str and x!="0"*64 and bool(re.fullmatch("[0-9a-f]{64}",x))


def enc(x):
    return (json.dumps(x,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n").encode()


def parse(raw):
    def uniq(items):
        check(len(items)==len(dict(items)),"duplicate field")
        return dict(items)
    def invalid(_):
        raise ValueError("non-finite JSON")
    return json.loads(raw,object_pairs_hook=uniq,parse_constant=invalid)


def digest(b):
    return sha256(b).hexdigest()


def read(p,pin=None):
    check(p.is_file() and not p.is_symlink() and 0<p.stat().st_size<4<<20,"invalid file "+p.name)
    raw=p.read_bytes()
    check(pin is None or digest(raw)==pin,"changed "+p.name)
    return raw


def write(p,raw):
    with p.open("xb") as f:
        f.write(raw)


def budget():
    # Give the new products ALL exclusive FFN time, including the activation.
    block,ar=[json.loads(read(ROOT/name,pin),parse_float=Fraction)["lengths"]
              for name,pin in ARCHIVE.items()]
    out={}
    for n in ("8192","32704"):
        b,r=block[n],ar[n]
        original,current=[r["ac_means_s"][a] for a in ("original","current")]
        # Avoid binary floating-point until reporting the sensitivity.
        share=Fraction(b["measured_clocks"]["ffn"]["command_exclusive_ns"],10**9)/b["profile_ttft_s"]
        work=2*39*(int(n)-1)*5120*17408*3
        out[n]=dict(ffn_ops=work,ffn_s=float(share*current),cuts={})
        for pct in (30,60):
            room=share*current-current+original*Fraction(100-pct,100)
            out[n]["cuts"][str(pct)]=dict(available_s=float(room),
                need_tops=float(work/room/10**12) if room>0 else None)
    return out


def material(pb,mlx):
    for name,pin in HEADERS.items():
        read(SDK/name,pin)
    for directory in ("sourcem5extended","sourcem5attnl"):
        read(pb/directory/"M5Packed.swift",SOURCES["M5Packed.swift"])
        packed=read(pb/directory/"M5PackedSource.swift",SOURCES["M5PackedSource.swift"])
    utils=read(mlx/"Source/Cmlx/mlx-generated/utils.cpp",SOURCES["utils.cpp"])
    preamble=utils.split(b'return R"preamble(')[1].split(b')preamble";')[0]
    vector=packed.split(b'static let vector = ###"""\n')[1].split(b'\n"""###')[0]
    entry,cast=read(HERE/"control.metal").split(b"// @ONCE\n")
    raw=preamble+vector+b"\n"+entry.replace(b"@TYPE",b"float")+entry.replace(b"@TYPE",b"bfloat16_t")+cast
    check(digest(raw)==METAL,"packed reference drift")
    return raw


def files():
    def array(a):
        return json.dumps(a).replace("[","{").replace("]","}")
    layout=f"constexpr unsigned order[]={array(ORDER)};\nconstexpr int shapes[][3]={array(SHAPES)};\n"
    return {"probe.mm":read(HERE/"probe.mm"),"layout.h":layout.encode(),"build.sh":BUILD}


def stage_manifest():
    return enc(dict(schema=1,local={p:digest(read(HERE/p)) for p in ("probe.py","control.metal","probe.mm")},
        headers=HEADERS,packed=SOURCES,archive=ARCHIVE,
        staged=dict({k:digest(v) for k,v in files().items()},**{"control.metal":METAL})))


def stage(folder,pb,mlx):
    kernel=material(pb,mlx)
    manifest=stage_manifest()
    folder.mkdir(mode=0o700)
    for name,raw in {**files(),"control.metal":kernel,"manifest.json":manifest}.items():
        write(folder/name,raw)
    return digest(manifest)


def plan(exe):
    check(valid(exe),"executable")
    return enc(dict(schema=1,study="affine_ndarray_01",stage=digest(stage_manifest()),executable=exe,
        budget=budget(),hardware=DEVICE,ram=48<<30,power="AC Power",max_seconds=LIMIT,
        shapes=SHAPES,order=ORDER,warm_pairs=1,
        operands="Synthetic BF16 times UInt4, signed BF16 scale plus BF16 minValue per 64. FP32 then BF16.",
        control="naxlocal64 striped single product, same vector header. Gate/up geometry once, down once.",
        intent="First failure retires all. Unreached shapes are untested. No alternate type, layout or backend.",
        decision="All 8 exact FP32/BF16. Each shape >=6/8 GPU wins, lower GPU and host medians, both "
            "GPU order medians improve. Per-length weighted host and GPU rate >= 30% FFN-only requirement. "
            "Synthetic screen only. No model, TTFT, power-efficiency, process memory or release finding."))


def registration(folder):
    check(not folder.is_symlink() and read(folder/"manifest.json")==stage_manifest(),"stage changed")
    for name,pin in parse(stage_manifest())["staged"].items():
        read(folder/name,pin)
    for name,pin in HEADERS.items():
        read(SDK/name,pin)
    return plan(digest(read(folder/"bench")))


def state():
    def output(*args):
        return subprocess.check_output(args,text=True,timeout=10).strip()
    check(output("/usr/sbin/sysctl","-n","machdep.cpu.brand_string")==DEVICE
          and int(output("/usr/sbin/sysctl","-n","hw.memsize"))==48<<30
          and output("/usr/bin/pmset","-g","batt").splitlines()[0].split("'")[1]=="AC Power",
          "host or AC")
    return int(re.search(r"^Swapouts:\s+(\d+)",output("/usr/bin/vm_stat"),re.M)[1])


def run(folder,pin):
    check(os.environ.get("OS_CORE_QUEUE")==os.environ.get("OS_LOCAL_M5_QUEUE")=="1","exclusive queue")
    box=folder/"records"
    raw=registration(folder)
    check(digest(raw)==pin and raw==read(box/"plan.json") and
          {p.name for p in box.iterdir()}=={"plan.json"},"changed or attempted")
    swaps=state()
    with (box/"events.jsonl").open("xb") as f,(folder/"private.stderr").open("xb") as err:
        t,w=time.monotonic_ns(),time.time_ns()
        proc=subprocess.run(["./bench"],cwd=folder,stdout=f,stderr=err,stdin=subprocess.DEVNULL,timeout=LIMIT)
        elapsed,wall=time.monotonic_ns()-t,time.time_ns()-w
    check(state()==swaps and registration(folder)==raw,"swapout, host or source drift")
    write(box/"clock.json",enc(dict(pin=pin,elapsed_ns=elapsed,wall_ns=wall,power=["AC Power"]*2,
        swapouts=0,exit=proc.returncode,events=digest(read(box/"events.jsonl")))))


def score(times,m,k,n):
    check(type(times) is list and len(times)==len(ORDER),"missing pair")
    for row,arm in zip(times,ORDER):
        check(type(row) is list and len(row)==3 and all(type(v) is int for v in row)
              and row[0]==arm and 0<row[1]<=row[2]<=LIMIT*10**9,"clock or order")
    pairs=[times[i:i+2] for i in range(2,len(times),2)]
    gpu=[median(g for a,g,h in times[2:] if a==i) for i in (0,1)]
    host=[median(h for a,g,h in times[2:] if a==i) for i in (0,1)]
    savings=[[(b[1]-a[1] if first else a[1]-b[1]) for a,b in pairs if a[0]==first] for first in (0,1)]
    wins=sum(x>0 for group in savings for x in group)
    line=all(median(group)>0 for group in savings) and wins>=6 and gpu[1]<gpu[0] and host[1]<host[0]
    return dict(wins=wins,gpu_ns=gpu,host_ns=host,pair_median_saved_ns=[median(g) for g in savings],
             useful_tops=[2*m*k*n/g/1000 for g in gpu],timing_pass=line)


def assess(rows,complete):
    result={}
    for length,summary in budget().items():
        width,chunks=(2048,4) if length=="8192" else (2044,16)
        ids=[i for i,(m,k,n) in enumerate(SHAPES) if m in (width,width-1)]
        if any("timing_pass" not in rows[i] for i in ids):
            result[length]=dict(advance=False,timing_complete=False)
            continue
        out=dict(timing_complete=True,need_tops=summary["cuts"]["30"]["need_tops"])
        for key in ("gpu","host"):
            times=[39*sum((chunks-1 if SHAPES[i][0]==width else 1)*(2 if SHAPES[i][1]==5120 else 1)
                    *rows[i][key+"_ns"][a] for i in ids) for a in (0,1)]
            out[key+"_tops"]=[summary["ffn_ops"]/t/1000 for t in times]
        out["advance"]=bool(complete and all(rows[i]["timing_pass"] for i in ids)
                      and min(out["gpu_tops"][1],out["host_tops"][1])>=out["need_tops"])
        result[length]=out
    return result


def analyze(events,code):
    # Only a nonzero process exit can truncate a shape. Never infer API support from its declaration.
    check(type(code) is int and -128<code<=255,"exit")
    check(events and enc(events[0])==enc(dict(device=DEVICE,ram=48<<30,source=METAL)),"identity")
    rows=[dict(m=m,k=k,n=n,status="not_run") for m,k,n in SHAPES]
    j,serial,reason,seen=1,0,None,set()
    def next_event():
        nonlocal j
        check(type(events[j]) is dict,"event")
        j+=1
        return events[j-1]
    phase="control_setup"
    current=None
    try:
        for i,(m,k,n) in enumerate(SHAPES):
            begin=next_event()
            check(enc(begin)==enc(dict(begin=i,m=m,k=k,n=n)),"unregistered geometry")
            current=rows[i]
            phase="control"
            ref=next_event()
            check(set(ref)=={"inputs","oracle","words","witness"} and type(ref["words"]) is int
                  and ref["words"]==m*n and type(ref["witness"]) is int and ref["witness"]==5
                  and type(ref["inputs"]) is list and len(ref["inputs"])==4
                  and type(ref["oracle"]) is list and len(ref["oracle"])==2,"control")
            for val in ref["inputs"]+ref["oracle"]:
                check(valid(val) and val not in seen,"missing or duplicated numerical proof")
                seen.add(val)
            phase="mps_layout"
            check(enc(next_event())==enc(dict(aliases=3,group=64,dtype="bf16_u4_bf16_bf16_f32")),"layout")
            phase="mps_command"
            audit=next_event()
            check(set(audit)=={"bad32","bad16","nonfinite","candidate","witness_misses"}
                  and all(type(audit[k]) is int and 0<=audit[k]<=m*n for k in ("bad32","bad16","nonfinite"))
                  and type(audit["candidate"]) is list and len(audit["candidate"])==2
                  and all(valid(v) for v in audit["candidate"]),"candidate")
            misses=audit["witness_misses"]
            check(type(misses) is list and all(type(v) is int and 0<=v<5 for v in misses)
                  and misses==sorted(set(misses)) and len(misses)<=audit["bad32"]
                  and audit["nonfinite"]<=audit["bad32"]+audit["bad16"],"witness")
            for jx,name in enumerate(("bad32","bad16")):
                check((audit[name]==0)==(audit["candidate"][jx]==ref["oracle"][jx]),"word/hash conflict")
            current.update({k:v for k,v in audit.items() if k!="candidate"},words=m*n)
            if audit["bad32"] or audit["bad16"] or audit["nonfinite"]:
                current["status"]=reason="numerical_failure"
                check(code==0,"inconsistent numerical stop")
                break
            phase="timed_verification"
            timed=next_event()
            check(set(timed)=={"times","guards","inputs_unchanged"} and timed["guards"] is True
                  and timed["inputs_unchanged"] is True,"guard or modified input")
            current.update(score(timed["times"],m,k,n),status="exact")
            serial+=sum(t[2] for t in timed["times"])
            current=None
            phase="between_shapes"
        if reason is None:
            check(enc(next_event())==enc(dict(complete=True)) and code==0,"incomplete")
    except IndexError:
        check(code!=0 and j==len(events),"missing evidence")
        reason="stopped_at_"+phase
        if current is not None:
            current["status"]=reason
    check(j==len(events),"extra attempt")
    return dict(complete=reason is None,failure=reason,exit=code,rows=rows,
            lengths=assess(rows,reason is None),serial_ns=serial,release_qualified=False)


def replay(folder,pin,evidence=None):
    box=folder/"records"
    names=("plan.json","clock.json","events.jsonl")
    check(not box.is_symlink() and {p.name for p in box.iterdir()}==set(names),"archive")
    data={k:read(box/k) for k in names}
    check(digest(data["plan.json"])==pin and plan(parse(data["plan.json"])["executable"])==data["plan.json"],
          "unknown registration")
    stamp=digest(enc({k:digest(v) for k,v in data.items()}))
    check(evidence is None or stamp==evidence,"wrong evidence")
    clock=parse(data["clock.json"])
    t,w,code=clock["elapsed_ns"],clock["wall_ns"],clock["exit"]
    check(type(t) is type(w) is int and 0<t<=LIMIT*10**9 and w>0 and abs(t-w)<500_000_000
          and data["clock.json"]==enc(dict(pin=pin,elapsed_ns=t,wall_ns=w,power=["AC Power"]*2,
              swapouts=0,exit=code,events=digest(data["events.jsonl"]))),"clock")
    result=analyze([parse(l) for l in data["events.jsonl"].splitlines()],code)
    check(result["serial_ns"]<t,"impossible serial duration")
    return dict(result,pin=pin,evidence_sha256=stamp,elapsed_s=t/1e9)


if __name__=="__main__":
    os.umask(0o077)
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["stage","init","run","replay","budget"])
    p.add_argument("folder",nargs="?",type=Path)
    p.add_argument("--pbench",type=Path)
    p.add_argument("--mlx",type=Path)
    p.add_argument("--pin")
    p.add_argument("--evidence")
    a=p.parse_args()
    if a.mode=="budget":
        print(json.dumps(budget(),indent=2,sort_keys=True))
    elif a.mode=="stage":
        check(a.folder and a.pbench and a.mlx,"stage OUT --pbench PB --mlx MLX")
        print(stage(a.folder,a.pbench,a.mlx))
    elif a.mode=="init":
        raw=registration(a.folder)
        box=a.folder/"records"
        box.mkdir(mode=0o700)
        write(box/"plan.json",raw)
        print(digest(raw))
    else:
        check(valid(a.pin),"pin required")
        if a.mode=="run":
            check(a.evidence is None,"already seen")
            run(a.folder,a.pin)
        print(json.dumps(replay(a.folder,a.pin,a.evidence),sort_keys=True,allow_nan=False))
