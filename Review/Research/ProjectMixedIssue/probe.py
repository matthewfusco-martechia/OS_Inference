"""Single-use synthetic M5 mixed matrix issue test. Replay is CPU-only."""
from argparse import ArgumentParser
from fractions import Fraction
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import runpy
from statistics import median
import subprocess
import time

HERE=Path(__file__).resolve().parent
S=runpy.run_path(str(HERE/"stage.py"))
check,read,enc,sha,SHAPES,ORDER,PRIOR=[S[k] for k in
        ("require","read","enc","digest","SHAPES","ORDER","PRIOR")]
SHADER="586e77089582632c6c1e3419cdd077c936b15aefb1aa468c0780c231eff39d7b"
DEVICE="Apple M5 Pro"
TIMEOUT=120
RATES={8192:37.39,32704:42.13}
NAMES=["nax_nax","nax_classic","classic_classic"]


def parse(data):
    def unique(pairs):
        check(len(pairs)==len(dict(pairs)),"duplicate field")
        return dict(pairs)
    def invalid(_):
        raise ValueError("non-finite")
    return json.loads(data,object_pairs_hook=unique,parse_constant=invalid)


def valid(v):
    return type(v) is str and v!="0"*64 and bool(re.fullmatch("[0-9a-f]{64}",v))


@lru_cache
def inputs(kind):
    return [sha(S["fixture"](kind,left)) for left in (True,False)]


def plan(binary):
    check(valid(binary),"binary digest")
    return enc(dict(schema=1,stage=sha(S["manifest"](SHADER)),shader=SHADER,binary=binary,device=DEVICE,
        ram=48<<30,timeout_s=TIMEOUT,power="AC Power",swapouts=0,shapes_kn=SHAPES,rows_padded=2048,
        fixtures=["k8_cancellation","dyadic","mixed"],inputs=[inputs(i) for i in range(3)],
        reference_tail_sha256=PRIOR,step=16,words_per_step=8192,columns_per_tile=64,
        first_dispatch_fraction=[11,16],methods=NAMES,order=ORDER,warmups=3,
        projection_only_threshold_tops=RATES,
        stop="Adversarial or archived FP32 or BF16 difference before timing. Require all timed FP32 words.",
        decision="Descriptive only. Both shape medians improve over both homogeneous arms, >=5/6 GPU wins "
        "against each, both orders positive and the mixed weighted rate clears the projection-only threshold.",
        promotion=False))


def registration(folder):
    S["sdk"]()
    S["prior"]()
    stage=read(folder/"manifest.json")
    check(not folder.is_symlink() and stage==S["manifest"](SHADER),"manifest")
    for name,pin in parse(stage)["staged"].items():
        read(folder/name,pin)
    return plan(sha(read(folder/"bench")))


def init(folder):
    raw=registration(folder)
    box=folder/"records"
    box.mkdir(mode=0o700)
    with (box/"plan.json").open("xb") as f:
        f.write(raw)
    return sha(raw)


def state():
    def output(*args):
        return subprocess.check_output(args,text=True,timeout=10).strip()
    check(output("/usr/sbin/sysctl","-n","machdep.cpu.brand_string")==DEVICE and
          int(output("/usr/sbin/sysctl","-n","hw.memsize"))==48<<30,"wrong machine")
    return (output("/usr/bin/pmset","-g","batt").splitlines()[0].split("'")[1],
            int(re.search(r"^Swapouts:\s+(\d+)",output("/usr/bin/vm_stat"),re.M)[1]))


def run(folder,pin):
    check(os.environ.get("OS_CORE_QUEUE")==os.environ.get("OS_LOCAL_M5_QUEUE")=="1","locked M5 only")
    box=folder/"records"
    raw=registration(folder)
    check(not box.is_symlink() and digest_matches(raw,pin) and raw==read(box/"plan.json") and
          {p.name for p in box.iterdir()}=={"plan.json"},"changed or attempted")
    power,swap=state()
    check(power=="AC Power","AC only")
    with (box/"events.jsonl").open("xb") as f,(folder/"private.stderr").open("xb") as err:
        start,w=time.monotonic_ns(),time.time_ns()
        try:
            code=subprocess.run(["./bench"],cwd=folder,stdout=f,stderr=err,stdin=subprocess.DEVNULL,
                                timeout=TIMEOUT).returncode
        except (subprocess.TimeoutExpired,KeyboardInterrupt):
            code="interrupted"
        elapsed,wall=time.monotonic_ns()-start,time.time_ns()-w
    after,end_swap=state()
    check(registration(folder)==raw,"changed program")
    clock=dict(pin=pin,events=sha((box/"events.jsonl").read_bytes()),elapsed_ns=elapsed,wall_ns=wall,
               power=[power,after],swapouts=end_swap-swap,exit=code)
    with (box/"clock.json").open("xb") as f:
        f.write(enc(clock))


def digest_matches(raw,pin):
    return valid(pin) and sha(raw)==pin


def compare(aud,i,kind):
    count=SHAPES[i][0]//16*8192
    check(set(aud)=={"words","input","fp32","bf16","reference_tail","bad32","bad16","nonfinite","first_step"}
          and aud["input"]==inputs(kind) and type(aud["words"]) is int and aud["words"]==count,"coverage")
    check(valid(aud["reference_tail"]) and (kind==0 or aud["reference_tail"]==PRIOR[i][kind-1]),
          "archived oracle")
    for typ,bad in (("fp32","bad32"),("bf16","bad16")):
        h=aud[typ]
        check(type(h) is list and len(h)==2 and all(map(valid,h)) and type(aud[bad]) is int and
              0<=aud[bad]<=count and (aud[bad]==0)==(h[0]==h[1]),"words vs trace digest")
    mismatch=aud["bad32"]+aud["bad16"]
    pos=aud["first_step"]
    check(type(pos) is int and 0<=pos<=count//8192 and (mismatch==0)==(pos==0)
          and type(aud["nonfinite"]) is int and 0<=aud["nonfinite"]<=min(mismatch,count)
          and max(aud["bad32"],aud["bad16"])<=count-max(0,pos-1)*8192,"first mismatch")
    return dict(k=SHAPES[i][0],fixture=kind,words=count,first_bad_k=pos*16,
                bad32=aud["bad32"],bad16=aud["bad16"],nonfinite=aud["nonfinite"])


def stats(i,trials):
    k,n=SHAPES[i]
    measured=trials[3:]
    methods={}
    for index,name in enumerate(NAMES):
        rows=[t for t in measured if t["arm"]==index]
        gpu=median(t["gpu_ns"] for t in rows)
        host=median(t["host_ns"] for t in rows)
        methods[name]=dict(median_gpu_ns=gpu,median_host_ns=host,physical_tops=2*2048*k*n/gpu/1000)
    comparisons={}
    for ref in (0,2):
        ordered=[[],[]]
        for j in range(0,len(measured),3):
            group=measured[j:j+3]
            times={t["arm"]:t["gpu_ns"] for t in group}
            sequence=[t["arm"] for t in group]
            ordered[int(sequence.index(1)<sequence.index(ref))].append(times[ref]-times[1])
        wins=sum(v>0 for order in ordered for v in order)
        med=[median(order) for order in ordered]
        ratio=methods[NAMES[1]]["median_gpu_ns"]/methods[NAMES[ref]]["median_gpu_ns"]
        comparisons[NAMES[ref]]=dict(wins=wins,order_median_saved_ns=med,saved_pct=100*(1-ratio),
                                       signal=ratio<1 and wins>=5 and min(med)>0)
    return dict(k=k,n=n,methods=methods,vs=comparisons)


def sensitivity(results,n):
    # Two operation classes priced with the extrapolated large-panel medians.
    widths=[2*5120+2*1024+2*17408,17408]
    rows=n-1
    rates={}
    for arm in NAMES:
        times=[Fraction(r["methods"][arm]["median_gpu_ns"]) for r in results]
        padded=(4 if n==8192 else 16)*2048
        ns=sum(Fraction(39*padded*w,2048*17408)*t for w,t in zip(widths,times))
        rates[arm]=float(2*39*rows*5120*sum(widths)/ns/1000)
    ok=all(v["signal"] for r in results for v in r["vs"].values())
    return dict(estimated_useful_tops=rates,threshold_tops=RATES[n],
                proxy_signal=ok and rates[NAMES[1]]>=RATES[n],promotion=False)


def analyze(events,code,allow_measurement=True):
    check(code=="interrupted" or type(code) is int and -128<code<=255,"exit")
    j=0
    def take():
        nonlocal j
        if j==len(events):
            raise StopIteration
        check(type(events[j]) is dict,"event")
        j+=1
        return events[j-1]
    def expect(obj):
        check(enc(take())==enc(obj),"identity, schedule or shape")
    checks,results=[],[]
    reason=None
    phase="startup"
    serial=timed=0
    try:
        expect(dict(device=DEVICE,ram=48<<30,shader=SHADER))
        phase="arithmetic_pipeline"
        for i in range(2):
            for kind in range(3):
                expect(dict(audit=i,fixture=kind))
                phase="arithmetic_check"
                a=compare(take(),i,kind)
                checks.append(a)
                if a["first_bad_k"]:
                    reason="arithmetic_rejected"
                    break
            if reason:
                break
        if reason is None:
            expect(dict(arithmetic_exact=True))
            phase="timing_pipeline"
            for i,(k,n) in enumerate(SHAPES):
                tiles=2048*n//1024
                expect(dict(timing=i,input=inputs(2),tiles=[tiles*11//16,tiles*5//16]))
                phase="timing_or_guard"
                trials=[]
                for t,arm in enumerate(ORDER):
                    row=take()
                    check(set(row)=={"trial","arm","words","gpu_ns","host_ns"} and
                          all(type(v) is int for v in row.values()) and row["trial"]==t and row["arm"]==arm
                          and row["words"]==2048*n and 0<row["gpu_ns"]<=row["host_ns"]<=TIMEOUT*10**9,
                          "invalid timing record")
                    serial+=row["host_ns"]
                    timed+=1
                    trials.append(row)
                results.append(stats(i,trials))
            phase="completion"
            expect(dict(complete=True))
            if code!=0:
                reason="interrupted_after_output"
    except StopIteration:
        check(code!=0,"truncated successful record")
        reason="interrupted_at_"+phase
    check(j==len(events),"unexpected record after stop")
    if not allow_measurement and reason is None:
        reason="invalid_environment"
    complete=reason is None
    return dict(complete=complete,failure=reason,checks=checks,serial_ns=serial,timing_commands_including_warmups=timed,
                arithmetic_exact=len(checks)==6 and not any(a["first_bad_k"] for a in checks),
                timing_results=results if complete else [],
                sensitivity={str(n):sensitivity(results,n) for n in RATES} if complete else {},
                synthetic_only=True,promotion=False,eligible_for_release=False)


def replay(folder,pin,evidence=None,partial=False):
    box=folder/"records"
    names={p.name for p in box.iterdir()}
    missing="clock.json" not in names
    check(not box.is_symlink() and (not missing or partial) and
          names==({"plan.json","events.jsonl"} if missing else {"plan.json","events.jsonl","clock.json"}),
          "registration or completion receipt")
    raw=read(box/"plan.json")
    check(digest_matches(raw,pin) and plan(parse(raw)["binary"])==raw,"wrong pin or registration")
    f=box/"events.jsonl"
    check(f.is_file() and not f.is_symlink() and f.stat().st_size<1<<20,"event file")
    events=f.read_bytes()
    hashes={"plan.json":pin,"events.jsonl":sha(events)}
    clean=False
    code="interrupted"
    if not missing:
        clock=read(box/"clock.json")
        hashes["clock.json"]=sha(clock)
        c=parse(clock)
        t,w,code,power,swap=c["elapsed_ns"],c["wall_ns"],c["exit"],c["power"],c["swapouts"]
        check(type(t) is type(w) is type(swap) is int and t>0 and type(power) is list and len(power)==2
              and power[0]=="AC Power" and type(power[1]) is str and
              (code=="interrupted" or type(code) is int and -128<code<=255) and
              clock==enc(dict(pin=pin,events=sha(events),elapsed_ns=t,wall_ns=w,power=power,swapouts=swap,exit=code)),
              "clock")
        clean=t<=TIMEOUT*10**9 and w>0 and abs(t-w)<500_000_000 and power[1]=="AC Power" and swap==0
    stamp=sha(enc(hashes))
    check(evidence is None or evidence==stamp,"evidence drift")
    tail=events[events.rfind(b"\n")+1:]
    check(not tail or code!=0,"partial event after success")
    data=events[:-len(tail)] if tail else events
    result=analyze([parse(v) for v in data.splitlines()],code,clean)
    check(missing or result["serial_ns"]<t,"impossible time")
    return dict(result,pin=pin,evidence_sha256=stamp,exit=code,environment_verified=clean,
                clock_missing=missing,incomplete_event_bytes=len(tail))


if __name__=="__main__":
    os.umask(0o077)
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["stage","init","run","replay"])
    parser.add_argument("folder",type=Path)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--evidence")
    parser.add_argument("--partial",action="store_true")
    a=parser.parse_args()
    if a.mode=="stage":
        check(a.source,"--source required")
        print(S["stage"](a.folder,a.source,SHADER))
    elif a.mode=="init":
        print(init(a.folder))
    else:
        check(valid(a.pin),"pin required")
        if a.mode=="run":
            check(not a.partial and a.evidence is None,"new run only")
            run(a.folder,a.pin)
        print(json.dumps(replay(a.folder,a.pin,a.evidence,a.partial),allow_nan=False,sort_keys=True))
