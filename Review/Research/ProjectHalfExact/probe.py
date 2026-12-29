"""Synthetic K16 representation test. Only the single registered run may use Metal."""
from argparse import ArgumentParser
from fractions import Fraction
import json
import os
from pathlib import Path
import runpy
from statistics import median
import struct
import subprocess
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
S = SimpleNamespace(**runpy.run_path(str(HERE/"stage.py")))
check, read, sha, enc, valid, parse = S.check, S.read, S.sha, S.enc, S.D.valid, S.D.parse
DEVICE, RAM, LIMIT = "Apple M5 Pro", 48 << 30, 120
SHARE = "13aef60c51546760862a0799d37a122f3b35dd634a3c148f03ddef60d74c0216"
MODES = ("hot", "charged")
START = dict(device=DEVICE,ram=RAM,shader=S.PROGRAM,fixtures=sha(S.data()[1]))


def weights(n):
    scale = 2*(n-1)*39*5120
    return [scale*(2*5120+2*1024+2*17408), scale*17408, scale*n//2, scale*n//2]


def budget(n):
    groups = json.loads(read(HERE.parent/"ProjectAmdahl/report.json",SHARE))["lengths"][str(n)]["profile"]["groups"]
    check(sum(weights(n))==groups["combined"]["useful_ops"] and
          sum(weights(n)[:2])==groups["projections"]["useful_ops"],"work coverage")
    r = S.archive()[1][str(n)]
    current = r["mean_s"]["current"]
    floor = current*(1-groups["combined"]["share"][1])
    return dict(current_s=current, goal30_s=r["target30_s"], goal60_s=r["target60_s"],
                fixed_s=floor, required30_tops=sum(weights(n))/(r["target30_s"]-floor)/1e12,
                required60_tops=sum(weights(n))/(r["target60_s"]-floor)/1e12)


def plan(binary):
    check(valid(binary),"executable digest")
    return enc(dict(schema=1, identity=START, stage=sha(S.manifest()), binary=binary,
                    fixture_types=S.F.TESTS, shifts=[-8,8], projection_or_qk="reciprocal",
                    pv="unchanged FP32 left, zero shift only", shape=S.SHAPES,
                    modes=MODES, arms=["BF16","certified_half"], order=S.ORDER,
                    timed_shape_indices=S.TIMED, warmup_rows=4, pairs=8, timeout_s=LIMIT,
                    power="AC Power", swapouts=0, ac02=S.AC, profiles=SHARE,
                    costs={str(n):dict(budget(n),work=weights(n)) for n in (8192,32704)},
                    stop="First FP32, BF16 or route discrepancy stops the study. Every K16 step checked.",
                    gate="Both modes and all four classes: >=6/8 GPU wins, each median lower, "
                         "positive median difference each order. Both modes >=40 weighted TOP/s per length.",
                    checkpoint=False, promotion=False))


def registration(folder):
    S.sdk()
    m = read(folder/"manifest.json")
    check(not folder.is_symlink() and m==S.manifest(),"stage changed")
    for name,digest in parse(m)["staged"].items():
        read(folder/name,digest)
    return plan(sha(read(folder/"bench")))


def init(folder):
    raw=registration(folder)
    box=folder/"records"
    box.mkdir(mode=0o700)
    with (box/"plan.json").open("xb") as f:
        f.write(raw)
    return sha(raw)


def run(folder,pin):
    flags=("OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE","OS_REQUIRE_POWER")
    check(all(os.getenv(x)=="1" for x in flags),"exclusive AC queue required")
    raw=registration(folder)
    box=folder/"records"
    check(not box.is_symlink() and sha(raw)==pin and read(box/"plan.json")==raw and
          {p.name for p in box.iterdir()}=={"plan.json"},"registered single attempt only")
    power,swap=S.D.state()
    check(power=="AC Power","AC required")
    with (box/"events.jsonl").open("xb") as out,(folder/"private.stderr").open("xb") as err:
        start,w=time.monotonic_ns(),time.time_ns()
        try:
            env={k:os.environ[k] for k in [*flags,"HOME","TMPDIR","LANG","PATH"] if k in os.environ}
            code=subprocess.run(["./bench"],env=env,cwd=folder,stdout=out,stderr=err,
                                stdin=subprocess.DEVNULL,timeout=LIMIT).returncode
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            code="interrupted"
        t,wall=time.monotonic_ns()-start,time.time_ns()-w
    after,end_swap=S.D.state()
    check(registration(folder)==raw,"changed program")
    clock=dict(pin=pin,events=sha(read(box/"events.jsonl")),elapsed_ns=t,wall_ns=wall,
               power=[power,after],swapouts=end_swap-swap,exit=code)
    with (box/"clock.json").open("xb") as f:
        f.write(enc(clock))


def routes(index, kind):
    _,_,n,k,_ = S.SHAPES[index]
    raw,codes = S.F.fixture(n,kind)
    block = b"".join(struct.pack("<I",v)*8 for v in codes)
    return sha(raw),sha(block*(k//32))


def audit(a,idx,kind):
    _,_,n,k,_=S.SHAPES[idx]
    words = 8*16*n*k//16
    data, route = routes(idx,kind)
    fields = {"input","words","first_step","bad32","bad16","nonfinite","fp32","bf16",
              "reference_tail","bad_route","route"}
    check(set(a)==fields and a["input"]==data and all(type(a[x]) is int for x in
          ("words","first_step","bad32","bad16","nonfinite","bad_route")) and a["words"]==words,
          "audit coverage")
    check(valid(a["reference_tail"]) and (kind not in (1,2) or
            a["reference_tail"]==S.archive()[0][idx][kind-1]),"wrong archived reference")
    bad = max(a["bad32"],a["bad16"])
    first = a["first_step"]
    for dtype,count in [("fp32","bad32"),("bf16","bad16")]:
        h=a[dtype]
        check(type(h) is list and len(h)==2 and all(map(valid,h)) and 0<=a[count]<=words
              and (h[0]==h[1])==(a[count]==0),"audit digest inconsistency")
    check(0<=a["bad_route"]<=k//16*8 and valid(a["route"]) and
          (a["bad_route"]>0 or a["route"]==route) and 0<=a["nonfinite"]<=bad and
          0<=first<=k//16 and (first==0)==(bad==0) and bad<=words-max(0,first-1)*8*16*n,"guard or first step")
    return dict(shape=S.SHAPES[idx][0],fixture=S.F.TESTS[kind],first_bad_k=16*first,
                words=words,bad32=a["bad32"],bad16=a["bad16"],bad_route=a["bad_route"])


def stats(idx,trials):
    name,_,n,k,tiles=S.SHAPES[idx]
    result=dict(shape=name,ops=2*16*n*k*tiles)
    for mode,label in enumerate(MODES):
        rows=[r for r in trials[4:] if r["mode"]==mode]
        diffs=[[],[]]
        check(len(rows)==16,"missing pair")
        for j in range(0,16,2):
            x,y=rows[j:j+2]
            check(x["arm"]+y["arm"]==1,"wrong order")
            diffs[x["arm"]].append((x["gpu_ns"]-y["gpu_ns"])*(1-2*x["arm"]))
        check(list(map(len,diffs))==[4,4],"unbalanced")
        def times(key):
            return [median([t[key] for t in rows if t["arm"]==arm]) for arm in (0,1)]
        gpu=times("gpu_ns")
        med=list(map(median,diffs))
        wins=sum(d>0 for pair in diffs for d in pair)
        result[label]=dict(gpu_ns=gpu, host_ns=times("host_ns"), saved_pct=100*(1-gpu[1]/gpu[0]),
              tops=[result["ops"]/ns/1000 for ns in gpu],order_median_saved_ns=med,wins=wins,
              direction_pass=gpu[1]<gpu[0] and min(med)>0 and wins>=6)
    return result


def sensitivity(n,results):
    check([r["shape"] for r in results]==[S.SHAPES[i][0] for i in S.TIMED],"class order")
    scenarios={}
    ops=weights(n)
    b=budget(n)
    for label in MODES:
        totals=[sum(Fraction(r[label]["gpu_ns"][a])*w/r["ops"] for r,w in zip(results,ops))
                for a in (0,1)]
        rates=[Fraction(sum(ops),1000)/ns for ns in totals]
        scenarios[label]=dict(weighted_tops=list(map(float,rates)),
                    priced_arithmetic_s=[float(u/10**9) for u in totals],
                    scenario_with_other_costs_s=b["fixed_s"]+float(totals[1]/10**9),
                    threshold_pass=(rates[1]>=40 and all(r[label]["direction_pass"] for r in results)))
    h,c=[scenarios[k]["priced_arithmetic_s"] for k in MODES]
    return dict(b,**scenarios, incremental_stream_penalty_s=(c[1]-c[0])-(h[1]-h[0]),
                eligible_for_weight_test=all(s["threshold_pass"] for s in scenarios.values()),
                promotion=False)


def analyze(events,code,clean=True):
    check(code=="interrupted" or type(code) is int and -128<=code<=255,"exit")
    j=0
    def take():
        nonlocal j
        if j==len(events):
            raise StopIteration
        j+=1
        check(type(events[j-1]) is dict,"event type")
        return events[j-1]
    def expect(o):
        check(enc(take())==enc(o),"event identity")
    phase="startup"
    stop=None
    checks,results=[],[]
    arithmetic=False
    timed=serial=0
    try:
        expect(START)
        phase="library"
        for i in range(len(S.SHAPES)):
            for kind in range(len(S.F.TESTS)):
                expect(dict(audit=i,fixture=kind))
                phase="audit"
                a=audit(take(),i,kind)
                checks.append(a)
                if a["bad32"] or a["bad16"] or a["bad_route"]:
                    stop="route_rejected" if a["bad_route"] else "arithmetic_rejected"
                    break
            if stop:
                break
        if stop is None:
            expect(dict(arithmetic_exact=True))
            arithmetic=True
            for i in S.TIMED:
                _,_,n,_,tiles=S.SHAPES[i]
                origin=sha(S.F.fixture(n,2)[0])
                phase="timing_setup"
                expect(dict(timing=i,input=[origin,sha(S.F.preconverted(n)),origin]))
                trials=[]
                phase="timing"
                for t,(mode,arm) in enumerate(S.ORDER):
                    r=take()
                    check(set(r)=={"trial","arm","mode","words","gpu_ns","host_ns","bad32","bad_route"}
                          and all(type(x) is int for x in r.values()) and
                          (r["trial"],r["mode"],r["arm"])==(t,mode,arm) and r["words"]==16*n*tiles and
                          0<r["gpu_ns"]<=r["host_ns"]<=LIMIT*10**9 and 0<=r["bad32"]<=r["words"]
                          and 0<=r["bad_route"]<=tiles,"timing or verification")
                    timed+=1
                    serial+=r["host_ns"]
                    if r["bad32"] or r["bad_route"]:
                        stop="timing_word_or_route_difference"
                        break
                    trials.append(r)
                if stop:
                    break
                results.append(stats(i,trials))
            if not stop:
                phase="finish"
                expect(dict(complete=True))
                if code!=0:
                    stop="interrupted_after_result"
    except StopIteration:
        check(code!=0,"unexpected short result")
        stop="interrupted_at_"+phase
    check(j==len(events),"rows after stop")
    if not clean and stop is None:
        stop="unverified_environment"
    ok=stop is None
    return dict(complete=ok,failure=stop,arithmetic_exact=arithmetic,audits=checks,
                checked_trace_words=sum(a["words"] for a in checks),serial_ns=serial,
                timing_commands_including_warmups=timed,results=results if ok else [],
                sensitivity={str(n):sensitivity(n,results) for n in (8192,32704)} if ok else {},
                synthetic_only=True,promotion=False,eligible_for_release=False)


def replay(folder,pin,evidence=None,partial=False):
    box=folder/"records"
    names={p.name for p in box.iterdir()}
    missing="clock.json" not in names
    check(not box.is_symlink() and (not missing or partial) and
          names==({"plan.json","events.jsonl"} if missing else {"plan.json","events.jsonl","clock.json"}),
          "record set")
    raw=read(box/"plan.json")
    check(valid(pin) and sha(raw)==pin and plan(parse(raw)["binary"])==raw,"registration")
    events=read(box/"events.jsonl")
    check(len(events)<1<<20,"event size")
    hashes={"plan.json":pin,"events.jsonl":sha(events)}
    code,clean,t="interrupted",False,0
    if not missing:
        clock=read(box/"clock.json")
        hashes["clock.json"]=sha(clock)
        c=parse(clock)
        t,w,code,power,swap=c["elapsed_ns"],c["wall_ns"],c["exit"],c["power"],c["swapouts"]
        check(type(t) is type(w) is type(swap) is int and t>0 and type(power) is list and
              len(power)==2 and power[0]=="AC Power" and type(power[1]) is str and
              clock==enc(dict(pin=pin,events=sha(events),elapsed_ns=t,wall_ns=w,power=power,swapouts=swap,exit=code)),
              "clock record")
        clean=t<=LIMIT*10**9 and w>0 and abs(w-t)<500_000_000 and power[1]=="AC Power" and swap==0
    stamp=sha(enc(hashes))
    check(evidence is None or stamp==evidence,"evidence pin")
    tail=events[events.rfind(b"\n")+1:]
    check(not tail or code!=0,"trailing bytes")
    result=analyze([parse(v) for v in events[:len(events)-len(tail)].splitlines()],code,clean)
    check(missing or result["serial_ns"]<t,"invalid clock span")
    return dict(result,pin=pin,evidence_sha256=stamp,exit=code,environment_verified=clean,
                clock_missing=missing,incomplete_event_bytes=len(tail))


def main():
    os.umask(0o077)
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["dry","stage","init","run","replay"])
    p.add_argument("folder",nargs="?",type=Path)
    p.add_argument("--source",type=Path,default=S.DEP)
    p.add_argument("--pin")
    p.add_argument("--evidence")
    p.add_argument("--partial",action="store_true")
    a=p.parse_args()
    if a.mode=="dry":
        h=sha(S.shader(a.source))
        check(h==S.PROGRAM,"shader mismatch")
        print(json.dumps(dict(shader=h,stage=sha(S.manifest()),fixtures=START["fixtures"],
                              witnesses=len(S.SHAPES)*len(S.F.TESTS),budget=[budget(n) for n in (8192,32704)])))
        return
    check(a.folder,"folder required")
    if a.mode=="stage":
        print(S.stage(a.folder,a.source))
    elif a.mode=="init":
        print(init(a.folder))
    else:
        check(valid(a.pin),"plan pin")
        if a.mode=="run":
            check(not a.partial and a.evidence is None,"fresh attempt only")
            run(a.folder,a.pin)
        print(json.dumps(replay(a.folder,a.pin,a.evidence,a.partial),allow_nan=False,sort_keys=True))


if __name__=="__main__":
    main()
