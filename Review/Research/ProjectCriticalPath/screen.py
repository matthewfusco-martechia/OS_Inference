"""Preregister, execute once under the owner's lock, or replay without a device."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import json
import os
import runpy
import subprocess
import time

HERE=Path(__file__).resolve().parent
G=runpy.run_path(str(HERE/"stage.py"))
D=runpy.run_path(str(G["PRIOR"]/"screen.py"))
check,encode,digest,read,ORDER=[G[k] for k in ("check","encode","digest","read","ORDER")]
parse,valid=D["parse"],D["valid"]
STAGE="bad022f0cd00b7b14449a6c5c252b90ce74b7c0146f1040a215f8aa7dcca62b6"
SHADERS=[G["STOCK"],"32c4ea4960a3e76c7807b3c56b09ff23c408cb209d5d1cfd475bc13220590d57"]
PHASES=[0,0,1,*ORDER]
GEOMETRY=[[8,1,256],[32,5,1],[32,1,1],[40,1,1],[1024,1,1]]
ALLOCATED=3111731456
TIMEOUT=240
GATE=dict(min_avg_saved_ns=600000,min_pct=5,min_wins=378,pairs=504,
          favorable_by_first=True,positive_leave_one_out=True)
FIELDS=["bf16_partial","fp32_sum","fp32_max","bf16_output"]
PER_HEAD=[256*128,256,256,128]
WIDTH=[2,4,4,2]
META=dict(schema=1,device="Apple M5 Pro",blocks=256,batch=40,pitch=17664,
          allocated=ALLOCATED,sources=SHADERS,geometry=GEOMETRY)


def plan(binary):
    check(valid(binary),"executable")
    return encode(dict(**META,stage=STAGE,binary=binary,timeout=TIMEOUT,ram=48<<30,
                power="AC Power",swapouts=0,counts=[16385,16447],phases=PHASES,
                gate=GATE,source=G["SOURCE"],prior=G["PINS"],anchor=G["WITNESS"],
                budget=G["ALIGNED"],scripts={k:digest(read(HERE/k)) for k in ("stage.py","screen.py","body.mm")},
                synthetic_inputs=True,release=False))


def register(root):
    manifest=read(root/"manifest.json",STAGE)
    files={k:read(root/k) for k in parse(manifest)["files"]}
    check(G["manifest"](files)==manifest and
          [digest(files[x]) for x in ("stock.metal","g5.metal")]==SHADERS,"stage identity")
    return plan(digest(read(root/"bench")))


def validate_failure(f,anchors):
    check(set(f)=={"n","phase","arm","planes"} and type(f["phase"]) is int and
          1<=f["phase"]<len(PHASES) and type(f["arm"]) is int and f["arm"]==PHASES[f["phase"]]
          and type(f["planes"]) is list and len(f["planes"])==4,"failure metadata")
    counts={}
    for p,plane in enumerate(f["planes"]):
        check(set(plane)=={"control","actual","guard_bytes","bad"}
              and plane["control"]==anchors[p] and valid(plane["actual"])
              and type(plane["bad"]) is list and type(plane["guard_bytes"]) is int
              and 0<=plane["guard_bytes"]<=40*512,"failed plane")
        previous=-1
        changed=groups=0
        for h in plane["bad"]:
            check(type(h) is list and len(h)==14 and all(type(x) is int and x>=0 for x in h),"failed head")
            layer,head,count,first,old,new,*masks=h
            tag=layer*40+head
            check(previous<tag and layer<40 and head<40 and first<PER_HEAD[p] and
                  0<count<=PER_HEAD[p]-first and old!=new and max(old,new)<1<<(8*WIDTH[p])
                  and max(masks)<2**32,"changed words")
            previous=tag
            bitmap=sum(m<<(32*i) for i,m in enumerate(masks))
            width=128 if p in (0,3) else 1
            check(0<bitmap<1<<(PER_HEAD[p]//width) and
                  (bitmap&-bitmap).bit_length()-1==first//width and
                  bitmap.bit_count()<=count<=bitmap.bit_count()*width-first%width,"partition mask")
            changed+=count
            groups+=bitmap.bit_count()
        check((plane["actual"]!=plane["control"])==bool(changed or plane["guard_bytes"]),"false mismatch")
        counts[FIELDS[p]]=dict(heads=len(plane["bad"]),groups=groups,words=changed,
                               guard_bytes=plane["guard_bytes"])
    check(any(r["words"] or r["guard_bytes"] for r in counts.values()),"no discrepancy")
    return dict(n=f["n"],phase=f["phase"],arm=f["arm"],planes=counts)


def gate(control,candidate,orders,wins):
    count=len(control)
    check(len(candidate)==count==63 and [len(x) for x in orders]==[252,252],"coverage")
    old,new=sum(control),sum(candidate)
    saving=old-new
    worst=min((saving-x+y)/(count-1) for x,y in zip(control,candidate))
    first=list(map(median,orders))
    passed=(saving>=count*GATE["min_avg_saved_ns"] and 100*saving>=GATE["min_pct"]*old
            and wins>=GATE["min_wins"] and min(worst,*first)>0)
    return dict(stock_us=old/count/1000,grouped_us=new/count/1000,saved_us=saving/count/1000,
                saved_pct=100*saving/old,wins=wins,pairs=504,
                faster_positions=sum(x>y for x,y in zip(control,candidate)),
                order_median_us=[t/1000 for t in first],worst_omission_us=worst/1000,
                allow_engine_study=passed)


def analyze(payload,exit_code):
    allowed={"rows","cache","calls","section_ns","failure"}
    check(type(payload) is dict and encode({k:v for k,v in payload.items() if k not in allowed})==encode(META)
          and set(payload)==set(META)|allowed,"device, allocation or geometry")
    rows,fail=payload["rows"],payload["failure"]
    section=payload["section_ns"]
    check(type(section) is int and 0<section<TIMEOUT*10**9 and type(rows) is list
          and 1<=len(rows)<=63 and ((exit_code==0 and fail is None and len(rows)==63) or
          (exit_code==3 and type(fail) is dict and type(fail["n"]) is int and fail["n"]==16384+len(rows))),
          "coverage or exit")
    cache=payload["cache"]
    check(type(cache) is list and len(cache)==2 and all(valid(x) for x in cache)
          and cache[0]!=cache[1],"cache witness")
    witnesses=set(cache)
    changes=validate_failure(fail,rows[-1]["all"]) if fail else None
    calls=[0,0,0]
    control,candidate,orders,wins=[],[],[[],[]],0
    last_g=last_h=host=gpu=completed=0
    for offset,r in enumerate(rows):
        check(set(r)=={"n","anchors","all","times"} and type(r["n"]) is int and
              r["n"]==16385+offset and r["anchors"]==G["WITNESSES"][offset],"original anchors")
        check(type(r["all"]) is list and len(r["all"])==4 and all(valid(x) for x in r["all"])
              and len(set(r["all"]))==4 and not witnesses.intersection(r["all"]),"batch witness")
        witnesses.update(r["all"])
        failed_position=fail and r is rows[-1]
        phases=PHASES[:fail["phase"]+1] if failed_position else PHASES
        check(type(r["times"]) is list and len(r["times"])==len(phases),"missing command")
        times=[]
        for k,(sample,a) in enumerate(zip(r["times"],phases)):
            check(type(sample) is list and len(sample)==5 and all(type(x) is int for x in sample),"clock types")
            arm,g0,g1,h0,h1=sample
            check(a==arm and last_g<=g0<g1 and last_h<=h0<h1<=section and
                  (last_g or g0==0) and g1-g0<=h1-h0,"clock interval or order")
            last_g,last_h=g1,h1
            host+=h1-h0
            gpu+=g1-g0
            calls[a]+=40
            calls[2]+=40
            if k>=3:
                times.append((a,g1-g0))
        if failed_position:
            completed+=len(phases)-2
            continue
        completed+=18
        control.append(median(t for a,t in times if a==0))
        candidate.append(median(t for a,t in times if a==1))
        for i in range(0,16,2):
            x,y=sorted(times[i:i+2])
            orders[times[i][0]].append(x[1]-y[1])
            wins+=x[1]>y[1]
    check(encode(calls)==encode(payload["calls"]) and gpu<=last_g<=section and host<=section,"dispatch total")
    result=dict(positions=len(rows),failed=changes,dispatches=calls,host_section_ns=section,
                gpu_commands_ns=gpu,host_commands_ns=host,
                exact_bf16=completed*40*40*(256+1)*128,exact_fp32=completed*40*40*256*2,
                release=False,allow_engine_study=False)
    if not fail:
        result.update(gate(control,candidate,orders,wins))
    return result


def failed_raw(root,report):
    # Guard all retained arrays at collection. Portable replay uses the sealed counts and hashes.
    for i,plane in enumerate(report["failure"]["planes"]):
        for a,role in enumerate(("control","actual")):
            path=root/f"failure-{i}-{a}.bin"
            check(path.resolve()==path and path.is_file() and
                  path.stat().st_size==40*(40*PER_HEAD[i]*WIDTH[i]+512),"private array length")
            h=G["sha256"]()
            with path.open("rb") as f:
                while b:=f.read(1<<20):
                    h.update(b)
            check(h.hexdigest()==plane[role],"failed array changed")


def run(root,pin):
    check(all(os.environ.get(k)=="1" for k in ("OS_LOCAL_M5_QUEUE","OS_CORE_QUEUE","OS_CRITICAL_PASS1")),
          "exclusive owner required")
    box=root/"records"
    raw=register(root)
    check(digest(raw)==pin and read(box/"plan.json")==raw and
          {p.name for p in box.iterdir()}=={"plan.json"} and not list(root.glob("failure-*")),"prior or changed")
    before=D["state"]()
    with (box/"samples.json").open("xb") as f:
        start,wall=time.monotonic_ns(),time.time_ns()
        try:
            code=subprocess.run(["./bench"],cwd=root,stdin=subprocess.DEVNULL,stdout=f,timeout=TIMEOUT).returncode
        except subprocess.TimeoutExpired:
            code=124
        elapsed,real=time.monotonic_ns()-start,time.time_ns()-wall
    try:
        guarded=D["state"]()==before and register(root)==raw
    except Exception:
        guarded=False
    data=(box/"samples.json").read_bytes()
    if code==3:
        failed_raw(root,parse(data))
    clock=dict(pin=pin,guarded=guarded,status=code,elapsed_ns=elapsed,wall_ns=real,samples=digest(data))
    with (box/"clock.json").open("xb") as f:
        f.write(encode(clock))


def replay(root,pin,evidence=None):
    box=root/"records"
    names=("plan.json","samples.json","clock.json")
    check(root.resolve()==root and {p.name for p in box.iterdir()}==set(names),"record inventory")
    data={k:read(box/k) for k in ("plan.json","clock.json")}
    s=box/"samples.json"
    check(s.resolve()==s and s.is_file() and s.stat().st_size<4<<20,"samples")
    payload=data["samples.json"]=s.read_bytes()
    p=data["plan.json"]
    check(digest(p)==pin and p==plan(parse(p)["binary"]),"trial pin")
    stamp=digest(encode({k:digest(v) for k,v in data.items()}))
    check(evidence is None or stamp==evidence,"evidence drift")
    c=parse(data["clock.json"])
    code,elapsed,wall=c["status"],c["elapsed_ns"],c["wall_ns"]
    check(type(code) is type(elapsed) is type(wall) is int and elapsed>0 and wall>0 and
          type(c["guarded"]) is bool and data["clock.json"]==encode(dict(pin=pin,status=code,
          elapsed_ns=elapsed,wall_ns=wall,samples=digest(payload),guarded=c["guarded"])),"clock")
    safe=c["guarded"] and abs(elapsed-wall)<100_000_000 and elapsed<=TIMEOUT*10**9
    if code in (0,3):
        result=analyze(parse(payload),code)
        check(result["host_section_ns"]<=elapsed,"effective duration")
    else:
        result=dict(failed="process",allow_engine_study=False,release=False)
    return dict(result,allow_engine_study=safe and result["allow_engine_study"],guarded=safe,
                pin=pin,evidence=stamp,exit=code,elapsed_s=elapsed/1e9)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("init","run","replay"))
    p.add_argument("root",type=Path)
    p.add_argument("--pin")
    p.add_argument("--evidence")
    args=p.parse_args()
    root=args.root.absolute()
    os.umask(0o077)
    if args.mode in ("init","run"):
        check(".build" in root.parent.parts and root.resolve()==root and not args.evidence,"private slot only")
    if args.mode=="init":
        check(not args.pin,"new registration")
        raw=register(root)
        (root/"records").mkdir(mode=0o700)
        (root/"records/plan.json").write_bytes(raw)
        print(digest(raw))
    else:
        check(valid(args.pin),"missing pin")
        if args.mode=="run":
            run(root,args.pin)
        else:
            check(valid(args.evidence),"missing evidence")
        result=replay(root,args.pin,args.evidence)
        print(json.dumps(result,sort_keys=True,allow_nan=False))
        if result["failed"] or not result["guarded"]:
            raise SystemExit(1)
