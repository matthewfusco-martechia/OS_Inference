"""CPU preparation of the next BF16 gate/up operands. Public offline sensitivity only."""
from fractions import Fraction as F
from hashlib import sha256
import itertools
import json
from math import ceil
from pathlib import Path
import runpy
from statistics import median
import struct

ROOT=Path(__file__).resolve().parents[2]
FRONT="Research/ProjectSpeedFrontier/frontier.py"
DECODE="Research/ProjectColumnSplit/fixture.py"
OTHER="Research/ProjectOverlapCeiling/report.json"
OLD="docs/prefill/m5-first-read/m5products-{}.jsonl"
PACK="docs/prefill/m5-packed/packed/naxlocal64-full.jsonl"
FUSE="docs/prefill/m5-unified/fusion/full.jsonl"
PINS={
    FRONT:"dd1f61c99c833121f969244d42b307c785c0814a15384badce41a51520b66bc6",
    DECODE:"aa94d338999122a14701fbe4107a71cbc174f2e1a914605d7ef8b9fe3ed2d5e5",
    OTHER:"9fb884a498703eb6603baed1013ce1ec572eaf959822cf195930247332d1fd5f",
    OLD.format(0):"bf41ebd3d925d1dbc30a056923f49b01c6b8ff614456e176f8cf75f33ccbeaf9",
    OLD.format(19):"38eb3c5181ec78ff9321748e565921a5cf4604192a82017dfb00f4219b838465",
    OLD.format(38):"cfa0ce5ec475d42e5e4f9a4b57b01ecb42b1aacc7dc2c13a14ef3f54c3904c62",
    PACK:"f60364d3cbfe3653fbaca0360573aa29688b0d61bd61dac638b93d38af3e015f",
    FUSE:"a99caab5502c4441099a1c2e2afbc772c5b15233fd33dfa2a5bd9b0ff318dcf2",
    "scripts/first_read/M5Products.swift":"186ff61822458156bd97d6d23c64fe1e5f1f6eba89dcc579e0657a7b7f6aaecf",
    "scripts/first_read/M5PackedBench.swift":"aef8fb007825159b25fe267c2e4e634a09d3d5e401cbf2916f6989c737688951",
    "scripts/first_read/M5UnifiedFusionBench.swift":"82d5147ebd983e201052db88fe1c4b37844c42cc7698b60808075e04f2117107",
    "scripts/first_read/m5_packed_source.py":"3381f0f7e463b82d38720dd39361f0c1b005edfd62d9d017cbc2efb2ab9da04d",
    "scripts/first_read/m5_unified_fusion_source.py":"113f546aac742acd5fad7705e7412cc144dff7d9124a24c7ee62f6c042de173f",
}
K,N=5120,17408
WORDS=2*K*N
DENSE=WORDS*2
PACKED=WORDS*9//16
PREP=DENSE+PACKED
OPS=2*2048*WORDS
LAYERS=(0,19,38)
ROLES=("gate_proj","up_proj")


def need(value,reason):
    if not value:
        raise ValueError(reason)


def load(key,raw=None):
    path=ROOT/key
    if raw is None:
        need(path.is_file() and path.resolve()==path,"path")
        raw=path.read_bytes()
    need(sha256(raw).hexdigest()==PINS[key],"digest")
    if key.endswith(".jsonl"):
        return list(map(json.loads,raw.splitlines()))
    if key.endswith(".json"):
        return json.loads(raw)
    if key in (DECODE,FRONT):
        return runpy.run_path(str(path))


def panel_fixture(codec,corrupt=None):
    """Two adjacent K64 blocks, gate columns then corresponding up columns."""
    bf=codec["bf16"]
    data=[]
    for group,row,word in itertools.product(range(2),range(64),range(8)):
        role,c=divmod(row,32)
        q=[(role*11+group*3+c*5+word*2+t)%16 for t in range(8)]
        bits=sum(v<<(4*i) for i,v in enumerate(q))
        a=(-137 if role==group else 139)
        b=(256+4*(c%7))*(1 if role else -1)
        exact=[bf((a*v+8*b)/2048) for v in q]
        if corrupt=="nibble":
            bits=(bits>>4)|((bits&15)<<28)
        decoded=codec["decode"](bits,bf(a/2048),bf(b/256))
        need(list(decoded)==exact,"affine words")
        data.extend(decoded)
    packed=struct.pack("<8192H",*data)
    return sha256(packed).hexdigest()


def trials(r,methods,rounds):
    t=r["trials"]
    need(r["device"]=="Apple M5 Pro" and r["phase"]=="full" and len(t)==len(methods)*rounds
         and r["warmup_bf16_diff_count"]==dict.fromkeys(methods,0)
         and all(k["bf16_diff_count"]==k.get("nonfinite_count",0)==0
                 and type(k["ns"]) is int and k["ns"]>0 for k in t),"invalid trials")
    order=[k["method"] for k in t]
    need(all(sorted(order[i:i+len(methods)])==sorted(methods)
             for i in range(0,len(order),len(methods))) and
         all(order[i::len(methods)].count(m)==rounds//len(methods)
             for i in range(len(methods)) for m in methods),"imbalanced")
    return {m:median(k["ns"] for k in t if k["method"]==m) for m in methods}


def bridge(records,width,chunks):
    """Matched proxy timings, never a within-session candidate comparison."""
    old={(r["layer"],r["m"],r["projection"]):r for i in LAYERS for r in records[OLD.format(i)]}
    pack={(r["layer"],r["m"],r["projection"]):r for r in records[PACK]}
    fuse={(r["layer"],r["m"]):r for r in records[FUSE]}
    need(len(old)==36 and len(pack)==24 and len(fuse)==12 and
         all(not d["all_exact"] and d["preexpanded_max_bf16_diff_count"]>0
             for (_,_,role),d in old.items() if role=="down_proj"),"invalid scope")
    sums=dict.fromkeys(("bare","via_packed","via_transient","local","fused","prior_packed"),0)
    for layer,m in itertools.product(LAYERS,(width,width-1)):
        w=chunks-1 if m==width else 1
        f=fuse[layer,m]
        ft=trials(f,("mlx","packed","ffn","fused"),8)
        need(f["warmup_nonfinite_count"]==dict.fromkeys(ft,0) and tuple(f["projections"])==ROLES,"fused")
        sums["fused"]+=w*ft["fused"]
        for i,role in enumerate(ROLES):
            a,b=old[layer,m,role],pack[layer,m,role]
            need(all((r["input"],r["seed"],r["k"],r["n"],r["values"])==
                     ("normal_bf16",17+K+m,K,N,m*N) for r in (a,b,f))
                 and b["weights_sha256"]==f["weights_sha256"][i]
                 and a["weight_bytes_bf16"]==b["weight_bytes_bf16"]==DENSE//2
                 and a["all_exact"] and b["mode"]=="naxlocal64","unmatched product")
            methods=("packed","transient","preexpanded")
            need(sorted(map(tuple,a["orders"]))==sorted(itertools.permutations(methods))
                 and all(a[k+"_max_bf16_diff_count"]==0 and len(a[k+"_samples_ms"])==6
                         and abs(median(a[k+"_samples_ms"])-a[k+"_ms"])<1e-10 for k in methods),
                 "reference mismatch")
            t=trials(b,("packed","transient","naxlocal64"),6)
            sums["local"]+=w*t["naxlocal64"]
            sums["bare"]+=w*a["preexpanded_ms"]*1e6
            sums["prior_packed"]+=w*a["packed_ms"]*1e6
            for common in ("packed","transient"):
                sums["via_"+common]+=w*t[common]*a["preexpanded_ms"]/a[common+"_ms"]
    return {k:round(x/(len(LAYERS)*chunks)) for k,x in sums.items()}


def calendar(r,n):
    """Compress a single layer stream into (unrelated gap, old gate, hidden gate) ns."""
    pair=r["read"](r["PROFILE"].format(n))
    trace=r["read"](r["TRACE"].format(n))
    hist,_,_=r["profile"](n,trace,pair)
    ac=r["read"](r["AC"])["lengths"][str(n)]
    original,current=(round(1e9*ac["mean_s"][a]) for a in ("original","current"))
    scale=F(current,10**9)/F(str(pair["profile_s"]))
    raw=trace["rows"]
    selected=[(i,t) for i,t in enumerate(raw) if t[2]==7]
    ownership=r["spans"]([row[:2]+[i]+row[3:] for i,row in enumerate(raw)])
    end=0
    stages=[]
    for j,(i,t) in enumerate(selected):
        need(tuple(t[:2])==divmod(j,39) and t[7]>=end,"out of order consumer")
        full=t[8]-t[7]
        sole=ownership[(i,)]
        need(0<=sole<=full,"invalid coverage")
        stages.append((round(t[7]*scale)-round(end*scale),round(t[8]*scale)-round(t[7]*scale),
                       round((full-sole)*scale)))
        end=t[8]
    need(sum(ownership[(i,)] for i,_ in selected)==r["assign"](hist,{7},True)[7],"overlap")
    tail=current-round(end*scale)
    need(tail>=0 and replay(stages,tail,None,0,1)["elapsed"]==current,"lost residual")
    return stages,tail,original,current,ac["peak_gib"]["current"]


def replay(stages,tail,consumer,prep,slots,join=0,strict=False):
    """Single CPU writer. A slot can only be reused after its GPU completion."""
    need(stages and slots in (1,2) and all(type(i) is int and i>=0 for i in (prep,tail,join))
         and (consumer is None or type(consumer) is int and consumer>=0),"timing inputs")
    ready=worker=blocked=0
    release=[0]*slots
    for i,(gap,old,overlap) in enumerate(stages):
        need(gap>=0 and old>0 and 0<=overlap<=old,"invalid span")
        gpu=ready+gap
        worker=max(worker,release[i%slots])+prep
        blocked+=max(0,worker-gpu)
        start=max(worker,gpu)+join
        service=(old if consumer is None else
                 (consumer+overlap if strict else max(consumer,overlap)))
        ready=start+service
        release[i%slots]=ready
    return dict(elapsed=ready+tail,producer_stall=blocked,worker_end=worker)


def largest(limit,allowed):
    """Largest integer duration satisfying the stated monotone predicate."""
    if not allowed(0):
        return None
    lo,hi=0,limit+1
    while hi-lo>1:
        m=(lo+hi)//2
        if allowed(m):
            lo=m
        else:
            hi=m
    return lo


def rate(ns):
    return None if not ns else round(OPS/ns/1000,4)


def price(n,rec):
    r=rec[FRONT]
    width=r["WIDTH"][n]
    stages,tail,initial,now,peak=calendar(r,n)
    calls=len(stages)
    need(calls==39*(n//width),"missing consumer")
    paid=sum(t-h for _,t,h in stages)
    evidence=bridge(rec,width,n//width)
    hot=r["read"](r["RATES"])["fastest_by_class"]["proj5120"]["useful_tops"]
    old=evidence["local" if n==8192 else "fused"]
    rates={}
    for name,q in [("preexpanded",evidence["bare"]),("hot",ceil(OPS/hot/1000))]:
        rates[name]=dict(consumer_ns=q,padded_tops=rate(q))
        for strict in (False,True):
            t=replay(stages,tail,q,0,2,strict=strict)["elapsed"]
            rates[name]["exclusive_saved_pct" if strict else "favorable_saved_pct"]=round(100*(1-t/now),5)
    gates={}
    for name,goal in [("current3",97*now//100),("original30",7*initial//10),("original60",4*initial//10)]:
        a,b=(largest(now,lambda q:replay(stages,tail,q,0,2,strict=mode)["elapsed"]<=goal)
             for mode in (False,True))
        gates[name]=dict(remove_s=(now-goal)/1e9,maximum_consumer_ns=a,
                         favorable_tops=rate(a),exclusive_tops=rate(b))
    rings={}
    for count in (1,2):
        q=gates["current3"]["maximum_consumer_ns"]
        t=largest(now,lambda p:replay(stages,tail,q,p,count)["producer_stall"]==0)
        scenarios={}
        for bw in (10,20,40):
            rr=replay(stages,tail,q,ceil(PREP/bw),count,join=50000)
            scenarios[str(bw)]=dict(stalled_ms=round(rr["producer_stall"]/1e6,3),
                                    whole_saved_pct=round(100*(1-rr["elapsed"]/now),5))
        rings[str(count)]=dict(bytes=count*DENSE,
             bytes_to_12g_after_addition=(12<<30)-ceil(peak*2**30)-count*DENSE,
             max_no_stall_prep_ns=t,min_logical_GBs_no_stall=round(PREP/t,4) if t else None,
             hypothetical_50us_join_at_GBs=scenarios)
    aux=rec[OTHER]["lengths"][str(n)]["commands_ns"]
    prof=round(r["read"](r["PROFILE"].format(n))["profile_s"]*1e9)
    return dict(original_s=initial/1e9,current_s=now/1e9,consumers=calls,exclusive_s=paid/1e9,
                preserved_overlap_s=sum(t[2] for t in stages)/1e9,
                fully_covered=sum(t[1]==t[2] for t in stages),
                current_no_gate_upper_pct=round(100*paid/now,5),bundles_ns=evidence,
                bridge_saved_pct={k:round(100*(1-evidence[k]/old),5)
                                  for k in ("bare","via_packed","via_transient")},
                no_prep_sensitivity=rates,gates=gates,rings=rings,
                bytes=dict(cpu_read=PACKED*calls,cpu_write=DENSE*calls,
                           gpu_rhs_packed=PACKED*32*calls,gpu_rhs_dense=DENSE*32*calls),
                all_aux_and_gaps_free_pct=round(100*(aux["exclusively_auxiliary"]+
                    prof-aux["union"])/prof,5))


def report():
    rec={k:load(k) for k in PINS}
    r=rec[FRONT]
    paths=[r["RATES"],r["AC"]]+[r[k].format(n) for n in (8192,32704) for k in ("TRACE","PROFILE")]
    return dict(schema=1,dispatch=False,trial_recommended=False,
                panel_sha256=panel_fixture(rec[DECODE]),
                matched_scope="Cross-session host proxies. No joint measured CPU/GPU pipeline.",
                sources=dict(PINS,**{key:r["PINS"][key] for key in paths}),
                lengths={str(n):price(n,rec) for n in (8192,32704)})


if __name__=="__main__":
    print(json.dumps(report(),indent=2,sort_keys=True,allow_nan=False))
