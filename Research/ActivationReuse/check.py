"""Check a paired activation schedule and reject false M-axis savings. Offline only."""
from pathlib import Path
import json
import math
import runpy
from collections import Counter

from hashlib import sha256

SOURCE = "2b4e7d61bea141bcba146592e39d04897823584fd653c7a18a21faddb1085b69"
SEALED_RENDER = "3abd5852d311b1a972fa9649b53060907de1262703e37d8b6ec6b358fe914c43"
src = Path(__file__).with_name("native.py")
if src.resolve()!=src or sha256(src.read_bytes()).hexdigest()!=SOURCE:
    raise ValueError("source drift")
native = runpy.run_path(str(src))
need, read = native["need"], native["read"]
# (logical role, input dimension, output dimension)
ROLES = (("gate",5120,17408),("up",5120,17408),("down",17408,5120),
         ("query",5120,5120),("output",5120,5120),("key",5120,1024),("value",5120,1024))
PINS = {
    "ac":("docs/prefill/project-cycle2/evidence/ac-02/verified.json","5949a3f609fa9a44cdb68d84d50999c2856ae08508865abe5427e71c825ed246"),
    "profile":("Research/ProjectAmdahl/report.json","13aef60c51546760862a0799d37a122f3b35dd634a3c148f03ddef60d74c0216"),
    "rates":("Research/ProjectArithmeticRates/report.json","5ed046ab119e0e156fa9cb7f508f1a8eaa93a96c5b47bad2a828762d2eb8f146"),
}


def checked_render(inputs):
    """Digest-only review boundary. No CLI takes file paths, no stage is written."""
    files = native["compose"](inputs)
    need(len(files)==5 and all(type(v) is bytes for v in files.values()),"buffers")
    pins = {k:sha256(v).hexdigest() for k,v in files.items()}
    proof = json.dumps(pins,sort_keys=True,separators=(",",":"))+"\n"
    need(sha256(proof.encode()).hexdigest()==SEALED_RENDER,"unrecognized composition")
    return pins


def windows(n):
    need(type(n) is int and n in (8192,32704), "unsupported request")
    count,width = (4,2048) if n == 8192 else (16,2044)
    return [width]*(count-1)+[width-1]


def widened(rows,cap):
    # Minimum 64-row tile count over *all* consecutive window partitions.
    need(1 <= cap <= len(rows) and all(0<x<=2048 for x in rows),"invalid window")
    best = [0]
    for end in range(1,len(rows)+1):
        best.append(min(best[i]+math.ceil(sum(rows[i:end])/64)
                        for i in range(max(0,end-cap),end)))
    return best[-1]


def dispatch(n,m,role):
    need(type(m) is int and m in windows(n) and type(role) is int and 0<=role<7,
         "shape or role")
    need(n!=32704 or role!=1,"up already belongs to fused gate")
    _,k,cols = ROLES[role]
    step = 32 if n==32704 and role==0 else 64
    local = role != (3 if n==8192 else 4)
    return k,cols,step,local


def ownership(n,m,role):
    k,cols,step,local = dispatch(n,m,role)
    gx = cols//(2*step)
    need(gx*2*step==cols and gx%4==0, "unmatched column")
    seen = set()
    words = 0
    for gy in range(32):
        for tx in range(gx):
            ix = tx + gx*(gy&3)
            row,pair = ((gy & ~3)+(ix&3),ix//4) if local else (gy,tx)
            height = min(m-64*row,64)
            for side in (0,1):
                panel = 2*pair+side
                token = (row,panel)
                need(0<height<=64 and 0<=panel<cols//step and token not in seen,"owner")
                seen.add(token)
                words += height*step
                # Each channel has exactly one group-64 scale and bias per K64.
                # The last nibble is within the packed, immutable source.
                need((panel+1)*step*(k//8)<=cols*(k//8),"weight bounds")
    need(words==m*cols and len(seen)==32*cols//step,"incomplete writes")
    return len(seen)//2


def schedule(k):
    """Source event order. One producer/consumer rendezvous per bank transition."""
    need(type(k) is int and k in (5120,17408),"K tail not admitted")
    yield ("write",0,0)
    yield ("x",0)
    yield ("sync",)
    for base in range(0,k,64):
        if base+64 < k:
            yield ("next",base+64)
        for side in (0,1):
            for j in range(base,base+64,16):
                yield ("consume",side,j)
            if not side:
                yield ("write",1,base)
            elif base+64 < k:
                yield ("move",)
                yield ("write",0,base+64)
            yield ("sync",)


def verify(k,events):
    """Allow arbitrary lane progress between barriers, including slower peer readers."""
    need(k in (5120,17408),"K")
    current=next_x=None
    touched,dirty=set(),set()
    banks=[None,None]
    access=[[],[]]
    snapshots=[]
    for op,*args in events:
        if op=="sync":
            touched.clear()
            dirty.clear()
        elif op=="write":
            i,b=args
            need(i in (0,1) and i not in touched|dirty and 0<=b<k and b%64==0,"bank hazard")
            banks[i]=b
            dirty.add(i)
        elif op in ("x","next"):
            x,=args
            need(x==64*len(snapshots) and x<k and next_x is None,"activation fetch")
            snapshots.append(x)
            if op=="x":
                need(current is None,"overwrite")
                current=x
            else:
                next_x=x
        elif op=="move":
            need(next_x is not None,"stale activation")
            current,next_x=next_x,None
        else:
            need(op=="consume","event")
            i,j=args
            need(i in (0,1) and i not in dirty and banks[i]==current==j//64*64,"missing rendezvous")
            access[i].append(j)
            touched.add(i)
    need(not dirty and all(t==list(range(0,k,16)) for t in access) and
         snapshots==list(range(0,k,64)), "K16 carry")
    return access


def veto_wait(pairs):
    """Timing veto only. Inputs require separate authenticated, parity-clean receipts.

    Both lengths, then dictionary and logbook, each in both orders. A=current.
    This function never certifies eligibility on its own.
    """
    cases=(("dictionary","AB"),("logbook","BA"),("dictionary","BA"),("logbook","AB"))
    need(type(pairs) is dict and set(pairs)=={8192,32704}
         and all(type(key) is int for key in pairs),"both lengths required")
    failures=[]
    for n,observed in pairs.items():
        need(type(observed) is list and len(observed)==4,"four pairs")
        for row,case in zip(observed,cases):
            need(type(row) is tuple and len(row)==4 and row[:2]==case and
                 all(type(v) is int and v>0 for v in row[2:]),"clock or order")
        a=sum(r[2] for r in observed)
        b=sum(r[3] for r in observed)
        if 100*b>97*a:
            failures.append((n,"3%"))
        for label,idx in (("AB",1),("BA",1),("dictionary",0),("logbook",0)):
            if sum(r[3]-r[2] for r in observed if r[idx]==label)>=0:
                failures.append((n,label))
        if sum(r[3]<r[2] for r in observed)<3:
            failures.append((n,"wins"))
    return failures


def panel(n,data):
    rows = windows(n)
    a,p,b = (data[key][str(n)] for key in ("ac","profile","rates"))
    prof=p["profile"]
    g=prof["groups"]["projections"]
    sec=a["mean_s"]
    need(sec==b["ac_means_s"] and a["paired_wins"]==4,"wrong denominator")
    current,original=sec["current"],sec["original"]
    t = current*g["interval_s"][1]/prof["ac_profile_s"]
    hot = sum(b["by_class_s"][x] for x in ("down17408","proj5120"))*2048*len(rows)/(n-1)
    ops = 2*39*(n-1)*sum(k*c for _,k,c in ROLES)
    need(g["useful_ops"]==ops==sum(b["useful_ops"][x] for x in ("down17408","proj5120")),
         "incorrect useful work")
    owners,by_k=0,Counter()
    for i in range(7):
        if n==32704 and i==1:
            continue
        counts=[ownership(n,m,i) for m in set(rows)]
        need(max(counts)==min(counts),"tail owners")
        owners+=counts[0]
        by_k[ROLES[i][1]]+=counts[0]
    need(owners==13056,"projection count")
    # Excludes the helper's redundant final lookahead, which may compile away.
    stages = sum(num*(k//64) for k,num in by_k.items())
    x_bytes = 39*len(rows)*stages*64*64*2
    all_windows = [widened(rows,i) for i in range(1,len(rows)+1)]
    need(sum(rows)==n-1 and stages==1290240,"row accounting")
    # G64, 40 layers, 8 KV heads, head dimension 128, both K and V, group 64.
    cache = ((9728 if n==8192 else 33792)*40*8*128*2*36)//64
    # Stress case at gate/up. Distinct residual, normalized X, gate/up outputs
    # (one activated output on long) and two live pre-cast FP32 witness arrays.
    window_bytes_per_row = 2*(2*5120+(2 if n==8192 else 1)*17408)
    policy = 8307916800+cache
    needed = {}
    for label,saving in [("current_3",current*.03),("original_30",current-original*.7),
                         ("original_60",current-original*.4)]:
        needed[label] = dict(exposed_X_fraction=round(2*saving/t,6),
                             useful_TOPs=round(ops/1e12/(t-saving),4))
    return dict(M_by_max_chunks=all_windows,
                M_only_proportional_ms=round(t*1000*(1-all_windows[-1]/all_windows[0]),3),
                collapsed_launch_only_us_for_3pct=round(.03*current*1e6/
                    (39*(len(rows)-1)*(7 if n==8192 else 6)),2),
                full_window_GU_policy_bytes=policy+window_bytes_per_row*(n-1),
                full_window_GU_plus_FP32_taps=policy+(window_bytes_per_row+8*17408)*(n-1),
                cli_cache_bytes=cache,
                sibling_owners_per_block=owners,unchanged_K64_RHS_visits_per_block=2*stages,
                useful_projection_ops=ops,logical_X_bytes_avoided=x_bytes,
                original_s=original,current_s=current,exclusive_transferred_s=round(t,6),
                paired_3pct_threshold_if_baseline_unchanged_s=round(current*.97,6),
                goals=needed,projection_hot_proxy_current_pct=round(100*(t-hot)/current,4),
                best_if_only_X_costs_original_pct=round(100*(1-(current-t/2)/original),4))


def review():
    native["wrappers"]()
    for k in (5120,17408):
        verify(k,schedule(k))
    budget = read("Research/ProjectRouteBudget/README.md",
                  "e4331bd7846290266fff711a01b79156da3f402aae50b670f74439e27e479211")
    need("8,307,916,800" in budget,"mapping charge")
    data = {key:json.loads(read(*value))["lengths"] for key,value in PINS.items()}
    return {"source_only":True,"launch":False,"expected_composition":SEALED_RENDER,
            "lengths":{str(n):panel(n,data) for n in (8192,32704)}}


if __name__=="__main__":
    print(json.dumps(review(),sort_keys=True,indent=2,allow_nan=False))
