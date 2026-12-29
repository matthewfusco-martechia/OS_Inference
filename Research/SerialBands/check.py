"""Pure CPU layout checks and child event replay. Does not authenticate a supervisor."""
import json
from pathlib import Path
import runpy


S = runpy.run_path(str(Path(__file__).with_name("stage.py")))
need,digest,encode = (S[n] for n in ("need","digest","encode"))
COUNT = 6143
REASONS = {"host","geometry","reference","reference pitch","converter","dense pitch",
           "token pitch","dense","unsupported","layout","band","internal","Missing affine biases",
           "Wrong comparison shape or dtype","weights","inputs","boundary","accumulator",
           "full","chain","join","fp32 partition"}


def tiles(m,cols,offset=0):
    """Enumerate the actual local64 bijection, keeping absolute output row ranges."""
    need(type(m) is int and m in (2048,2047,512,511) and type(cols) is int and cols in (272,80)
         and type(offset) is int and offset in (0,512,1024,1536)
         and (offset == 0 or m <= 512) and (m != 511 or offset == 1536),"stripe")
    for y in range((m+63)//64):
        for x in range(cols):
            ix = x+cols*(y&3)
            row = ((y&~3)+(ix&3))*64
            yield (offset+row, offset+min(m,row+64), ix//4)


def geometry():
    groups = 0
    for start,m in S["CASES"]:
        need(start in (2048,4096,6144) and m==min(2048,8191-start),"shape")
        for cols in (80,272,272,80):
            whole = list(tiles(m,cols))
            split = [t for pos in range(0,m,512) for t in tiles(min(512,m-pos),cols,pos)]
            oracle = {(r,min(m,r+64),x) for r in range(0,m,64) for x in range(cols)}
            need(whole==split and len(whole)==len(oracle) and set(split)==oracle,"ownership")
            groups += len(split)
    return groups


def expected(source):
    yield dict(event="begin",source=source,device="Apple M5 Pro",ram=48<<30)
    yield dict(event="weights",packed_bytes=(5120**2+3*5120*17408)*36//64,peak=0)
    for start,m in ((6144,2047),(2048,2048),(4096,2048)):
        yield dict(event="shape",start=start,m=m)
        yield dict(event="dense",start=start,words=(start+m)*2048,guards=9,diff=0,peak=0)
        def widths(r):
            return dict(rows=r,bf16=[r*5120]*4+[r*17408]*3+[r*5120]*2,
                        fp32=[r*5120,r*17408,r*17408,r*5120],casts=[0]*4,fp32_extra=[0]*4,peak=0)
        yield dict(event="full",start=start,**widths(m))
        for b in range(4):
            r = min(512,m-b*512)
            yield dict(event="band",start=start,band=b,rows=r,words=r*5120,
                       diff=0,bad=0,guard_diff=0,peak=0)
            yield dict(event="chain",start=start,band=b,**widths(r),diff16=[0]*9,diff32=[0]*4)
        yield dict(event="join",start=start,words=m*5120,diff=0,peak=0)
    yield dict(event="done")


def plan():
    raw = S["render"]()["manifest.json"]
    meta = json.loads(raw)
    items = list(expected(meta["source"]))
    parts = [r for r in items if r["event"]=="chain"]
    bf,fp = (sum(sum(x[k]) for x in parts) for k in ("bf16","fp32"))
    need(len(items)==39 and sum(x["rows"] for x in parts)==COUNT
         and bf==COUNT*sum(meta["bf16"]) and fp==COUNT*sum(meta["fp32"]),"audit totals")
    return dict(stage=digest(raw),source=meta["source"],external_header=S["HEADER"],
                projection_groups_per_arm=geometry(),bf16=bf,fp32=fp,
                casts_per_arm=fp,joined_bf16=COUNT*5120,rows=COUNT,events=len(items),
                timing=False,reader_allowed=False)


def extra_counts(target,counts,remaining):
    """Only after exact casts. Each independent output needs real FP32-only bits."""
    sizes = target["fp32"]
    need(type(counts) is list and len(counts)==4 and
         all(type(x) is int and 0<=x<=n for x,n in zip(counts,sizes)),"FP32 extra count")
    if target["event"]=="full":
        return list(counts),all(counts)
    need(target["event"]=="chain" and len(remaining)==4,"missing full count")
    rest = [n-x for n,x in zip(remaining,counts)]
    return rest,all(counts) and all(x==0 if target["band"]==3 else x>0 for x in rest)


def replay(raw,stage,sha,child,outer):
    """Recheck shape/coverage, bits and status. An incomplete or rejected prefix never passes."""
    p = plan()
    need(type(raw) is bytes and len(raw)<=65536 and digest(raw)==sha
         and stage==p["stage"],"unbound events")
    need(type(child) is int and type(outer) is int,"missing exit status")
    issues = []
    if child:
        issues.append("child")
    if outer:
        issues.append("outer guard")
    lines = raw.split(b"\n")
    if lines.pop():
        issues.append("partial")
    events = list(expected(p["source"]))
    peak = checked = words = accum = 0
    remaining,extra = [],[0]*4
    for i,line in enumerate(lines):
        a = json.loads(line)
        need(type(a) is dict and encode(a)==line+b"\n" and i<len(events),"extra or corrupt record")
        if a.get("event")=="stop":
            need(set(a)=={"event","reason"} and a["reason"] in REASONS
                 and i==len(lines)-1,"invalid stop")
            issues.append("stop "+a["reason"])
            break
        b = events[i]
        need(i==checked and a.keys()==b.keys(),"record after rejection or wrong keys")
        before = len(issues)
        if b["event"]=="shape":
            peak = 0
        for k,v in b.items():
            x = a[k]
            if k=="peak":
                need(type(x) is int,"peak")
                if not (peak<=x and 0<x<12<<30):
                    issues.append(f"{i}.allocator")
                peak = x
            elif k=="fp32_extra":
                remaining,valid = extra_counts(b,x,remaining)
                if not valid:
                    issues.append(f"{i}.fp32_extra={x}")
            elif k in ("diff","bad","guard_diff","casts","diff16","diff32"):
                if type(v) is list:
                    bound = b["bf16" if k=="diff16" else "fp32"]
                    need(type(x) is list and len(x)==len(bound)
                         and all(type(t) is int and 0<=t<=n for t,n in zip(x,bound)),"vector")
                else:
                    need(type(x) is int and 0<=x<=(5120 if k=="guard_diff" else b["words"]),"count")
                if x!=v:
                    issues.append(f"{i}.{k}={x}")
            else:
                need(encode(x)==encode(v),"changed event or coverage")
        if len(issues)==before:
            checked += 1
            if b["event"]=="chain":
                words += sum(b["bf16"])
                accum += sum(b["fp32"])
                extra = [j+t for j,t in zip(extra,a["fp32_extra"])]
    if checked!=len(events):
        issues.append("incomplete")
    return dict(decision="stop" if issues else "synthetic_chain_match",stage=stage,
                sha256=sha,failures=issues,checked_events=checked,expected_events=len(events),
                bf16=words,fp32=accum,fp32_extra=extra,
                child=child,outer=outer,timing=False,reader_allowed=False)


if __name__=="__main__":
    print(encode(plan()).decode(),end="")
