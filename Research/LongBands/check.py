"""Offline m5attnl operator geometry and child-event checks. No hardware entry point."""
import json
from pathlib import Path
import runpy

T = runpy.run_path(str(Path(__file__).with_name("stage.py")))
need,digest,encode = (T[k] for k in ("need","digest","encode"))
SHORT = runpy.run_path(str(T["PREV"]/"check.py"))
REASONS = SHORT["REASONS"] | {"cache","fusion","separate activation","captured activation",
                              "trace","oracle"}
CAP = 33792
CASES = [(30660,2043)]+[(2044*i,2044) for i in range(1,15)]


def dispatch(m,offset,n,local):
    need(type(m) is int and type(offset) is int and type(local) is bool
         and type(n) is int and (n,local) in {(80,False),(80,True),(544,True)}
         and ((offset==0 and m in (2043,2044)) or (offset in (0,512,1024) and m==512)
              or (offset==1536 and m in (507,508))),"dispatch")
    for y in range((m+63)//64):
        for x in range(n):
            ix = x + n*(y&3)
            row,col = ((y&~3)+(ix&3),ix//4) if local else (y,x)
            yield offset+64*row,offset+min(m,64*(row+1)),col


def address(past,m,row,h,d):
    """Index the packed source or live row and the token-major dense destination."""
    need(all(type(k) is int for k in (past,m,row,h,d)) and (past,m) in CASES
         and 0<=row<past+m and 0<=h<8 and 0<=d<128,"out of range")
    dst = (row*8+h)*128+d
    if row>=past:
        return dst,("live",((row-past)*8+h)*128+d)
    q = (h*CAP+row)*16+d//8
    return dst,("packed",q,q//8,(d%8)*4)


def coverage():
    need(T["CASES"]==CASES,"history shapes")
    groups = paired = visible = partial = tiles = 0
    for past,m in CASES:
        end = past+m
        for n,local in ((80,False),(544,True),(80,True)):
            whole = list(dispatch(m,0,n,local))
            parts = [t for start in range(0,m,512)
                     for t in dispatch(min(512,m-start),start,n,local)]
            rectangle = {(i,min(m,i+64),j) for i in range(0,m,64) for j in range(n)}
            need(len(whole)==len(rectangle) and whole==parts and set(parts)==rectangle,"projection")
            groups += len(whole)
            if n==544:
                paired += len(whole)
        for tile in range(32):
            begin = tile*64
            limit = min(m,begin+64)
            full = (past+begin)//32
            slabs = min((end+31)//32,(past+begin+64+31)//32)
            need(slabs==(past+limit+31)//32 and slabs-full in (2,3),"causal slabs")
            partial += slabs-full
            local = (tile%8)*64
            for q in range(begin,limit):
                dest = local+q-begin
                need(dest+512*(tile//8)==q and dest<min(512,m-512*(tile//8)),"row")
                # Include every edge key that is both length- and causally visible.
                edge = min(end,slabs*32,past+q+1)-full*32
                need(1<=edge<=96 and full*32+edge==past+q+1,"mask")
                visible += full*32+edge
            tiles += 40
        for row in (0,past-1,past,end-1):
            for seg in range(64):
                h,g = divmod(seg,8)
                for lane in range(16):
                    dst,src = address(past,m,row,h,g*16+lane)
                    need(dst==(row*64+seg)*16+lane,"destination")
                    if row<past:
                        word0 = ((h*CAP+row)*8+g)*2
                        need(src==("packed",word0+lane//8,word0>>3,4*(lane%8)),"group")
                    else:
                        need(src==("live",h*128+(row-past)*1024+g*16+lane),"overwrite")
    need(visible==sum(s*m+m*(m+1)//2 for s,m in CASES),"dropped keys")
    return dict(primary_projection_groups=groups,paired_gate_up_groups=paired,
                attention_groups=tiles,masked_slabs_per_head=partial,visible_pairs_per_head=visible)


def expected(source):
    # The same fixed synthetic packs and row-wise observations as the short stage.
    first = SHORT["expected"](source)
    yield next(first)
    yield next(first)
    for start,m in CASES:
        yield dict(event="shape",start=start,m=m)
        yield dict(event="dense",start=start,words=(start+m)*2048,diff=0,guards=13,capacity=CAP,peak=0)
        yield dict(event="oracle",start=start,words=m*5120,diff=0,peak=0)
        slabs = (start+m+31)//32
        yield dict(event="coordinate_trace",start=start,band=3,head=(7*(start//2044))%40,slabs=slabs,
                   visible=(start+1984)//32,fp32_words=(360*slabs+66)*128,route_words=slabs*128,
                   tile_bf16=(m-1984)*128,resident_diff=0,band_diff=0,bad32=0,nonfinite=0,bad_route=0,
                   extra=[0,0],peak=0)
        def widths(r):
            return dict(rows=r,bf16=[r*n for n in T["S"]["BF"]],fp32=[r*n for n in T["S"]["FP"]],
                        casts=[0]*4,fp32_extra=[0]*4,peak=0)
        yield dict(event="full",start=start,**widths(m))
        for band in range(4):
            r = min(512,m-band*512)
            yield dict(event="band",start=start,band=band,rows=r,words=r*5120,
                       diff=0,bad=0,guard_diff=0,peak=0)
            yield dict(event="chain",start=start,band=band,**widths(r),diff16=[0]*9,diff32=[0]*4)
        yield dict(event="join",start=start,words=m*5120,diff=0,peak=0)
    yield dict(event="done")


def identity():
    raw = T["render"]()["manifest.json"]
    return digest(raw),json.loads(raw)["source"]


def totals(records):
    def count(kind,name):
        return sum(r[name] for r in records if r["event"]==kind)
    def words(name,indices):
        return sum(sum(r[name][i] for i in indices) for r in records if r["event"]=="chain")
    return dict(checked_events=len(records),rows=count("chain","rows"),
                live_bf16=words("bf16",[0,1,2,3,6,7,8]),auxiliary_bf16=words("bf16",[4,5]),
                projection_diagnostic_fp32=words("fp32",range(4)),dense_bf16=count("dense","words"),
                coordinate_trace_fp32=count("coordinate_trace","fp32_words"),
                route_tags=count("coordinate_trace","route_words"),
                joined_bf16=count("join","words"),stock_bf16=count("oracle","words"))


def plan():
    stage,source = identity()
    counters = totals(list(expected(source)))
    need(counters["checked_events"]==213 and counters["rows"]==30659,"coverage")
    counters["expected_events"] = counters.pop("checked_events")
    return dict(stage=stage,source=source,**counters,**coverage(),reader_allowed=False,timing=False)


def replay(raw,stage,sha,child,outer):
    """Check only the transcript and supplied exit statuses, never grant admission."""
    need(type(raw) is bytes and len(raw)<=65536 and digest(raw)==sha,"bytes")
    expected_stage,source = identity()
    need(stage==expected_stage and type(child) is int and type(outer) is int,"stage or exits")
    lines = raw.split(b"\n")
    issues = [name for name,x in (("child",child),("outer guard",outer),("partial",lines.pop())) if x]
    cases = list(expected(source))
    peak = done = 0
    remaining,extra,coord = [],[0]*4,0
    for i,line in enumerate(lines):
        r = json.loads(line)
        need(type(r) is dict and encode(r)==line+b"\n" and i<len(cases),"invalid event")
        if r.get("event")=="stop":
            need(i==len(lines)-1 and set(r)=={"event","reason"} and type(r["reason"]) is str
                 and r["reason"] in REASONS,"stop")
            issues.append("stop "+r["reason"])
            break
        b = cases[i]
        need(i==done and r.keys()==b.keys(),"event after rejection or unexpected keys")
        if b["event"]=="shape":
            peak = 0
        before = len(issues)
        for k,ref in b.items():
            x = r[k]
            if k=="peak":
                need(type(x) is int,"peak")
                if not (peak<=x and 0<x<12<<30):
                    issues.append(f"{i}.allocator")
                peak = x
            elif k=="fp32_extra":
                remaining,valid = SHORT["extra_counts"](b,x,remaining)
                if not valid:
                    issues.append(f"{i}.fp32_extra={x}")
            elif k=="extra":
                need(type(x) is list and len(x)==2 and all(type(t) is int
                     and 0<=t<=b["fp32_words"] for t in x),"coordinate count")
                if not x[0] or x[0]!=x[1]:
                    issues.append(f"{i}.inexact_trace={x}")
            elif k in ("diff","bad","guard_diff","casts","diff16","diff32",
                       "bad32","nonfinite","bad_route","resident_diff","band_diff"):
                limits = {"guard_diff":5120,"bad32":b.get("fp32_words"),"nonfinite":b.get("fp32_words"),
                          "resident_diff":b.get("tile_bf16"),"band_diff":b.get("tile_bf16"),
                          "bad_route":b.get("route_words"),"diff16":b.get("bf16"),
                          "diff32":b.get("fp32"),"casts":b.get("fp32")}
                extent = limits.get(k,b.get("words"))
                need(type(x) is type(ref),"counter")
                if type(ref) is int:
                    need(0<=x<=extent,"count")
                else:
                    need(len(x)==len(extent) and all(type(a) is int and 0<=a<=l
                                                      for a,l in zip(x,extent)),"vector")
                if x!=ref:
                    issues.append(f"{i}.{k}={x}")
            else:
                need(encode(x)==encode(ref),"changed order, counts or geometry")
        if len(issues)==before:
            done += 1
            if b["event"]=="chain":
                extra = [j+t for j,t in zip(extra,r["fp32_extra"])]
            elif b["event"]=="coordinate_trace":
                coord += r["extra"][0]
    if done!=len(cases):
        issues.append("incomplete")
    return dict(decision="stop" if issues else "synthetic_fused_match",failures=issues,
                stage=stage,sha256=sha,child=child,outer=outer,expected_events=len(cases),
                fp32_extra=extra,coordinate_trace_extra=coord,**totals(cases[:done]),
                timing=False,reader_allowed=False)


if __name__=="__main__":
    print(encode(plan()).decode(),end="")
