"""Synthetic numerical replay only. The caller authenticates the plan, stream and both exits."""
from argparse import ArgumentParser
import json
from pathlib import Path
import runpy

S = runpy.run_path(str(Path(__file__).with_name("stage.py")))
ROOT,need,encode,digest = (S[k] for k in ("ROOT","need","encode","digest"))
STOPS = {"mixed inputs","wave tail","mixed span","mixed result","mixed stores","mixed shape",
         "mixed live","plain span","plain shape","plain mismatch","serial mismatch","stale seed",
         "stale wave","duplicate wave","absent totals","pending"}
AUTHORITY = dict(timing=False,reader_allowed=False,launch_allowed=False)


def expected(meta,prior):
    for rec in prior["expected"](meta["source"]):
        if rec["event"]=="chain":
            b,start = rec["band"],rec["start"]
            if b<3:
                rows = min(512,min(2044,32703-start)-512*(b+1))
                yield dict(event="wave",start=start,band=b,base=(b+1)*8,post=512,rows=rows,
                           owner=meta["waves"][str(start)][b],guards=[0]*4,plain=[0,0],
                           totals=512*17408*2,peak=0)
            rec.update(serial16=[0]*9,serial32=[0]*4,serial_casts=[0]*4)
        if rec["event"]=="join":
            rec.update(serial_diff=0)
        yield rec


def totals(events,prior):
    # Count the active FP32 comparisons only after their chain checked out.
    waves = [e for e in events if e["event"]=="wave"]
    live = sum(sum(e["fp32"][1:3]) for e in events if e["event"]=="chain" and e["band"]<3)
    return dict(**prior["totals"](events),checked_waves=len(waves),
                groups_per_grid_variant=len(waves)*4672,
                next_attention_bf16=sum(e["rows"]*5120 for e in waves),
                plain_activation_bf16=sum(e["post"]*17408 for e in waves),
                mixed_live_pair_fp32=live)


def load(root):
    data = S["render"](root)["manifest.json"]
    meta = json.loads(data)
    long = runpy.run_path(str(root/S["SERIAL"]/"check.py"))
    short = runpy.run_path(str(root/S["MIXED"]/"check.py"))
    records = list(expected(meta,long))
    count = totals(records,long)
    need(count["checked_events"]==258 and count["rows"]==30659 and count["checked_waves"]==45
         and count["groups_per_grid_variant"]==210240 and count["next_attention_bf16"]==117652480
         and count["plain_activation_bf16"]==401080320 and count["mixed_live_pair_fp32"]==802160640
         and count["projection_diagnostic_fp32"]==1381371904,"coverage")
    return digest(data),meta,long,short,records


def plan(root=ROOT):
    h,meta,prior,_,events = load(root)
    counters = totals(events,prior)
    counters["expected_events"] = counters.pop("checked_events")
    return dict(stage=h,source=meta["source"],**counters,**AUTHORITY)


def limits(e,short):
    if e["event"]=="wave":
        return dict(guards=[5120,17408,17408,17408],plain=[e["rows"]*5120,512*17408])
    if e["event"]=="coordinate_trace":
        return dict(bad32=e["fp32_words"],nonfinite=e["fp32_words"],bad_route=e["route_words"],
                    resident_diff=e["tile_bf16"],band_diff=e["tile_bf16"])
    if e["event"]=="oracle":
        return dict(diff=e["words"])
    return short["limits"](e)


def replay(raw,stage,sha,child,outer,root=ROOT):
    need(type(raw) is bytes and len(raw)<=65536 and digest(raw)==sha and
         type(child) is int and type(outer) is int,"invalid input")
    actual,_,prior,short,events = load(root)
    need(actual==stage,"stage")
    lines = raw.split(b"\n")
    failures = [name for name,x in (("child",child),("outer guard",outer),("partial",lines.pop())) if x]
    peak = done = coord = 0
    remaining,extra = [],[0]*4
    for i,line in enumerate(lines):
        item = json.loads(line)
        need(type(item) is dict and encode(item)==line+b"\n" and i<len(events),"event bytes")
        if item.get("event")=="stop":
            need(i==len(lines)-1 and set(item)=={"event","reason"} and type(item["reason"]) is str
                 and item["reason"] in prior["REASONS"]|STOPS,"stop reason")
            failures.append("stop "+item["reason"])
            break
        ref = events[i]
        need(done==i and item.keys()==ref.keys(),"post-failure event or missing field")
        if ref["event"]=="shape":
            peak = 0
        before = len(failures)
        bounds = limits(ref,short)
        for k,target in ref.items():
            x = item[k]
            if k=="peak":
                need(type(x) is int,"peak")
                if not (peak<=x and 0<x<12<<30):
                    failures.append(f"{i}.allocator")
                peak = x
            elif k=="fp32_extra":
                remaining,ok = prior["SHORT"]["extra_counts"](ref,x,remaining)
                if not ok:
                    failures.append(f"{i}.fp32_extra")
            elif k=="extra":
                need(type(x) is list and len(x)==2 and all(type(a) is int and
                     0<=a<=ref["fp32_words"] for a in x),"coordinate counts")
                if not x[0] or x[0]!=x[1]:
                    failures.append(f"{i}.inexact_trace")
            elif k in bounds:
                limit = bounds[k]
                if type(limit) is list:
                    need(type(x) is list and len(x)==len(limit) and
                         all(type(y) is int and 0<=y<=z for y,z in zip(x,limit)),"vector")
                else:
                    need(type(x) is int and 0<=x<=limit,"counter")
                if x!=target:
                    failures.append(f"{i}.{k}={x}")
            elif k=="owner":
                if x!=target:
                    failures.append(f"{i}.owner")
            else:
                need(encode(x)==encode(target),"geometry, source or order")
        if before==len(failures):
            done += 1
            if ref["event"]=="chain":
                extra = [j+y for j,y in zip(extra,item["fp32_extra"])]
            elif ref["event"]=="coordinate_trace":
                coord += item["extra"][0]
    if done!=len(events):
        failures.append("incomplete")
    return dict(stage=stage,sha256=sha,decision="stop" if failures else "synthetic_fused_adjacent_match",
                expected_events=len(events),failures=failures,child=child,outer=outer,
                fp32_extra=extra,coordinate_trace_extra=coord,**totals(events[:done],prior),**AUTHORITY)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=ROOT)
    print(encode(plan(p.parse_args().repo.resolve(strict=True))).decode(),end="")
