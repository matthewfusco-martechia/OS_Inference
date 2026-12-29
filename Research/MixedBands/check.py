"""Recheck exact synthetic words and submitted owners. No supervisor authority."""
from argparse import ArgumentParser
import json
from pathlib import Path
import runpy

S = runpy.run_path(str(Path(__file__).with_name("stage.py")))
ROOT,need,encode,digest = (S[k] for k in ("ROOT","need","encode","digest"))
NEW_STOPS = {"mixed inputs","mixed span","mixed result","mixed shape","mixed live",
             "mixed diagnostic","serial mismatch","stale seed","stale wave","duplicate wave",
             "absent totals","pending"}


def expected(meta,prior):
    for record in prior["expected"](meta["source"]):
        if record["event"]=="chain":
            b,start = record["band"],record["start"]
            if b<3:
                rows = min(512,8191-start-512*(b+1))
                yield dict(event="wave",start=start,band=b,base=8*(b+1),post=512,rows=rows,
                           words=[5120*rows,512*17408,512*17408],
                           owners=[meta["waves"][str(start)][b]]*2,
                           guards=[0]*6,diff=[0,0],finite=True,peak=0)
            record.update(serial16=[0]*9,serial32=[0]*4,serial_casts=[0]*4)
        if record["event"]=="join":
            record.update(serial_diff=0)
        yield record


def load(root):
    raw = S["render"](root)["manifest.json"]
    meta = json.loads(raw)
    checker = runpy.run_path(str(root/S["SERIAL"]/"check.py"))
    records = list(expected(meta,checker))
    waves = [e for e in records if e["event"]=="wave"]
    need(len(records)==48 and len(waves)==9 and sum(e["rows"] for e in waves)==4607,"protocol")
    return digest(raw),meta,checker,records


def plan(root=ROOT):
    h,m,_,items = load(root)
    return dict(stage=h,source=m["source"],expected_events=len(items),waves=9,
                groups_per_grid_variant=42048,next_attention_bf16=23587840,
                gate_up_words_per_grid_variant=160432128,
                bf16_per_arm_vs_full=509524992,fp32_per_arm_vs_full=276779008,
                reader_allowed=False,timing=False,launch_allowed=False)


def limits(e):
    event = e["event"]
    if event=="chain":
        return {k:e["bf16" if k.endswith("16") else "fp32"]
                for k in ("diff16","diff32","casts","serial16","serial32","serial_casts")}
    if event=="full":
        return dict(casts=e["fp32"])
    if event=="wave":
        return dict(guards=[5120,17408,17408]*2,diff=[e["rows"]*5120]*2)
    if event=="band":
        return dict(diff=e["words"],bad=e["words"],guard_diff=5120)
    if event=="join":
        return dict(diff=e["words"],serial_diff=e["words"])
    return dict(diff=e["words"]) if event=="dense" else {}


def replay(raw,stage,sha,child,outer,root=ROOT):
    need(type(raw) is bytes and len(raw)<=65536 and digest(raw)==sha and
         type(child) is int and type(outer) is int,"input or exit")
    actual,_,prior,events = load(root)
    need(stage==actual,"stage")
    lines = raw.split(b"\n")
    failures = [key for key,value in (("partial",lines.pop()),("child",child),("outer guard",outer)) if value]
    peak = done = count = attention = products = bf = fp = 0
    remain,extra = [],[0]*4
    for i,line in enumerate(lines):
        item = json.loads(line)
        need(i<len(events) and type(item) is dict and encode(item)==line+b"\n","event bytes")
        if item.get("event")=="stop":
            need(i==len(lines)-1 and set(item)=={"event","reason"} and
                 type(item["reason"]) is str and item["reason"] in prior["REASONS"]|NEW_STOPS,"stop")
            failures.append("stop "+item["reason"])
            break
        ref = events[i]
        need(i==done and ref.keys()==item.keys(),"event after failure or missing coverage")
        if ref["event"]=="shape":
            peak = 0
        before = len(failures)
        bounds = limits(ref)
        for k,target in ref.items():
            x = item[k]
            if k=="peak":
                need(type(x) is int,"peak")
                if not peak<=x or not 0<x<12<<30:
                    failures.append(f"{i}.allocator")
                peak = x
            elif k=="fp32_extra":
                remain,ok = prior["extra_counts"](ref,x,remain)
                if not ok:
                    failures.append(f"{i}.fp32_extra")
            elif k in bounds:
                cap = bounds[k]
                if type(cap) is list:
                    need(type(x) is list and len(x)==len(cap) and
                         all(type(v) is int and 0<=v<=b for v,b in zip(x,cap)),"vector")
                else:
                    need(type(x) is int and 0<=x<=cap,"counter")
                if x!=target:
                    failures.append(f"{i}.{k}={x}")
            elif k in ("owners","finite"):
                if encode(x)!=encode(target):
                    failures.append(f"{i}.{k}")
            else:
                need(encode(x)==encode(target),"shape, stage or order")
        if len(failures)==before:
            done += 1
            if ref["event"]=="wave":
                count += 1
                attention += ref["words"][0]
                products += sum(ref["words"][1:])
            if ref["event"]=="chain":
                bf += sum(ref["bf16"])
                fp += sum(ref["fp32"])
                extra = [v+c for v,c in zip(extra,item["fp32_extra"])]
    if done!=len(events):
        failures.append("incomplete")
    else:
        need((count,attention,products,bf,fp)==(9,23587840,160432128,509524992,276779008),
             "coverage totals")
    return dict(stage=stage,sha256=sha,decision="stop" if failures else "synthetic_adjacent_match",
                checked_events=done,expected_events=len(events),failures=failures,
                checked_waves=count,groups_per_grid_variant=count*4672,
                next_attention_bf16=attention,gate_up_words_per_grid_variant=products,
                bf16_per_arm_vs_full=bf,fp32_per_arm_vs_full=fp,fp32_extra=extra,
                child=child,outer=outer,timing=False,reader_allowed=False,launch_allowed=False)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=ROOT)
    print(encode(plan(p.parse_args().repo.resolve(strict=True))).decode(),end="")
