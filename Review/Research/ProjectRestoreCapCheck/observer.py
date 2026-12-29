"""Phase observations for one synthetic service process. No tokens, paths or weights."""
from pathlib import Path
from types import FunctionType,SimpleNamespace
import fcntl
import os
import re
import stat
import subprocess
import tempfile
import time

LIMIT = 192 << 20
FD = "OS_RESTORE_PHASE_FD"
NAMES = ("loaded","selected","restore_start","restore_end","a_start","chat_start","chat_end",
         "a_end","b_start","b_end","replace_start","replace_end","cleanup","restored")
FIELDS = ("point","offset_ns","active","cache","peak","limit","rss_high")
WIRE = re.compile(rb"(?:0|[1-9][0-9]{0,18})(?: (?:0|[1-9][0-9]{0,18})){6}\n")
MAX_WIRE = 4096
HARD = 12 << 30


def check(ok,why="phase"):
    if not ok:
        raise ValueError(why)


def sequence(n,i):
    check(n in (8192,32704) and type(i) is int and 0<=i<10)
    if i>=6:
        return list(range(14)) if n==32704 and i==9 else [*range(10),12,13]
    ends = (4,7) if i in (0,2,5) else (8,9) if i in (1,3) else (5,6)
    return [0,1,*ends,12,13]


def bind(fn,**kw):
    return FunctionType(fn.__code__,dict(fn.__globals__,**kw),fn.__name__,fn.__defaults__,fn.__closure__)


def parse(data,spawn):
    check(type(spawn) is int and spawn>0 and type(data) is bytes and len(data)<=MAX_WIRE)
    marks=[]
    for line in data.splitlines(keepends=True):
        check(WIRE.fullmatch(line) and len(marks)<len(NAMES))
        row=dict(zip(FIELDS,map(int,line.split()),strict=True))
        row["offset_ns"]-=spawn
        marks.append(row)
    return marks


def validate(n,i,proof,full,peak=None):
    expected = sequence(n,i)
    check(type(proof) is dict and set(proof)=={"marks","poll_ns","peak_bytes","malformed"})
    records=proof["marks"]
    check(type(records) is list and len(records)<=len(expected) and type(full) is bool
          and type(proof["malformed"]) is bool)
    if full:
        check(not proof["malformed"] and len(records)==len(expected))
    if proof["malformed"]:
        check(not records)
    when,size=proof["poll_ns"],proof["peak_bytes"]
    check(type(when) is type(size) is int and 0<=when<2**63 and 0<=size<=1<<40 and
          (when==0)==(size==0) and (peak is None or peak==size))
    last=old_peak=rss=0
    for row,point in zip(records,expected):
        check(type(row) is dict and set(row)==set(FIELDS) and
              all(type(v) is int and 0<=v<2**63 for v in row.values()))
        check(row["point"]==point and row["offset_ns"]>last and
              max(row["active"],old_peak)<=row["peak"]<=1<<40 and
              0<row["rss_high"]<=1<<40 and rss<=row["rss_high"] and row["cache"]<=1<<40)
        before=records[0]["limit"]
        check(row["limit"]==(before if i<6 or point in (0,13) else min(before,LIMIT)))
        # MLX can retain a released buffer until the next allocation.
        # Checking cache <= limit here would reject valid observations.
        last,old_peak,rss=row["offset_ns"],row["peak"],row["rss_high"]
    return {r["point"]:r for r in records}


def summarize(proof):
    marks=proof["marks"]
    earlier=[x for x in marks if x["offset_ns"]<=proof["poll_ns"]]
    later=[x for x in marks if x["offset_ns"]>proof["poll_ns"]]
    return dict(previous=NAMES[earlier[-1]["point"]] if earlier else None,
                next=NAMES[later[0]["point"]] if later else None,
                last=NAMES[marks[-1]["point"]] if marks else None,
                count=len(marks),peak_sample_bytes=proof["peak_bytes"],
                max_observed_cache_bytes=max((m["cache"] for m in marks),default=None),
                maximum_rss_high=max((m["rss_high"] for m in marks),default=None),
                limit_changed=len(marks)>=2 and marks[0]["limit"]!=marks[1]["limit"],
                malformed=proof["malformed"])


def complete(n,i,rec,estimate):
    obs=rec["phases"]
    series=rec["trace"]["samples"]
    check(series)
    x=max(series,key=estimate)
    check(obs["poll_ns"]==round(x["seconds"]*1e9) and estimate(x)==obs["peak_bytes"]>0)
    by=validate(n,i,obs,True,rec["trace"]["sampled_peak_bytes"])
    row=rec["row"]
    offset=row["entry_offset_ns"]
    check(0<offset<by[0]["offset_ns"] and by[13]["offset_ns"]<rec["elapsed_ns"]
          and obs["poll_ns"]<rec["elapsed_ns"])
    check(max(m["rss_high"] for m in obs["marks"])<HARD and
          max(m["peak"] for m in obs["marks"])<HARD,"peak")
    done=offset+row["done_ns"]
    check(by[0]["offset_ns"]<done<by[12]["offset_ns"])
    check(all(m["peak"]<=row["peak_mlx_bytes"] for m in obs["marks"][:-2])
          and row["peak_mlx_bytes"]<=by[12]["peak"])
    for turn in row["turns"]:
        first,last={"a":(4,7),"b":(8,9),"seed":(4,7),"chat":(5,6),"replace-a":(10,11)}[turn["role"]]
        left,right=by[first]["offset_ns"],by[last]["offset_ns"]
        # The offer and callback probes bracket the nested service too.
        check(left<offset+turn["start_ns"]<offset+turn["end_ns"]<right<done)
        if turn["status"]=="served":
            check(left<offset+turn["first_ns"]<=offset+turn["last_ns"]<=right)
    return summarize(obs)


def capture(base,args,p,i,link,swaps,scratch,key):
    """Keep the registered launcher, polling, stops, timeouts and key handling intact."""
    check(FD not in os.environ and FD not in base["environment"](args.model,scratch,i,args.pin))
    state=dict(marks=[],poll_ns=0,peak_bytes=0,malformed=False)
    args.guard["phases"]=state
    with tempfile.TemporaryFile(dir=scratch.parent) as out:
        fd=out.fileno()
        m=os.fstat(fd)
        check(fd>=3 and stat.S_ISREG(m.st_mode) and m.st_nlink==0 and
              stat.S_IMODE(m.st_mode)==0o600 and m.st_size==0)
        flags=fcntl.fcntl(fd,fcntl.F_GETFL)
        fcntl.fcntl(fd,fcntl.F_SETFL,flags|os.O_APPEND)
        spawn=0
        child_started=False
        def monotonic_ns():
            nonlocal spawn
            tick=time.monotonic_ns()
            if not spawn:
                spawn=tick
            return tick
        def start(command,*,env,**kw):
            nonlocal child_started
            check(spawn and not child_started and FD not in env and "pass_fds" not in kw)
            child_started=True
            return subprocess.Popen(command,env=dict(env,**{FD:str(fd)}),pass_fds=(fd,),**kw)
        def observe(*a):
            row=base["driver"]["observe"](*a)
            size=base["api"]["estimate"](row)
            if size>state["peak_bytes"]:
                state.update(peak_bytes=size,poll_ns=round(row["seconds"]*1e9))
            return row
        proxy=SimpleNamespace(Popen=start,PIPE=subprocess.PIPE,DEVNULL=subprocess.DEVNULL,
                              TimeoutExpired=subprocess.TimeoutExpired,SubprocessError=subprocess.SubprocessError)
        clock=SimpleNamespace(monotonic_ns=monotonic_ns,time_ns=time.time_ns)
        call=bind(base["capture"],subprocess=proxy,time=clock,driver=dict(base["driver"],observe=observe))
        try:
            rec=call(args,p,i,link,swaps,scratch,key)
        finally:
            if child_started:
                try:
                    state["marks"]=parse(os.pread(fd,MAX_WIRE+1,0),spawn)
                    validate(p["size"],i,state,False)
                except (ValueError,OSError,OverflowError):
                    # Never retain a malformed wire payload. Keep the guard and mark unusable.
                    state.update(marks=[],malformed=True)
        rec["phases"]=state
        return rec
