"""Offline analysis. The external supervisor owns enrollment and resource evidence."""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy

ORDER=("control","relay","relay","control")
FIELDS="pre q k v rotateQ rotateK append expand attention o residual post gate up activate down final".split()
PROJECTION=(1,2,3,9,12,13,15)
T,V,F=2048*5120,2048*1024,2048*17408
WEIGHTS=5120*(5120*2+1024*2+17408*3)
BYTES=(256+8*T+2*WEIGHTS*9//16+4*F
       +4*(18*T+6*V+V+V//8+8*F)+24*V+512*(48+4*21))
MAX=2**64-1
BASE=Path(__file__).resolve().parents[1]/"RelayWitness"/"mixed.py"


def need(ok,why):
    if not ok:
        raise ValueError(why)


def pin(x):
    return type(x) is str and re.fullmatch("[0-9a-f]{64}",x) and x!="0"*64


def unique(pairs):
    d=dict(pairs)
    need(len(d)==len(pairs),"duplicate key")
    return d


def clock(x,n):
    need(type(x) is list and len(x)==n and all(type(t) is int and 0<t<MAX for t in x)
         and all(a<b for a,b in zip(x,x[1:])),"invalid clock")
    return x


def union(intervals):
    end=total=0
    for a,b in sorted(intervals):
        total+=max(0,b-max(a,end))
        end=max(end,b)
    return total


def measured(ticks,gpu):
    need(type(ticks) is list and len(ticks)==68,"counter extent")
    for pair in ticks:
        a,b=clock(pair,2)
        need(gpu[0]<=a<b<=gpu[1],"counter bracket")
    def edge(a,b):
        need(ticks[a][1]<=ticks[b][0],f"counter dependency {a} to {b}")
    for j in range(4):
        s=j*17
        # Same node data flow. Do not assume independent K,V or gate/up issue in order.
        for a,b in [(0,1),(0,2),(0,3),(1,4),(2,5),(3,6),(5,6),(6,7),(4,8),(7,8),
                    (8,9),(9,10),(10,11),(11,12),(11,13),(12,14),(13,14),(14,15),(15,16)]:
            edge(s+a,s+b)
        if j>=2:
            edge(s-34+16,s)
        if j%2:
            edge(s-17+6,s+7)
    p=[ticks[j*17+i] for j in range(4) for i in PROJECTION]
    a=ticks[8::17]
    used=union(a)+union(p)-union(a+p)
    joints={}
    for i in PROJECTION:
        group=ticks[i::17]
        joints[FIELDS[i]]=union(a)+union(group)-union(a+group)
    return dict(attention_ticks=union(a),projection_ticks=union(p),intersection_ticks=used,
                intersection_by_role=joints,intersection_fraction=Fraction(used,union(a)))


def parse(data,stdout):
    need(type(data) is bytes and len(data)<=65536 and data.endswith(b"\n"),"trace")
    rows=[json.loads(line,object_pairs_hook=unique) for line in data.splitlines()]
    need(len(rows)==4,"incomplete trial")
    windows=[]
    elapsed=[]
    for i,row in enumerate(rows):
        need(type(row) is dict and set(row)=={"index","path","fixed","outputs","wall","gpu","cpu","ticks"}
             and type(row["index"]) is int and row["index"]==i and row["path"]==ORDER[i],"order")
        for name in ("fixed","outputs"):
            need(pin(row[name]) and row[name]==rows[0][name],name)
        wall=clock(row["wall"],5)
        cpu=clock(row["cpu"],2)
        gpu=clock(row["gpu"],2)
        if i:
            for key in ("wall","cpu","gpu"):
                need(row[key][0]>rows[i-1][key][-1],"repeated clock")
        windows.append(measured(row["ticks"],gpu))
        elapsed.append(wall[-1]-wall[0])
    expected=dict(ok=True,buffers=BYTES,fixed=rows[0]["fixed"],outputs=rows[0]["outputs"],elapsed_ns=elapsed)
    need(json.dumps(stdout,sort_keys=True)==json.dumps(expected,sort_keys=True),"summary")
    return rows,windows


def review(data,stdout,*,trace_sha,workload,peak,checks):
    """Use only after independent binary, predecessor, guard and exit verification."""
    need(type(data) is bytes and sha256(data).hexdigest()==trace_sha and pin(workload),"enrollment")
    rows,windows=parse(data,stdout)
    need(sha256(BASE.read_bytes()).hexdigest()=="ab46894e92e09084cdbf882776551ab90d013f38d353f5cb3897d8c7909936b9"
         and sha256((BASE.parents[1]/"RelayPanel/test_panel.py").read_bytes()).hexdigest()==
         "aeb4a127d80310a7c612370a2481dda35d491bf83e822420af6b9a7532ddcd03","scorer")
    scorer=runpy.run_path(str(BASE))
    need(set(checks)==set(scorer["REQUIRED"]) and all(x is True for x in checks.values()),"prerequisites")
    observed=[dict(index=i,path=r["path"],peak=peak,workload=workload,
                   **dict(zip(scorer["CLOCKS"],r["wall"],strict=True)),**checks)
              for i,r in enumerate(rows)]
    result=scorer["score"](observed,workload)
    # A pass envelope may include stalls or preemption. Report separately from elapsed service.
    result["windows"]=windows
    result["incremental_intersection_both"]=all(
        windows[b]["intersection_fraction"]>windows[a]["intersection_fraction"] for a,b in [(0,1),(3,2)])
    result["demonstrated_simultaneous_arithmetic"]=False
    return result
