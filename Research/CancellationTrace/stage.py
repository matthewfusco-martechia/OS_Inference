"""Disabled C/H projection only. No compilation, dispatch or external enrollment."""
from hashlib import sha256
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
REF=HERE.parent/'ScoringBridge'
PIN={
 "Probe.c.in":"9e4ab84a2d4d4ae9bcaffe4ed9964cfa2b41a0fd8b5dcd73a911a0030155f211",
 "Probe.swift.in":"6418aeb9fc8419afa2d1b453cab084cb0dd446ec6241ff3c679228fb392ccbaf",
 "Probe.h":"d70df930655f83d4a32a95d05e4e57bacfdaf72585680a3cdbc97e1b8c03c010"}
PAIR={"Bridge.c":"99f3284212ed4e1bf1014c87685dce33a049be6539865070386a142689dfca06",
      "Bridge.h":"5488c95f696e19e8cb398c89b73ee33c9e2ff5d5b80d56af0869a2bd74444ba5"}
GUARD=b'#ifndef ORCHARD284_ISOLATED_FIXTURE\n#error "Disabled fixture"\n#endif\n'
BEFORE=b'static int move269(int from, int to) {'
AFTER=b'''static _Atomic int late_attempts;
static int move269(int from, int to) {
    if (from==SCORING && to==SCORED && atomic_load(&state)==HELD)
        atomic_fetch_add(&late_attempts,1);'''


def need(v):
    if not v:raise ValueError("fixture drift")


def hashes(files):
    return {k:sha256(v).hexdigest() for k,v in files.items()}


def read(k):
    need(k in PIN)
    p=HERE/k
    need(p.resolve(strict=True)==p and p.stat().st_nlink==1)
    raw=p.read_bytes()
    need(sha256(raw).hexdigest()==PIN[k])
    return raw


def baseline():
    pair={k:(REF/k).read_bytes() for k in PAIR}
    need(hashes(pair)==PAIR)
    return pair

def materials():
    out=baseline()
    body=out["Bridge.c"]
    tail=read("Probe.c.in")
    need(body.count(BEFORE)==1 and AFTER not in body)
    out["Bridge.c"]=GUARD+body.replace(BEFORE,AFTER)+tail
    out["Probe.h"]=read("Probe.h")
    out["Probe.swift"]=read("Probe.swift.in")
    need(out["Bridge.c"][len(GUARD):-len(tail)].replace(AFTER,BEFORE)==body)
    need(b"(void)seal; return 0;" in body)
    return out


def verify(files):
    need(type(files) is dict and all(type(x) is bytes for x in files.values()) and files==materials())
    return dict(sha256=sha256(json.dumps(hashes(files),sort_keys=True,separators=(",",":")).encode()).hexdigest(),
                launch=False,authority=False,runtime_verified=False)


def outcome(*,attempts,outer_exit,worker_exit,reaped,contained,stdout,stderr,elapsed_ns):
    """Expected shape only. Independent authenticated evidence is still required."""
    need(type(attempts) is type(worker_exit) is type(outer_exit) is type(elapsed_ns) is int)
    need(attempts==1 and worker_exit==outer_exit==0 and reaped is True and contained is True)
    need(type(stdout) is type(stderr) is bytes and not stdout and not stderr and 0<elapsed_ns<=5_000_000_000)
    return dict(shape_only=True,launch=False,qualification=False)
