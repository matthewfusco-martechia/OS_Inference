"""Pure offline child receipts. A host must separately seal attempts and parents."""
from functools import lru_cache
from hashlib import sha256
import re

ROWS={"g64":46080,"k32":48640}
CASES=tuple((k,o,"retain") for k in ROWS for o in ("mlx_first","metal_first"))+tuple(
    (k,"metal_first","mutate") for k in ROWS)
CAP=4 << 30
MEMORY=("task_resident_peak","task_footprint_peak","metal_max_observed","wait4_peak_rss")


def check(valid,why):
    if not valid:
        raise ValueError(why)


@lru_cache(maxsize=4,typed=True)
def digest(layout,changed=False):
    """Plane-major, head-major, 166 active rows. Excludes all 346 padding rows."""
    check(layout in ROWS and type(changed) is bool,"geometry")
    sha=sha256()
    size=0
    for plane in range(240):
        width=(64,8 if layout=="k32" else 4,8 if layout=="k32" else 4,64,4,4)[plane%6]
        for head in range(8):
            data=bytes([1+(plane+31*head)%240])*(166*width)
            if changed and plane==239 and head==7:
                data=data[:-4]+b"\xff"*4
            sha.update(data)
            size+=len(data)
    check(size==166*ROWS[layout],"logical bytes")
    return sha.hexdigest()


def expected(layout,order,mode):
    check((layout,order,mode) in CASES,"unsupported child")
    row=ROWS[layout]
    first=order=="mlx_first"
    mutated=mode=="mutate"
    gate,extent,tail=33280*row,30720*row,2560*row
    poll=f"bridge 3 {gate} 0 {tail} {69120*row} 1 {512*row}"
    blit=f"blit 240 {extent}"
    original=digest(layout)
    def audit(label,key=original):
        return f"audit {label} {166*row} {key} {key}"
    steps=[f"alias 240 {30660*row} {extent}",f"publish 2 160 7 166 512 {512*row}",
           audit("committed"),"abort 600 2044 30660 30720","cancel 1 2 0 1 0 1",audit("cancelled"),
           "record 1 0 240 0 240 0 0 0 0",poll,"stale 1"]
    if first:
        steps.extend(["record 1 1 0 240 240 0 0 0 0",poll,blit])
    else:
        steps.extend([blit,"record 1 0 240 0 0 240 0 0 0",poll])
    steps.extend(["record 3 1 0 240 0 240 1 1 0",poll,
                  f"bridge 4 {gate} {extent} {tail} {38400*row} 0 {512*row}","duplicate 1",
                  "record 4 1 0 240 0 240 1 1 1",f"bridge 4 {gate} 0 {tail} {38400*row} 0 {512*row}",
                  audit("before_ack",digest(layout,mutated))])
    if not mutated:
        steps.extend(["bridge 1 0 0 0 0 0 0",audit("settled"),f"detach 2 1 {512*row}"])
    else:
        steps.append(f"veto 1 0 {33792*row}")
    states=[(0,0,1)]
    if first:
        states.extend([(239,0,1),(240,0,1),(240,239,1)])
    else:
        states.extend([(0,239,1),(0,240,2),(239,240,2)])
    states.extend([(240,240,3),(240,240,4)])
    return steps+[f"private {ml} {gpu} {5 if mutated else state}" for ml,gpu,state in states]+[
        f"terminal 240 240 240 {int(mutated)} {(33792 if mutated else 512)*row} 0","loss 0 0 0"]


def check_memory(memory):
    check(type(memory) is dict and set(memory)==set(MEMORY) and
          all(type(x) is int and 0<x<CAP for x in memory.values()) and
          memory["metal_max_observed"]>=15<<20,"memory witness")


def parse_stdout(layout,order,mode,raw,peak):
    lines=expected(layout,order,mode)
    prefix=("\n".join(lines)+"\n").encode("ascii")
    check(type(raw) is bytes and len(raw)<4096 and raw.startswith(prefix),"event trace")
    values=re.fullmatch(rb"memory ([1-9][0-9]{0,9}) ([1-9][0-9]{0,9}) ([1-9][0-9]{0,9})\n",
                        raw[len(prefix):])
    check(values is not None,"memory syntax")
    memory=dict(zip(MEMORY,[*map(int,values.groups()),peak],strict=True))
    check_memory(memory)
    return lines,memory


def verify(rows):
    """Only the six replayed child payloads, after independent host verification."""
    check(type(rows) is list and len(rows)==len(CASES),"incomplete series")
    for (layout,order,mode),row in zip(CASES,rows,strict=True):
        check(type(row) is dict and set(row)=={"layout","order","mode","lines","memory"} and
              (row["layout"],row["order"],row["mode"])==(layout,order,mode) and
              row["lines"]==expected(layout,order,mode),"wrong attempt")
        check_memory(row["memory"])
    return dict(attempts=6,retained_detaches=4,mutation_vetoes=2,public_unmaps=6,
                private_mlx_callbacks=1440,private_metal_callbacks=1440,data_owners_expired=1440,
                max_observed_bytes={k:max(r["memory"][k] for r in rows) for k in MEMORY},
                grant_bytes=0,live_authority=False,release_qualified=False,
                model=False,allocator_release_proven=False,timing_eligible=False)
