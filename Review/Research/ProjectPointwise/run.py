"""Register, run once under the coordinator's queue or replay from the three record files."""
from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import os
from pathlib import Path
import runpy
from statistics import median
import subprocess

HERE = Path(__file__).resolve().parent
FILES = {
    "stage.py":"37be7dbb09ff88fbe4a375b7bfdd5e2a9a66f76ecd924c6d4f122f4a46350de8",
    "point.metal":"eaba33228e6f6b3ccd357762a6ecc88294e302239c23aaea1dc6345572e17d51",
}
MANIFEST="697f6b0ba6874c475659ea5cd4d83d55b2bff3c42d3d90f5f8d8a6367cbd7fd8"
MSL="aa54bb5d1e379799212050423ded83e97c4409867c8ba4c0667798fadcf2c527"
if any(sha256((HERE/k).read_bytes()).hexdigest()!=v for k,v in FILES.items()):
    raise ValueError("Changed staging files")
stage = runpy.run_path(str(HERE/"stage.py"))
check,encode,digest,old,shapes = (stage[k] for k in ("check","encode","digest","old","SHAPES"))
parse,read,order,hot = (old[k] for k in ("parse","read","order","hot"))
FAIL = {20:"host_setup",21:"metal_library_refused",22:"pipeline_refused",23:"dispatch_or_clock",
        24:"output_mismatch_or_nonfinite",25:"event_error",124:"timeout"}
# Padded operation counts differ by a factor of four, with identical class shares.
COLUMNS=(47104,17408)
GATE=dict(min_wins=6,minimum_tops_exclusive="32.84",minimum_percent_cut_exclusive="4.99",
          columns=list(COLUMNS),orders=["pooled","AB","BA"],
          budget_source="87c2340fa5634373413514bee459a7169ac9677225b6ea883767b78f17c77c3f")


def layout(binary):
    check(hot["is_sha"](binary) and binary!="0"*64,"Invalid executable digest")
    return dict(schema=1,study="pointwise",manifest=MANIFEST,metal=MSL,
                binary=binary,device="Apple M5 Pro",ram_bytes=48<<30,power="AC Power",
                parents=stage["PARENTS"],prior=old["PRIOR"],oracle=old["ORACLE"],
                files={**FILES,"run.py":digest(read(HERE/"run.py"))},settings=stage["settings"](),
                budget=GATE,max_swapouts=0,timeout=180,automatic_promotion=False)


def inventory(root):
    stage["sdk_check"]()
    raw=read(root/"manifest.json")
    check(digest(raw)==MANIFEST,"Wrong stage")
    for k,pin in parse(raw)["staged"].items():
        check(digest(read(root/k))==pin,"Changed "+k)
    check(os.access(root/"bench",os.X_OK),"Build required")
    return encode(layout(digest(read(root/"bench"))))


def register(root):
    plan=inventory(root)
    records=root/"records"
    records.mkdir(mode=0o700)
    with (records/"plan.json").open("xb") as f:
        f.write(plan)
    return digest(plan)


def execute(root,pin):
    check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1","Queue flags required")
    plan=inventory(root)
    records=root/"records"
    check(not records.is_symlink() and {x.name for x in records.iterdir()}=={"plan.json"}
          and digest(plan)==pin and read(records/"plan.json")==plan,"Wrong or spent plan")
    swaps=old["swapouts"]()
    start=old["clock"]("start")
    check(start["start_power"]=="AC Power","AC required")
    # Exclusive creation consumes this registration even on a compile refusal.
    path=records/"trials.jsonl"
    with path.open("xb") as out:
        try:
            code=subprocess.run(["./bench"],cwd=root,stdin=subprocess.DEVNULL,stdout=out,
                                check=False,timeout=180).returncode
        except subprocess.TimeoutExpired:
            code=124
    clocks=dict(start,**old["clock"]("end"),swapouts=old["swapouts"]()-swaps,
                exit=code,trials_sha256=digest(read(path)))
    check(inventory(root)==plan,"Changed stage or binary")
    with (records/"clock.json").open("xb") as f:
        f.write(encode(clocks))


def sequence():
    for s in shapes:
        for fixture in range(3):
            for arm in (2,0,1):
                yield s,fixture,arm
        for arm in order:
            yield s,3,arm


def compare(rows):
    # The two kernel classes are replayed once with both chunk counts.
    # An exact median avoids decisions taken on rounded TOP/s or percentages.
    totals={}
    pass_all=True
    for orientation in GATE["orders"]:
        parts={}
        weighted=[Fraction(),Fraction()]
        for s,cols in zip(shapes,COLUMNS,strict=True):
            samples=rows[s["name"]]
            pairs=[samples[i:i+2] for i in range(0,len(order),2)]
            if orientation!="pooled":
                pairs=[p for p in pairs if p[0][2]==int(orientation=="BA")]
            ns=[[t[5] for p in pairs for t in p if t[2]==arm] for arm in (0,1)]
            host=[median(t[6] for p in pairs for t in p if t[2]==arm) for arm in (0,1)]
            med=list(map(median,ns))
            wins=sum(b<a for a,b in zip(*ns))
            if med[1]>=med[0] or (orientation=="pooled" and wins<GATE["min_wins"]):
                pass_all=False
            for arm in (0,1):
                weighted[arm]+=cols*Fraction(med[arm])*1000/s["useful_ops_per_dispatch"]
            parts[s["name"]]=dict(wins=wins,pairs=len(pairs),median_gpu_ns=med,median_host_ns=host,
                                  useful_tops=[s["useful_ops_per_dispatch"]/v/1000 for v in med])
        rate=[sum(COLUMNS)/v for v in weighted]
        saving=100*(weighted[0]-weighted[1])/weighted[0]
        meets=(rate[1]>Fraction(GATE["minimum_tops_exclusive"]) and
               saving>Fraction(GATE["minimum_percent_cut_exclusive"]))
        pass_all &= meets
        totals[orientation]=dict(shapes=parts,weighted_tops=list(map(float,rate)),
                                 weighted_gpu_cut_pct=float(saving),rate_and_cut_pass=meets)
    return dict(orders=totals,consider_real_packed_screen=pass_all)


def analyze(raw,clocks):
    t=dict(clocks)
    status=t.pop("exit",None)
    swaps=t.pop("swapouts",None)
    check(type(status) is int and -127<=status<=255 and type(swaps) is int and swaps==0,
          "Invalid exit or swap count")
    env=hot["validate_clocks"](t,raw)
    check(env["power"]=="AC Power" and env["awake_s"]<=181,"Clock or power guard")
    lines=[parse(x) for x in raw.splitlines()]
    check(not raw or raw.endswith(b"\n"),"Truncated record")
    if status==20:
        check(not lines,"Unexpected output before device check")
    elif lines:
        check(lines.pop(0)==["point-v1",MSL],"Wrong source identity")
    else:
        check(status<0 or status==124,"Missing header")
    expected=list(sequence())
    size=len(lines)
    if status==0:
        check(size==len(expected),"Incomplete success")
    elif status==21:
        check(not lines,"Compilation cannot follow execution")
    elif status==22:
        check(size in (0,len(expected)//2),"Pipeline failure out of order")
    elif status in (23,24,25):
        check(size<len(expected),"Failure after last dispatch")
    check(size<=len(expected),"Overlong trial")
    checked=elapsed=0
    refs={}
    rows={s["name"]:[] for s in shapes}
    for evt,(s,f,a) in zip(lines,expected):
        check(type(evt) is list and len(evt)==7 and
              all(type(evt[i]) is int for i in (0,1,2,3,5,6)) and
              evt[:4]==[s["k"],f,a,4096*s["groups"]] and 0<evt[5]<=evt[6]<=180_000_000_000,
              "Wrong case, dispatch order or interval")
        h=evt[4]
        check(hot["is_sha"](h) and h!="0"*64,"Invalid digest")
        n=s["name"]
        if f==0:
            ref=old["dyadic"](64,s["k"])
        elif f==1:
            ref=refs.setdefault(n,h)
            check(ref!=old["ORACLE"][n] and ref!=old["dyadic"](64,s["k"]),"Stress fixture reused")
        else:
            ref=old["ORACLE"][n]
        check(ref==h,"Output digest changed")
        checked+=evt[3]
        elapsed+=evt[6]
        if f==3:
            rows[n].append(evt)
    check(elapsed<env["awake_s"]*1e9,"Impossible host interval")
    result=dict(env,exit=status,complete=status==0,checked_words=checked,dispatches=size,
                synthetic=True,measure="completed command, repeated operands",
                arms=["rect","point"],eligible_for_release=False,eligible_for_dispatch=False)
    if status==0:
        return dict(result,**compare(rows))
    next_event=None
    if size<len(expected):
        s,f,a=expected[size]
        next_event=[s["name"],f,stage["ARMS"][a]]
    return dict(result,terminal=FAIL.get(status,"process_failure"),consider_real_packed_screen=False,
                next_unverified_dispatch=next_event)


def replay(folder,pin,evidence=None):
    root=Path(folder)
    check(not root.is_symlink() and {x.name for x in root.iterdir()}==
          {"plan.json","clock.json","trials.jsonl"},"Incomplete record set")
    plan,clock,raw=(read(root/k) for k in ("plan.json","clock.json","trials.jsonl"))
    check(digest(plan)==pin and plan==encode(layout(parse(plan)["binary"])),"Registration mismatch")
    receipt=digest(encode(dict(pin=pin,clock=digest(clock),samples=digest(raw))))
    check(evidence is None or receipt==evidence,"Evidence mismatch")
    return dict(analyze(raw,parse(clock)),registration=pin,evidence_sha256=receipt)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["register","run","replay"])
    p.add_argument("path",type=Path)
    p.add_argument("--pin")
    p.add_argument("--evidence")
    a=p.parse_args()
    if a.action=="register":
        check(not a.pin and not a.evidence,"Register separately")
        print(register(a.path))
    else:
        check(hot["is_sha"](a.pin),"Registration SHA-256 required")
        if a.action=="run":
            check(not a.evidence,"Replay evidence separately")
            execute(a.path,a.pin)
            folder=a.path/"records"
        else:
            folder=a.path
        report=replay(folder,a.pin,a.evidence)
        print(encode(report).decode(),end="")
        if a.action=="run" and not report["complete"]:
            raise SystemExit(1)
