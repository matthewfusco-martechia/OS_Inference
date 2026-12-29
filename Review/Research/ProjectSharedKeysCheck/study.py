"""One supervised 32K K32/V64 smoke. Public synthetic inputs only."""
from argparse import ArgumentParser, Namespace
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
from types import FunctionType, SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BANK = ROOT/"docs/prefill/project-cycle2/evidence"
STAGE = "cfb7081532a8f1e58d3538c54882ceca9e38a020a9094b548236ae765a26c7b1"
SCREEN = "94a76b8a8bdac96859684776123919b6c6cae624873c6fbfca2f17c38f1f606b"
SMOKE = "0cae81aa6162869a3478fff980ad5a325dc470c0fc80a8b48adc1f2b714762cf"
PROFILE = "qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-k32v64-shared-v1"
HELPERS = {
    "ProjectCombinedCheck/study.py":"48b464c96063e429731c8d1158c402f9bd7f183ff5174d2d5a08300ffe00cb8d",
    "ProjectCombinedCheck/design.py":"36709506a92478426dd73fd4d3c3e444f8e18fca4ef56cee67b39be9563fc9bd",
    "ProjectCombinedCheck/audit.py":"c6793134b02d48e3377b7e8ed0cf9290a2734d0d47c1ed10e648cea10f47376c",
    "ProjectStopCheck/stop.py":"e52b1a9d0de6cc1e19d8bcff78389ee255665ea2a7fdcec05ae277009df7a9dd",
    "ProjectSharedKeys/stage.py":"5e42a80996409007bb910dc275fc6fe23817df9026a6da34ea6d2285585aec26"}
for relative,pin in HELPERS.items():
    path = HERE.parent/relative
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("source pin changed")
C = runpy.run_path(str(HERE.parent/"ProjectCombinedCheck/study.py"))
S,H,P,check,read,encode,digest = (C[k] for k in ("S","H","P","check","read","encode","digest"))
N,ROW,PAGE = 32704,48640,512
RESERVE = 2560*ROW
A,B,T = S["NAMES"]
COMMANDS = C["D"]["commands"](N,"smoke")
for i,cmd in enumerate(COMMANDS):
    cmd[1] = f"{N}-sharedk32-{i:03d}"


def bind(fn,**values):
    return FunctionType(fn.__code__,dict(fn.__globals__,**values),fn.__name__,fn.__defaults__)


# Bind only the row-dependent ledger in a private instance. runpy returns
# copies of globals, so replacing a top-level variable alone is insufficient.
layout = dict(ROW=ROW,RESERVE=RESERVE,pitch=lambda n: ((n+PAGE-1)//PAGE)*PAGE*ROW)
D = dict(C["D"],**layout)
D["reservation"] = bind(D["reservation"],**layout)
D["account"] = bind(D["account"],reservation=D["reservation"])
service = bind(C["A"]["service"],D=D)
process = bind(C["A"]["process"],service=service)
audit = bind(C["A"]["analyze"],D=D,process=process)


def public_plan(name,pin):
    folder = BANK/name
    idx = json.loads(read(folder,"index.json",pin))
    study = idx["study"]
    check(study["stopped"] is False and study["pin"]==idx["files"]["plan.json"],"invalid parent")
    def get(key):
        return json.loads(read(folder/"data",key,idx["files"][key]))
    return get("plan.json"),get,idx


def controls(ctx):
    """Use only A/B K32 predictions and the original seven-ID chat prefix."""
    old = C["anchors"](ctx,N)
    prior,_,_ = public_plan("c-smoke-32704-01",SMOKE)
    check(old==prior["original_controls"] and C["D"]["commands"](N,"smoke")==prior["commands"],
          "incompatible underlying smoke")
    p,get,idx = public_plan("k32-02",SCREEN)
    check(p["groups"]==dict(key=32,value=64) and p["checkpoint"]==prior["checkpoint_sha256"] and
          p["inputs"]==prior["inputs_sha256"]==ctx[0]["INPUTS"] and p["project"]==S["MANIFEST"],
          "K32 profile or checkpoint")
    verified = json.loads(read(BANK/"k32-02","verified.json",idx["report_sha256"]))
    check(verified["complete"] and verified["plan_sha256"]==idx["study"]["pin"] and
          verified["evidence_sha256"]==idx["study"]["evidence"],"wrong K32 report")
    anchors = {}
    for case,i in ((A,14),(B,4)):
        job = p["jobs"][i]
        result = get(f"{i:02}.result.json")
        trace = get(f"{i:02}.trace.json")
        ids = result["token_ids"]
        before = old["forced-"+case]
        pair, = [r for r in verified["pairs"] if r["name"]==case and r["n"]==N]
        score = pair["candidate"]
        check(job["name"]==case and job["index"]==i and job["n"]==N and job["group"]=="k32" and
              job["prompt_file_sha256"]==before["prompt_sha256"] and result["kv_bits"]==4 and
              result["kv_group_size"]==p["groups"] and result["reused_tokens"]==0 and
              trace["binary_sha256"]==p["registered_cli"]["k32"] and trace["command"]==job["command"] and
              get(f"{i+1:02}.result.json")["token_ids"]==before["ids"] and
              score["exact"] and score["correct_positions"]==4 and
              score["predictions_sha256"]==digest(encode(ids)[:-1]),"K32 case pairing")
        anchors[case] = dict(forced=ids,natural=S["stopped"](ids),source_index=i)
    anchors[T] = dict(forced=None,natural=old["natural-"+T]["ids"],source_index=5)
    data = D["inputs"](ctx,N)
    for name,item in anchors.items():
        check(len(item["natural"])==(7 if name==T else 28),"wrong stop length")
        for forced in (False,True):
            ids = item["forced" if forced else "natural"]
            if ids is not None:
                check(S["answer"](ctx,data[name],ids,forced)["exact"],"wrong expected answer")
        item["prompt"] = data[name]["sha256"]
        check(old["natural-"+name]["prompt_sha256"]==item["prompt"],"wrong prompt binding")
    return anchors,sorted(r["cache_sha256"] for r in old.values()),idx["study"]


def plan(ctx,binary):
    source,_,_ = public_plan("c-smoke-32704-01",SMOKE)
    check(H["receipt"](binary) and binary!=source["binary_sha256"],"new K32 executable required")
    anchors,old,screen = controls(ctx)
    reg = ctx[0]["registration"](binary)
    check(reg["checkpoint_sha256"]==source["checkpoint_sha256"] and ROW==40*8*(64+8+8+64+4+4),
          "wrong checkpoint or layout")
    return dict(schema=1,n=N,profile="sharedk32",profile_label=PROFILE,commands=COMMANDS,binary_sha256=binary,
                checkpoint_sha256=reg["checkpoint_sha256"],inputs_sha256=reg["inputs_sha256"],
                fixture_hashes={k:digest(x) for k,x in ctx[3].items()},device=ctx[0]["classic"]["HOST"],
                helpers=HELPERS,driver=digest(read(HERE,"study.py")),stage=STAGE,controls=anchors,
                original_g64_caches=old,source=dict(smoke=SMOKE,stop=C["OLD"][N],screen=SCREEN,**screen),
                key_group=32,value_group=64,kv_bits=4,row_bytes=ROW,pitch_rows=PAGE,max_tokens=64,
                prefix_rows=30660,limit=D["LIMIT"],reserve=RESERVE,stop_inclusive=list(S["STOPS"]),
                ack_required=True,max_gap_s=1.5,resident_limit_exclusive=12<<30,
                timing_eligible=False,release_qualified=False)


class Drift(ValueError):
    def __init__(self,diagnostic):
        self.diagnostic = diagnostic
        super().__init__(diagnostic["reason"])


def divergent(p,i,case,ids,h,rows):
    """Preserve only public synthetic predictions and a digest on controlled drift."""
    cmd = p["commands"][i]
    check(case in cmd[6:] and type(ids) is list and len(ids)<=64 and
          all(type(x) is int and 0<=x<151936 for x in ids) and H["receipt"](h),"invalid observation")
    forced = cmd[2]=="forced"
    item = p["controls"][case]
    prior = None if i<6 else rows[S["NAMES"].index(case)+(0 if forced else 3)]["events"][0]
    expected = prior["ids"] if prior else item["forced" if forced else "natural"]
    partial = expected is None  # Only the independent forced private control.
    if partial:
        expected = item["natural"]
    reason = None
    first = next((k for k,(a,b) in enumerate(zip(ids,expected)) if a!=b),None)
    if first is None and (len(ids)<len(expected) or (not partial and len(ids)>len(expected))):
        first = min(len(ids),len(expected))
    if first is not None:
        reason = "prediction mismatch"
    elif partial and len(ids)!=64:
        first,reason = len(ids),"incomplete forced private control"
    elif h in p["original_g64_caches"]:
        reason = "stale G64 cache"
    elif prior and prior["cache_sha256"]!=h:
        reason = "active digest differs from fresh K32"
    elif i<6 and h in {row["events"][0]["cache_sha256"] for row in rows}:
        reason = "duplicate fresh cache"
    if reason:
        raise Drift(dict(reason=reason,case=case,ids=ids,cache_sha256=h,first_difference=first))


def compare(p,i,row,rows):
    cmd = p["commands"][i]
    check(row["index"]==i and row["trace"]["command"]==cmd and
          [r["case"] for r in row["events"]]==cmd[6:],"order or case drift")
    for r in row["events"]:
        case = r["case"]
        check(r["prompt_sha256"]==p["controls"][case]["prompt"] and
              r["forced"] is (cmd[2]=="forced"),"wrong input or policy")
        divergent(p,i,case,r["ids"],r["cache_sha256"],rows)


def analyze(ctx,p,pin,rows):
    check(0<len(rows)<=14,"invalid row count")
    for i,r in enumerate(rows):
        compare(p,i,r,rows[:i])
    # Includes same-binary forced vs natural scoring, every slot against its own
    # fresh control, ordered callbacks, cancellation, revocation and deferral.
    report = audit(ctx,p,pin,rows)
    for i,(row,item) in enumerate(zip(rows,report["runs"],strict=True)):
        check(item["all_visible"] and item["exact"]==item["count"] and
              all(t["score"]["stopped"] for t in item["tasks"].values()),"incorrect or invisible task")
        check(all(t["visible_ns"]<=t["token_times_ns"][1] for t in row["events"]),"late first visible")
        ack = row["ack_ns"]*1e-9
        times = [0.]+[x["seconds"] for x in row["trace"]["samples"]]+[ack]
        gap = max(b-a for a,b in zip(times,times[1:]))
        reasons = []
        if not item["sampled_below_12_gib"]:
            reasons.append("sampled residency reached 12 GiB")
        if item["missed_polls"]:
            reasons.append("missed memory polls")
        if gap>p["max_gap_s"]:
            reasons.append("memory poll gap over 1.5 s")
        tx = row["events"][0]["contract"]
        item.update(index=i,stage="control" if i<6 else "loaded",started_ns=row["started_ns"],
                    ended_ns=row["ended_ns"],elapsed_ns=row["elapsed_ns"],ack_ns=row["ack_ns"],
                    max_gap_s=gap,cancelled_prefix_ids=len(tx["ids"]) if tx else 0,failures=reasons)
        check(not reasons or i==len(rows)-1,"continued after resource hold")
    return report


# Signals or unclassifiable failures are terminal. Do not archive exception text,
# host stderr, local paths, prompt arrays or arbitrary dictionaries.
ERRORS = {
    "swap protection":"swap before ACK", "swap activity":"swap activity",
    "time limit":"timeout", "power or device":"power or device",
    "missing or oversized combined event":"absent or oversized event",
    "trailing event or failed process":"native exit or extra event",
    "wrong input or policy":"wrong input or policy", "order or case drift":"order or case drift",
    "late first visible":"late first visible", "incorrect or invisible task":"incorrect or invisible task",
    "foreign ticket":"foreign ticket", "completion acknowledgement":"completion acknowledgement",
    "cancel mutated history or retry diverged":"cancel or retry mismatch",
    "publication during denial or wrong release":"denial or release mismatch",
    "revocation coverage":"revocation coverage", "MLX lifetime peak":"MLX high water",
    "changed executable or inputs":"changed executable or inputs", "different stage":"different stage"}
REASONS = set(ERRORS.values())|{"interrupted","unverified native result","capture failed","preflight failed"}


def marker(p,pin,i,previous):
    return dict(pin=pin,index=i,previous=previous,command=p["commands"][i])


def write(path,raw):
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(path.parent,os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def collect(root,pin,ctx):
    root = Path(root)
    check(H["receipt"](pin) and root.is_dir() and not root.is_symlink(),"registration required")
    parse = ctx[0]["parse"]
    raw = read(root,"plan.json",pin)
    p = plan(ctx,parse(raw)["binary_sha256"])
    check(raw==encode(p),"wrong registered plan")
    files,names = {"plan.json":pin},{x.name for x in root.iterdir()}
    rows,bad,previous = [],None,pin
    def take(k):
        payload = read(root,k)
        files[k] = digest(payload)
        obj = parse(payload)
        check(payload==encode(obj),"noncanonical receipt")
        return obj
    for i in range(14):
        key = f"{i:02}"
        start,record,failure = key+".started",key+".json",key+".failure.json"
        if start not in names:
            break
        link = marker(p,pin,i,previous)
        check(take(start)==link and files[start]==digest(encode(link)),"launch link or order changed")
        if record not in names:
            bad = dict(reason="interrupted")
            if failure in names:
                failed = take(failure)
                bad = failed["failure"]
                check(encode(failed)==encode(dict(link,failure=bad)),"bad failure link")
                if set(bad)=={"reason"}:
                    check(bad["reason"] in REASONS,"unrecognized reason")
                else:
                    try:
                        divergent(p,i,bad["case"],bad["ids"],bad["cache_sha256"],rows)
                    except Drift as e:
                        check(encode(e.diagnostic)==encode(bad),"wrong mismatch evidence")
                    else:
                        raise ValueError("unsupported mismatch")
            break
        check(failure not in names,"ambiguous result")
        rows.append(take(record))
        previous = files[record]
    check(set(files)==names,"extra evidence or skipped launch")
    report = analyze(ctx,p,pin,rows) if rows else dict(pin=pin,profile=p["profile"],n=N,complete=False,
        verified=0,predictions=0,cache_audits=0,matched_predictions=0,matched_active_caches=0,summary={},runs=[])
    failures = []
    if report["runs"] and report["runs"][-1]["failures"]:
        check(bad is None,"started after resource hold")
        failures = [dict(index=len(rows)-1,reason=s) for s in report["runs"][-1]["failures"]]
    if bad:
        failures.append(dict(index=len(rows),**bad))
    full = len(rows)==14 and not failures
    cancelled = sum(r["cancelled_prefix_ids"] for r in report["runs"])
    if failures and report["summary"]:
        report["summary"]["observations_complete"] = False
    report.update(complete=full,contract_verified=full,controls_verified=len(rows)>=6 and
                  not any(f["index"]<6 for f in failures),failures=failures,
                  cancelled_prefix_ids=cancelled,total_delivered_ids=report["predictions"]+cancelled,
                  pending=list(range(len(rows)+int(bool(bad)),14)),stamp=digest(encode(files)),
                  stage_sha256=STAGE,release_qualified=False,timing_eligible=False)
    return p,rows,files,previous,report


def replay(folder,pin,stamp,tokenizer):
    report = collect(folder,pin,S["context"](ROOT,Path(tokenizer)))[-1]
    check(H["receipt"](stamp) and report["stamp"]==stamp and
          (report["complete"] or report["failures"]),"wrong stamp or successful partial prefix")
    return report


def seal(ctx,root,pin,out):
    _,_,files,_,report = collect(root,pin,ctx)
    check(report["complete"] or report["failures"],"cannot seal partial success")
    check(root.resolve() not in out.resolve().parents,"export outside study")
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    for name,h in files.items():
        write(out/name,read(root,name,h))
    check(collect(out,pin,ctx)[-1]==report,"archive mismatch")
    return report


def attest(ctx,args):
    stage = HERE.parent/"ProjectSharedKeys/stage.py"
    read(HERE.parent,"ProjectSharedKeys/stage.py",HELPERS["ProjectSharedKeys/stage.py"])
    g = runpy.run_path(str(stage))
    check(args.binary.name=="project-probe" and args.binary.resolve(strict=True)==args.binary and
          g["PROFILE"]==PROFILE and g["commands"]()==COMMANDS and
          digest(encode(g["check"](args.native,args.binary.parent)))==STAGE,"different stage")
    P["sources"](ROOT,P["LIVE"],P["HOST"])
    return P["inspect"](ctx,args)


def launch(cmd,**kwargs):
    # The stock collector scrubs its environment. This staged host additionally
    # requires the power guard already checked in the parent and at launch.
    check(os.environ.get("OS_REQUIRE_POWER")=="1","power or device")
    kwargs["env"]["OS_REQUIRE_POWER"] = "1"
    return subprocess.Popen(cmd,**kwargs)


capture = bind(C["capture"],subprocess=SimpleNamespace(PIPE=subprocess.PIPE,Popen=launch))


def step(ctx,args):
    root,pin,i = args.root,args.pin,args.index
    p,rows,_,previous,report = collect(root,pin,ctx)
    check(i==len(rows)<14 and not report["failures"] and
          (i<6 or report["controls_verified"]),"spent index or prior failure")
    link = marker(p,pin,i,previous)
    write(root/f"{i:02}.started",encode(link))
    with TemporaryDirectory(prefix="sharedkeys-") as private:
        reason = "preflight failed"
        try:
            check(attest(ctx,args)==p["binary_sha256"],"changed executable or inputs")
            reason = "capture failed"
            row = capture(ctx,Namespace(**dict(vars(args),root=Path(private))),p)
            reason = "unverified native result"
            check(attest(ctx,args)==p["binary_sha256"],"changed executable or inputs")
            analyze(ctx,p,pin,rows+[row])
        except BaseException as exc:
            if isinstance(exc,Drift):
                failure = exc.diagnostic
            else:
                msg = "interrupted" if isinstance(exc,(KeyboardInterrupt,SystemExit)) else ERRORS.get(str(exc),reason)
                failure = dict(reason=msg)
            write(root/f"{i:02}.failure.json",encode(dict(link,failure=failure)))
        else:
            write(root/f"{i:02}.json",encode(row))
    return collect(root,pin,ctx)[-1]


def interrupted(*_):
    raise KeyboardInterrupt()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("init","step","partial","seal","replay"))
    parser.add_argument("root",type=Path)
    parser.add_argument("--tokenizer",required=True,type=Path)
    parser.add_argument("--native",type=Path,default=ROOT.parent/"project-combined")
    parser.add_argument("--model",type=Path)
    parser.add_argument("--binary",type=Path)
    parser.add_argument("--fixtures",type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--index",type=int,choices=range(14))
    parser.add_argument("--out",type=Path)
    parser.add_argument("--stamp")
    a = parser.parse_args()
    os.umask(0o077)
    if a.action=="replay":
        result = replay(a.root,a.pin,a.stamp,a.tokenizer)
    else:
        ctx = S["context"](ROOT,a.tokenizer)
        if a.action in ("init","step"):
            check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")==os.getenv("OS_REQUIRE_POWER")=="1"
                  and a.binary and a.fixtures and a.model and shutil.disk_usage(a.root.parent).free>10<<30,
                  "exclusive AC queue, explicit inputs and space required")
            if a.action=="init":
                raw = encode(plan(ctx,attest(ctx,a)))
                a.root.mkdir(mode=0o700,parents=True,exist_ok=False)
                write(a.root/"plan.json",raw)
                print(digest(raw))
                return
            check(a.index is not None,"one explicit job index required")
            for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
                signal.signal(sig,interrupted)
            result = step(ctx,a)
        elif a.action=="seal":
            check(a.out is not None,"explicit new archive directory required")
            result = seal(ctx,a.root,a.pin,a.out)
        else:
            result = collect(a.root,a.pin,ctx)[-1]
    print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))
    if a.action=="step" and result["failures"]:
        raise SystemExit(1)


if __name__=="__main__":
    try:
        main()
    except (KeyError,IndexError,TypeError,ValueError,OSError):
        raise SystemExit("Shared K32 registration or evidence rejected.") from None
