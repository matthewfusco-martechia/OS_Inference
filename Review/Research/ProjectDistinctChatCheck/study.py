"""Register, collect or replay one six-process distinct-history experiment."""
from argparse import ArgumentParser, Namespace
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import signal
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROBE = HERE.parent/"ProjectDistinctChat"
STAGE = "686140e46a7ef37cada2e0fcff9e18d6ff7906c880733abd1a20150ea343c422"
STAGER = "e7f81dfa2014ec8ac26a62aacbb9ee012a7d0b22616483cff4a006de1055c0ea"
RETAINED = "91f7051e289a0e55365dd377b398376a22f25002b6c71ea97c36526152a0271d"
RET_CONTRACT = "7c0719b71cba2c5516e425eda55e9af52c8945328ed123480290a8e5bf5a9e3c"
COMPANION = "9747162746a44ebc03cadde3575ca3513ffd1de89630ba692ed6dcc7e7f4b49a"
CONTRACT = "c688e8969adbfcdf44d46a8e2a0b77f1f674eac9f30bb2d1badf5dd7f284a50a"


def trusted(path,pin):
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("changed validation source")
    return runpy.run_path(str(path))


K = trusted(HERE/"contract.py",CONTRACT)
V = trusted(HERE.parent/"ProjectReleaseReview/review.py",COMPANION)
retained = HERE.parent/"ProjectRetainedCheck"
if (retained/"contract.py").is_symlink() or sha256((retained/"contract.py").read_bytes()).hexdigest()!=RET_CONTRACT:
    raise ValueError("changed retained verifier")
R = trusted(retained/"study.py",RETAINED)
C,B,S,P,H = (R[k] for k in ("C","B","S","P","H"))
check,read,encode,digest = (R[k] for k in ("check","read","encode","digest"))
PROFILES,LOADED = K["PROFILES"],K["LOADED"]
AGENTS = (K["A"],K["B"])
FRESH = (K["X"],K["Y"])
Rejected = K["Rejected"]
HOST_FAILURES = {b"project-probe failed: distinct_reply\n":"host rejected the natural response",
                 b"project-probe failed: distinct_state\n":"host rejected the active history",
                 b"project-probe failed: distinct_input\n":"host rejected ticket bytes"}
COLLECT_FAILURES = {"swap protection":"swap before acknowledgement", "time limit":"process timeout",
                    "power or device":"power or host drift", "native drift":"stage changed",
                    "executable or model drift":"binary or checkpoint changed",
                    "missing or oversized combined event":"missing or invalid terminal event",
                    "trailing event or failed process":"unexpected output or nonzero exit"}
# Only messages written as literals by this independent validator are publishable.
FAILURES = set(HOST_FAILURES.values()) | set(COLLECT_FAILURES.values()) | {
    "interrupted","collector or host failed","unverified process record","invalid process timing",
    "power or swap change","wrong command or registration","wrong profile or host clocks",
    "invalid token stream","private prompt mismatch","wrong cancelled private prefix",
    "private answer length","wrong private digits","missing natural stop","invalid private history",
    "private and agent cache collision","private stream differs from fresh","private cache differs from fresh",
    "fresh histories indistinguishable","agent prompt or stream mismatch","agent cache mismatch",
    "callback or visibility order","command clocks","interrupt fields","interrupt reservation",
    "release or nested service order","premature interruption","cancelled parent resumed",
    "overlapping continuation","invalid MLX high water","terminal audit order","missing fresh controls",
    "unexpected event inventory","wrong phase or authorization","denial or grant mismatch","turn count",
    "turn fields","case or status","unaccounted KV reservation","cancelled state published",
    "committed bytes or history","stale or wrong slot history","admission exceeds ceiling"}


def parents(ctx,control,priors):
    check(len(priors)==4,"four retained priors required")
    pins,stamps,times,links = set(),set(),[],[]
    binaries = []
    for profile,(path,pin,stamp) in zip(("background",*LOADED),(control,*priors),strict=True):
        check(H["receipt"](pin) and H["receipt"](stamp) and pin not in pins and stamp not in stamps,
              "duplicate or invalid parent")
        pins.add(pin)
        stamps.add(stamp)
        folder = Path(path)
        bg = profile=="background"
        if bg:
            result = B["review"](ctx,folder,pin)
        else:
            result = R["review"](ctx,folder,pin,links[0])
            check(result["profile"]==profile,"retained parents out of order")
        check(result["contract_verified"] is True and digest(encode(result))==stamp,"unqualified parent or stamp")
        V["review"](folder,dict(kind="background" if bg else "retained",pin=pin,evidence=stamp,stopped=False),
                    dict(result,stamp=stamp))
        trace = ctx[0]["parse"](read(folder,"trace.json",result["trace_sha256"]))
        times.append((trace["started_ns"],trace["ended_ns"]))
        binaries.append(trace["trace"]["binary_sha256"])
        links.append(dict(pin=pin,stamp=stamp) if bg else dict(profile=profile,pin=pin,stamp=stamp))
    check(len(set(binaries[1:]))==1 and binaries[0]!=binaries[1],"different retained host")
    ordered = [times[0],*sorted(times[1:])]
    check(all(a[1]<b[0] for a,b in zip(ordered,ordered[1:])),"parent launch chronology")
    return dict(parent=links[0],priors=links[1:],after_ns=ordered[-1][1],prior_binaries=binaries[:2])


def plan(ctx,prior,binary):
    check(H["receipt"](binary) and binary not in prior["prior_binaries"] and H["receipt"](STAGE),
          "distinct probe binary required")
    # Rebuild the project controls using the frozen, ordinary prompts and roots.
    base = B["plan"](ctx,binary)
    agents = {k:base["original"][k] for k in AGENTS}
    check(all(len(a["ids"])==28 for a in agents.values()),"agent controls")
    tickets = {k:dict(prompt_sha256=r["prompt_sha256"],digits=r["digits"])
               for k,r in K["fixtures"](ctx[1]).items()}
    return dict(schema=1,n=8192,study="distinct-chat",**prior,binary=binary,
                sources=STAGE,stager=STAGER,collector=digest(read(HERE,"study.py")),contract=CONTRACT,
                retained=RETAINED,retained_contract=RET_CONTRACT,release_review=COMPANION,
                execution=base["profile"],host=base["host"],checkpoint=base["checkpoint"],
                inputs=base["inputs"],fixtures=base["fixtures"],agents=agents,tickets=tickets,
                distinct_fixture=K["FIXTURE"],commands=[K["design"](x)["command"] for x in PROFILES],
                max_tokens=64,chat_length=128,chat_active_rows=134,checks=K["CHECKS"],
                deadline_s=640,max_gap_s=1.5,cap_bytes=K["LIMIT"],resident_limit_exclusive=12<<30,
                timing_eligible=False,release_qualified=False)


def labels(profile):
    return dict(stage="interruption" if profile in LOADED else "fresh",cases=K["design"](profile)["cases"])


def process(ctx,registration,pin,index,record,previous,after_ns,controls):
    trace, events = record["trace"],record["events"]
    keys = {"pin","index","profile","stage","cases","previous","events","trace","started_ns","ended_ns",
            "elapsed_ns","swap_before","swap_after","ack_ns"}
    profile = PROFILES[index]
    demand = K["demand"]
    demand(set(record)==keys and set(trace)==H["TRACE"] and type(events) is list and len(events)==1,
           "unverified process record")
    K["fields"](record,"wrong command or registration",pin=pin,index=index,profile=profile,previous=previous,
                **labels(profile))
    K["fields"](trace,"wrong command or registration",command=registration["commands"][index],
                 binary_sha256=registration["binary"])
    ack,elapsed,started,ended = (record[k+"_ns"] for k in ("ack","elapsed","started","ended"))
    demand(all(K["positive"](t) for t in (ack,elapsed,started,ended)) and
           after_ns<started<ended and ack<elapsed<=registration["deadline_s"]*10**9,
           "wrong profile or host clocks")
    demand(type(record["swap_before"]) is type(record["swap_after"]) is int and
           record["swap_before"]==record["swap_after"]>=0,"power or swap change")
    K["fields"](trace,"power or swap change",power_start="AC Power",power_end="AC Power",swapouts=0)
    K["fields"](trace,"invalid process timing",elapsed_s=elapsed*1e-9,wall_s=(ended-started)*1e-9)
    case = K["service"](events[0],profile,ack,registration["agents"],controls)
    q = ctx[0]["classic"]["process"](trace,registration["commands"][index],registration["binary"],
                                    case["terminal_ns"]*1e-9)
    times = [0.]+[r["seconds"] for r in trace["samples"]]+[ack*1e-9]
    demand(q["samples"]>0 and times[-2]<=times[-1]+1e-6 and
           all(t<=times[-1]+1e-6 for t in trace["missed"]),"unverified process record")
    gap = max(b-a for a,b in zip(times,times[1:]))
    failures = []
    if not q["sampled_below_12_gib"]:
        failures.append("sampled residency reached 12 GiB")
    if q["missed_polls"]:
        failures.append("missing memory samples")
    if gap>registration["max_gap_s"]:
        failures.append("sample gap over 1.5 s")
    return dict(case,index=index,stage=record["stage"],ack_ns=ack,
                started_ns=started,ended_ns=ended,elapsed_ns=elapsed,process=q,max_poll_gap_s=gap,
                failures=failures)


def attempt(pin,index,previous):
    return dict(pin=pin,index=index,profile=PROFILES[index],previous=previous)


class Study:
    def __init__(self,ctx,prior):
        self.ctx,self.prior = ctx,prior

    def collect(self,root,pin):
        check(H["receipt"](pin) and root.is_dir() and not root.is_symlink(),"registration required")
        parse = self.ctx[0]["parse"]
        raw = read(root,"plan.json",pin)
        p = plan(self.ctx,self.prior,parse(raw)["binary"])
        check(raw==encode(p),"study registration drift")
        names = {x.name for x in root.iterdir()}
        files,rows,controls = {"plan.json":pin},[],{}
        prev,after = pin,p["after_ns"]

        def take(name):
            data = read(root,name)
            files[name] = digest(data)
            return data

        for i,profile in enumerate(PROFILES):
            start,ok,bad = f"{i:02}.started",f"{i:02}.json",f"{i:02}.failure.json"
            if start not in names:
                break
            check(not rows or not rows[-1]["failures"],"continued after a failed launch")
            linked = attempt(pin,i,prev)
            check(take(start)==encode(linked),"unregistered start or reordered process")
            if ok not in names:
                reason = "interrupted"
                if bad in names:
                    failure = take(bad)
                    reason = parse(failure)["reason"]
                    check(reason in FAILURES and failure==encode(dict(linked,reason=reason)),"failure receipt")
                rows.append(dict(index=i,profile=profile,**labels(profile),failures=[reason]))
                break
            check(bad not in names,"ambiguous terminal receipt")
            raw = take(ok)
            data = parse(raw)
            check(encode(data)==raw,"noncanonical record")
            row = process(self.ctx,p,pin,i,data,prev,after,controls)
            rows.append(row)
            if i<2 and not row["failures"]:
                controls[FRESH[i]] = row["fresh"]
            prev,after = files[ok],data["ended_ns"]
        check(set(files)==names,"extra or missing registered files")
        return p,rows,controls,files,prev,after

    def replay(self,root,pin,stamp=None,partial=False):
        p,rows,controls,files,_,_ = self.collect(root,pin)
        actual = digest(encode(files))
        check(stamp is None or stamp==actual,"evidence stamp mismatch")
        failures = [dict(index=r["index"],profile=r["profile"],reasons=r["failures"]) for r in rows if r["failures"]]
        complete = len(rows)==len(PROFILES) and not failures
        check(complete or failures or partial,"incomplete successful prefix")
        return dict(pin=pin,stamp=actual,stage_sha256=p["sources"],complete=complete,
                    contract_verified=complete,controls_verified=len(controls)==2,
                    matched_ids=sum(r.get("matched_ids",0) for r in rows),cases=rows,failures=failures,
                    pending=list(range(len(rows),len(PROFILES))),release_qualified=False,timing_eligible=False)

    def seal(self,root,pin,out):
        result = self.replay(root,pin)
        files = self.collect(root,pin)[3]
        check(result["stamp"]==digest(encode(files)) and root.resolve() not in out.resolve().parents,
              "changed or nested output")
        out.mkdir(mode=0o700,parents=True,exist_ok=False)
        for key,h in files.items():
            write(out/key,read(root,key,h))
        check(self.replay(out,pin,result["stamp"])==result,"export mismatch")
        return result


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


def attest_source(args):
    probe = trusted(PROBE/"stage.py",STAGER)
    return B["bind"](B["attest_source"],G=probe,STAGE=STAGE)(args)


def reason(exc,tmp,phase):
    if isinstance(exc,(KeyboardInterrupt,SystemExit)):
        return "interrupted"
    if isinstance(exc,Rejected) and str(exc) in FAILURES:
        return str(exc)
    if phase=="verify":
        return "unverified process record"
    log = tmp/"private.stderr"
    if log.is_file() and not log.is_symlink() and log.stat().st_size<=128:
        code = HOST_FAILURES.get(log.read_bytes())
        if code:
            return code
    return COLLECT_FAILURES.get(str(exc),"collector or host failed")


def capture(study,args):
    root,pin,i = args.root,args.pin,args.index
    p,rows,controls,_,prev,after = study.collect(root,pin)
    check(type(i) is int and i==len(rows)<len(PROFILES) and not any(r["failures"] for r in rows),
          "attempt spent, failed or out of order")
    check(i<2 or len(controls)==2,"both controls required")
    marker = attempt(pin,i,prev)
    write(root/f"{i:02}.started",encode(marker))
    with TemporaryDirectory(prefix="distinct-chat-") as private:
        tmp = Path(private)
        phase = "capture"
        try:
            cmd = p["commands"][i]
            run = B["bind"](C["capture"],native=lambda _:attest_source(args),CMD=cmd)
            run(study.ctx,Namespace(**dict(vars(args),root=tmp)),p)
            phase = "verify"
            check(read(tmp,"started")== (pin+"\n").encode(),"start marker")
            parse = study.ctx[0]["parse"]
            record = parse(read(tmp,"trace.json"))
            check(record["pin"]==pin and not {"index","profile","previous","events"} & record.keys(),"identity")
            event = read(tmp,"events.jsonl")
            record.update(marker,events=[parse(event)],**labels(PROFILES[i]))
            check(event==encode(record["events"][0]),"one canonical event")
            process(study.ctx,p,pin,i,record,prev,after,controls)
        except BaseException as exc:
            write(root/f"{i:02}.failure.json",encode(dict(marker,reason=reason(exc,tmp,phase))))
        else:
            write(root/f"{i:02}.json",encode(record))
    return study.replay(root,pin,partial=True)


def interrupted(*_):
    raise KeyboardInterrupt()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("init","capture","replay","seal"))
    parser.add_argument("root",type=Path)
    parser.add_argument("--tokenizer",type=Path,required=True)
    parser.add_argument("--control",nargs=3,required=True,metavar=("DIR","PIN","STAMP"))
    parser.add_argument("--prior",nargs=3,required=True,action="append",metavar=("DIR","PIN","STAMP"))
    parser.add_argument("--native",type=Path,default=ROOT.parent/"project-combined")
    parser.add_argument("--binary",type=Path)
    parser.add_argument("--fixtures",type=Path)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--index",type=int,choices=range(6))
    parser.add_argument("--stamp")
    parser.add_argument("--partial",action="store_true")
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    ctx = S["context"](ROOT,args.tokenizer)
    study = Study(ctx,parents(ctx,args.control,args.prior))
    if args.action in ("init","capture"):
        check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")==os.getenv("OS_REQUIRE_POWER")=="1"
              and args.binary and args.fixtures and args.model,"exclusive AC queue and explicit inputs required")
        if args.action=="init":
            attest_source(args)
            P["sources"](ROOT,P["LIVE"],P["HOST"])
            raw = encode(plan(ctx,study.prior,P["inspect"](ctx,args)))
            args.root.mkdir(mode=0o700,parents=True,exist_ok=False)
            write(args.root/"plan.json",raw)
            print(digest(raw))
            return
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,interrupted)
        result = capture(study,args)
    elif args.action=="replay":
        check(args.partial or H["receipt"](args.stamp),"sealed evidence stamp required")
        result = study.replay(args.root,args.pin,args.stamp,args.partial)
    else:
        check(args.out is not None,"new export directory required")
        result = study.seal(args.root,args.pin,args.out)
    print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))
    if args.action=="capture" and result["failures"]:
        raise SystemExit(1)


if __name__=="__main__":
    try:
        main()
    except (KeyError,ValueError,TypeError,IndexError,OSError):
        raise SystemExit("Distinct-chat registration, controls or evidence rejected.") from None
