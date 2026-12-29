"""One supervised dual-writer comparison on two existing synthetic 8K prompts."""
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
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
HOST="597e634cf41241e5f7c40e6328ae42c24103bd67b846e1ac099c48e4a44ef518"
STAGE="1ce215988c6b8dbecf8de61e8d69b541f70ea12395019d71e4d9b43af9624ffb"
COLLECTOR="15fe6026fdee12331564245fe2895b6d01025156944ce0945ca8195641c08d5b"
VERIFY="33ea6d67b078a31acaa7bda46ccf5e52f86d826b3f488a3fe060635cb49611f5"
FLAGS=("OS_CORE_QUEUE","OS_REQUIRE_POWER","OS_LOCAL_M5_QUEUE")


def load(path,pin):
    if path.resolve(strict=True)!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("unrecognized source")
    return runpy.run_path(str(path))


T=load(HERE.parent/"ProjectTransferCancelCheck/study.py",COLLECTOR)
A=load(HERE.parent/"ProjectPairedCustody/stage.py",HOST)
V=load(HERE/"verify.py",VERIFY)
C,S,P,H,R,read,check,encode,digest,persist,bind=(T[k] for k in
    ("C","S","P","H","R","read","check","encode","digest","persist","bind"))
same=V["same"]
CMD=V["commands"]()
REASONS={"preflight","interrupted","capture","attestation","schema","state","clocks","resources",
         "swap-out","change in swap counter","power or device","incomplete poll","sampling gap",
         "missing final sample of live reader","missing retained reader measurement",
         "missing or oversized host response","failed process or unexpected output",
         "experiment time limit","unexpected stderr","process high water","changed input",
         "slot, input, output or active length","control, replacement or rejected state",
         "active bytes differ from serial","identity, cancellation, custody or bytes",
         "callback or command order","repeated trace","unrecognized output","unexpected exit",
         "native drain quarantined"}


def launch(cmd,**kwargs):
    kwargs["env"].update(OS_PAIRED_HOST="1",OS_REQUIRE_POWER="1")
    return subprocess.Popen(cmd,**kwargs)


def receive_checked(child,trace,start,guard,swaps):
    """An abort of the writer cleanup has a reserved, non-retryable status."""
    try:
        return R["receive"](child,trace,start,guard,swaps)
    except ValueError as exc:
        if str(exc)=="missing or oversized host response":
            try:
                status=child.wait(timeout=.2)
            except subprocess.TimeoutExpired:
                status=None
            if status==78:
                raise ValueError("native drain quarantined") from None
        raise


def capture(ctx,args,p):
    # Use the pinned parent's power, swap, observation cadence, and held-reader handshake.
    # Propagate an observed cap breach before issuing subsequent work.
    def receive(child,trace,start,driver,swaps):
        def observe(pid,origin):
            sample=driver.observe(pid,origin)
            check(driver.estimate(sample)["estimated_resident_bytes"]<V["PROCESS_LIMIT"],"resources")
            return sample
        class Limit(RuntimeError):
            pass
        def guarded(pid,origin):
            try:
                return observe(pid,origin)
            except ValueError as exc:
                if str(exc)=="resources":
                    raise Limit("resources") from None
                raise
        guard=SimpleNamespace(system_swaps=driver.system_swaps,observe=guarded)
        return receive_checked(child,trace,start,guard,swaps)
    proxy=SimpleNamespace(Popen=launch,PIPE=subprocess.PIPE)
    return bind(C["study"]["capture"],receive=receive,relative=C["relative"],subprocess=proxy)(ctx,args,p)


def isolated(args):
    check(all(os.environ.get(k)=="1" for k in FLAGS) and not os.environ.get("OS_RESEARCH_ARCHIVE")
          and shutil.disk_usage(args.slot).free>10<<30,"preflight")


def attest(ctx,args):
    isolated(args)
    generated=A["build_receipt"](ROOT,args.slot,args.xcode)
    P["sources"](ROOT,P["LIVE"],P["HOST"])
    identity=P["inspect"](ctx,args)
    check(generated["binary"]==identity and generated["stage_sha256"]==STAGE
          and args.binary.resolve(strict=True)==args.binary==args.slot/A["BIN"],"changed input")
    return generated


def observation(classic,p,pin,i,x,first,prior,seen):
    check(type(x) is dict and set(x)==T["L"]["BRANCH_FIELDS"]-{"arm","marker"} and
          type(x["events"]) is list and len(x["events"])==1 and type(x["trace"]) is dict and
          set(x["trace"])==H["TRACE"],"schema")
    same([x["pin"],x["index"]],[pin,i],"unrecognized output")
    e=x["events"][0]
    row=V["review"](i,e,first)
    start,end,elapsed,ack=(x[k] for k in ("started_ns","ended_ns","elapsed_ns","ack_ns"))
    check(all(type(x[k]) is int for k in ("started_ns","ended_ns","elapsed_ns","ack_ns","swap_before","swap_after"))
          and prior<start<end and e["end_ns"]<ack<elapsed<=640_000_000_000,"clocks")
    check(x["swap_before"]==x["swap_after"]>=0,"swap-out")
    trace=x["trace"]
    classic["fields"](trace,"power or device",power_start="AC Power",power_end="AC Power",
                      elapsed_s=elapsed*1e-9,wall_s=(end-start)*1e-9,swapouts=0)
    proc=classic["process"](trace,CMD[i],p["binary_sha256"],e["end_ns"]*1e-9)
    check(proc["samples"] and not proc["missed_polls"] and proc["sampled_below_12_gib"],"incomplete poll")
    R["check_held"](trace,e["end_ns"],ack)
    seconds=[t["seconds"] for t in trace["samples"]]
    gap=max(y-x for x,y in zip([0.]+seconds,seconds+[ack*1e-9]))
    check(gap<=1.5 and any(e["start_ns"]*1e-9<v<e["begin_ns"]*1e-9 for v in seconds),"sampling gap")
    for z in [trace["samples"]]+[b[k] for b in e["branches"] for k in ("control_ns","callback_ns")]:
        h=digest(encode(z))
        check(h not in seen,"repeated trace")
        seen.add(h)
    return dict(row,process=proc,largest_gap_s=gap,
                step_samples=sum(e["begin_ns"]*1e-9<=v<=e["end_ns"]*1e-9 for v in seconds),
                start_ns=start,finish_ns=end,ack_ns=ack,elapsed_ns=elapsed)


class Trial:
    def __init__(self,ctx):
        self.ctx=ctx
        self.reg=ctx[0]
        self.parse=ctx[0]["parse"]
        check(CMD==A["commands"](),"host schedule")
        # Rebuild the same manifest, then cross-check two historic baselines by their file hashes.
        cases=S["cases"](ctx,V["N"])
        for label,pin,_ in V["anchors"]():
            check(digest(ctx[3][cases[label]["path"]])==pin,"parent identity")
        check(digest(ctx[3]["manifest.json"])==V["MANIFEST"],"original fixture")

    def plan(self,build):
        check(build["stage_sha256"]==STAGE,"stage")
        A["validate_build"](build,stage_record())
        binary=build["binary"]
        auth=self.reg["registration"](binary)
        check(auth["checkpoint_sha256"]==V["MODEL"] and auth["execution"]==V["PROFILE"]
              and auth["manifest_sha256"]==V["MANIFEST"],"unrecognized lease")
        return dict(schema=1,profile="independent-writers-22-23",n=V["N"],commands=CMD,device=self.reg["classic"]["HOST"],
                    binary_sha256=binary,build=build,lease=auth,source=HOST,collector=COLLECTOR,
                    verifier=VERIFY,runner=digest(read(HERE,"study.py")),registry=V["REGISTRY"],combined=V["COMBINED"],
                    targets=[dict(slot=i,case=k,prompt_sha256=h,ids=list(ids)) for i,(k,h,ids) in enumerate(V["anchors"]())],
                    held_reader_ack=True,max_gap_s=1.5,per_process_seconds=640,exclusive_bytes=V["PROCESS_LIMIT"],
                    maximum_kv_bytes=V["KV_LIMIT"],budget=V["budget"](),no_reuse_claim=True,
                    timing_eligible=False,answer_quality_scored=False,dispatch=False,release=False)

    def inspect(self,root,pin):
        check(root.resolve(strict=True)==root and root.is_dir() and H["receipt"](pin),"unsafe root")
        files={}
        def take(name):
            raw=read(root,name)
            v=self.parse(raw)
            check(raw==encode(v),"noncanonical receipt")
            files[name]=digest(raw)
            return v
        p=take("plan.json")
        check(files["plan.json"]==pin and encode(p)==encode(self.plan(p["build"])),"plan")
        names={f.name for f in root.iterdir()}
        prior=0
        chain=pin
        seen=set()
        rows=[]
        failures=[]
        for i,cmd in enumerate(CMD):
            start=f"{i:02}.started"
            if start not in names:
                break
            wanted=dict(index=i,pin=pin,previous=chain,command=cmd)
            same(take(start),wanted,"attempt order")
            name=f"{i:02}.json"
            if name not in names:
                failed=f"{i:02}.failure.json"
                reason="interrupted"
                if failed in names:
                    record=take(failed)
                    reason=record["reason"]
                    check(reason in REASONS,"failure class")
                    same(record,dict(wanted,reason=reason),"unbound failure")
                failures.append(dict(index=i,reason=reason))
                break
            row=observation(self.reg["classic"],p,pin,i,take(name),rows[0] if rows else None,prior,seen)
            rows.append(row)
            prior=row["finish_ns"]
            chain=files[name]
        check(set(files)==names,"extra or missing evidence")
        count=len(rows)+len(failures)
        complete=len(rows)==len(CMD) and not failures
        if complete:
            check(sum(x["callbacks"] for x in rows)==452 and
                  sum(x["command_count"] for x in rows)==10,"coverage")
        report=dict(pin=pin,stamp=digest(encode(files)),attempted=count,verified=len(rows),
                    complete=complete,failures=failures,pending=list(range(count,len(CMD))),
                    matched_control_ids=len(rows)*44,matched_replacement_ids=sum(x["callbacks"] for x in rows),
                    sampled_peak_bytes=max((x["process"]["sampled_peak_bytes"] for x in rows),default=None),
                    max_lifetime_bytes=max((max(x[k] for k in V["PEAKS"][1:]) for x in rows),default=None),
                    runs=rows,timing_eligible=False,answer_quality_scored=False,dispatch=False,release=False)
        return p,files,chain,report

    def step(self,a):
        p,_,prev,before=self.inspect(a.root,a.pin)
        i=a.index
        check(0<=i<len(CMD) and i==before["verified"] and not before["failures"],"spent or out of order")
        marker=dict(index=i,pin=a.pin,previous=prev,command=CMD[i])
        persist(a.root/f"{i:02}.started",encode(marker))
        reason="preflight"
        try:
            same(attest(self.ctx,a),p["build"],"changed input")
            reason="capture"
            with TemporaryDirectory(prefix="paired-step-") as temp:
                child=Namespace(**dict(vars(a),root=Path(temp)))
                row=capture(self.ctx,child,p)
                check((child.root/f"{i:02}.stderr").stat().st_size==0,"unexpected stderr")
            reason="attestation"
            same(attest(self.ctx,a),p["build"],"changed input")
            reason="state"
            with TemporaryDirectory(dir=a.root.parent) as temp:
                test=Path(temp)
                for path in a.root.iterdir():
                    persist(test/path.name,read(a.root,path.name))
                persist(test/f"{i:02}.json",encode(row))
                check(self.inspect(test,a.pin)[-1]["verified"]==i+1,"stale result")
        except BaseException as exc:
            if isinstance(exc,(KeyboardInterrupt,SystemExit)):
                reason="interrupted"
            elif str(exc) in REASONS:
                reason=str(exc)
            persist(a.root/f"{i:02}.failure.json",encode(dict(marker,reason=reason)))
        else:
            persist(a.root/f"{i:02}.json",encode(row))
        return self.inspect(a.root,a.pin)[-1]

    def seal(self,a):
        _,files,_,report=self.inspect(a.root,a.pin)
        check(report["complete"] or report["failures"],"unfinished comparison")
        check(a.root not in a.out.resolve().parents and not a.out.exists() and not a.out.is_symlink(),"seal path")
        a.out.mkdir(mode=0o700)
        for k,v in files.items():
            persist(a.out/k,read(a.root,k,v))
        same(self.inspect(a.out,a.pin)[-1],report,"export divergence")
        return report


def stage_record():
    return json.loads(read(HERE,"stage-meta.json",STAGE))


def replay(folder,pin,stamp,tokenizer):
    d=Trial(S["context"](ROOT,Path(tokenizer))).inspect(folder,pin)[-1]
    check(H["receipt"](stamp) and d["stamp"]==stamp and (d["complete"] or d["failures"]),"incomplete evidence")
    return d


def stop(*_):
    raise KeyboardInterrupt()


def main():
    ap=ArgumentParser(description=__doc__)
    actions=ap.add_subparsers(dest="action",required=True)
    for mode in ("init","run","inspect","seal","replay"):
        p=actions.add_parser(mode)
        p.add_argument("root",type=Path)
        p.add_argument("--tokenizer",type=Path,required=True)
        if mode in ("init","run"):
            for name in ("model","fixtures","slot","xcode"):
                p.add_argument("--"+name,type=Path,required=True)
        if mode!="init":
            p.add_argument("--pin",required=True)
        if mode=="run":
            p.add_argument("--index",type=int,choices=range(len(CMD)),required=True)
        if mode=="replay":
            p.add_argument("--stamp",required=True)
        if mode=="seal":
            p.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    os.umask(0o077)
    a.root=a.root.absolute()
    if a.action=="replay":
        report=replay(a.root,a.pin,a.stamp,a.tokenizer)
    else:
        t=Trial(S["context"](ROOT,a.tokenizer))
        if a.action in ("init","run"):
            a.slot=a.slot.absolute()
            a.binary=a.slot/A["BIN"]
            check(a.model.resolve(strict=True)==a.tokenizer.resolve(strict=True).parent,"model directory")
        if a.action=="init":
            raw=encode(t.plan(attest(t.ctx,a)))
            a.root.mkdir(mode=0o700,parents=True)
            persist(a.root/"plan.json",raw)
            print(digest(raw))
            return
        if a.action=="run":
            for sig in (signal.SIGINT,signal.SIGHUP,signal.SIGTERM):
                signal.signal(sig,stop)
            report=t.step(a)
        elif a.action=="seal":
            a.out=a.out.absolute()
            report=t.seal(a)
        else:
            report=t.inspect(a.root,a.pin)[-1]
    print(encode(report).decode(),end="")
    if report["failures"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
