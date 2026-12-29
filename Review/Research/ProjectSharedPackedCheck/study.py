"""One previously scored K32/V64 project. Only step may launch an isolated process."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PINS = {
    "ProjectSharedReceiverCheck/study.py":"742417d2fd427defd417b4ac82481767c925abe52a753b95a22b57745e435330",
    "ProjectFastK32Check/fast.py":"0a5942c3c928fbad2e3085bc9cfca87bd26ef87cfb5e7ac2d8728fa53b2c156d",
    "ProjectSharedPacked/verify.py":"a267b98a08b7b4d40e2467ecca465ea90550f27875de37ed60e01c05dbe1e46d",
    "ProjectSharedPackedCheck/timing.py":"0ad21cdd14c2a87d5e5e3f4069f71190699b99acf7f094ae88c9b5681e27f04d",
}
GENERATOR = "739ff3e0c55305db0cab249b6bccfb79e3342dd32874a36a9a851f60daf40851"
FAST_STAGE = "ef211da71b490b0f26e3e89410e8a28bcd00e2baa56d670b05d479ceaf718976"
SCREEN = ("da3677a94585ccdd188c5159dc19643c110428b5cbf3a977a5e3f9b270449d10",
          "ed4ac870c7ed7b1753d124b7f8c05eb6dbac3fe9561593b44a933926e150421b")


def helper(name, pin):
    path = HERE.parent/name
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("different study helper")
    return runpy.run_path(str(path))


R,F,V,M = (helper(k,v) for k,v in PINS.items())
K,N,A,B,T,S,H,P,ROOT = (R[k] for k in "K N A B T S H P ROOT".split())
check,read,encode,digest,bind,marker = (R[k] for k in "check read encode digest bind marker".split())
ORDER,ARMS = M["ORDER"],M["ARMS"]
COMMANDS = [R["COMMANDS"][j] for j,_ in ORDER]
CONTROLS = 6
ERR = "projection route or receipt mismatch"
ERRORS = dict(R["ERRORS"], **{ERR:ERR,"duplicate cancellation callbacks":"duplicate cancellation callbacks"})


def fast_gate(plan, result, controls):
    check(result["complete"] and not result["partial"] and not result["failures"]
          and result["attempts"]==result["processes"]==result["checked_processes"]==len(result["rows"])==16
          and result["matched_active_pairs"]==result["audit_pairs"]==result["timed_pairs"]==4
          and result["matched_through_stop_pairs"]==8 and result["matched_ids"]==result["compared_ids"]==1024
          and plan["stage"]==FAST_STAGE and plan["m5_parent"]==F["c"]["M5"],
          "complete audited FastK32 parent required")
    for i,(row,job) in enumerate(zip(result["rows"],plan["jobs"],strict=True)):
        name = row["case"]
        check(row["index"]==job["index"]==i and (name,row["arm"],row["audit"])==F["ORDER"][i]
              and name==job["name"] and row["matched_anchor"] and row["matching_ids"]==64
              and row["matched_through_stop"] and not row["failures"],"incomplete fast comparison")
        if name in (A,B):
            ref = controls[name]
            check(row["strict"] and row["visible"] and not row["foreign_marker"] and row["correct"]==4
                  and row["stop_id"]==ref["ids"][-1] and row["visible_ids"]+1==len(ref["ids"])
                  and row["through_stop_sha256"]==F["c"]["stamp"](ref["ids"])
                  and job["prompt_file_sha256"]==ref["prompt_sha256"],"wrong prior agent quality or stream")


def fast_parent(tokenizer, screen, fast, controls, receiver):
    root,pin,stamp = fast
    root = Path(root)
    check(tuple(screen[1:])==SCREEN and H["receipt"](pin) and H["receipt"](stamp),"K32-02 required")
    study = F["Study"](Path(tokenizer),screen)
    plan = study.registered(root,pin)
    report = study.replay(root,pin,evidence=stamp)
    fast_gate(plan,report,controls)
    check(plan["checkpoint"]==receiver["checkpoint_sha256"] and plan["inputs"]==receiver["inputs_sha256"]
          and plan["host"]==receiver["device"],"different FastK32 inputs")
    # Rebind the end clock and sample signatures to the same full evidence seal.
    files, samples = {}, []
    for path in root.iterdir():
        raw = read(root,path.name)
        files[path.name] = digest(raw)
        if path.name.endswith(".trace.json"):
            trace = F["lib"]["parse"](raw)
            samples.append(digest(encode(trace["samples"])))
            if path.name=="15.trace.json":
                end = trace["spawn_ns"]+round(trace["wall_s"]*1e9)
    check(len(samples)==16 and digest(encode(files))==stamp,"changed FastK32 receipt")
    return dict(pin=pin,stamp=stamp,stage=plan["stage"],binary=plan["binary"],screen=report["prior"],
                ended_ns=end,samples=sorted(samples))


def callbacks(r):
    return [digest(encode(e["token_times_ns"])) for e in r["events"]]


def parents(ctx,tokenizer,screen,fast,shared,receiver):
    root,pin,stamp = receiver
    parent = R["Study"](ctx,shared)
    p,rows,_,_,r = parent.collect(Path(root),pin,ctx)
    check(H["receipt"](stamp) and stamp==r["stamp"] and r["complete"] and not r["failures"]
          and r["controls_verified"] and r["contract_verified"] and r["receiver_a_verified"]
          and r["stage_sha256"]==R["STAGE"] and len(rows)==5 and r["cache_audits"]==9
          and r["predictions"]==189 and r["matched_predictions"]==126 and r["matched_active_caches"]==6
          and r["cancelled_prefix_ids"]==8,"complete receiver archive required")
    shared_link = parent.link
    controls = shared_link["controls"]
    old = fast_parent(tokenizer,screen,fast,controls,p)
    samples = shared_link["samples"]+old["samples"]+[digest(encode(row["trace"]["samples"])) for row in rows]
    signatures = shared_link["callbacks"]+[h for row in rows for h in callbacks(row)]
    # Count one cancellation stream per process, not all replicas of its transaction.
    tx0 = ctx[0]["parse"](read(Path(shared[0]),"08.json"))["events"][0]["contract"]
    txs = [tx0]+[row["events"][0]["contract"] for row in rows[3:]]
    signatures.extend(digest(encode(tx["token_times_ns"])) for tx in txs)
    return dict(pin=pin,stamp=stamp,binary=p["binary_sha256"],stage=R["STAGE"],controls=controls,
                shared={k:shared_link[k] for k in ("pin","stamp","binary","stage")},
                fast={k:v for k,v in old.items() if k!="samples"},ended_ns=max(rows[-1]["ended_ns"],old["ended_ns"]),
                samples=samples,callbacks=signatures)


def registration(ctx,link,binary):
    check(binary not in (link["shared"]["binary"],link["fast"]["binary"],link["fast"]["screen"]["executable"]),
          "new probe binary required")
    p = R["registration"](ctx,link,binary)
    check(p["commands"]==R["COMMANDS"] and p["profile_label"]==V["PROFILE"],"receiver mode drift")
    return dict(p,profile="sharedpacked",commands=COMMANDS,order=[list(x) for x in ORDER],
                packed_execution=V["expected"](0,"packed")["execution"],switch="OS_SHARED_PACKED",
                helpers=PINS,stage=V["STAGE"],generator=GENERATOR,parent_checker=PINS["ProjectSharedReceiverCheck/study.py"],
                collector=digest(read(HERE,"study.py")),ack_required=True,rules=M["RULES"])


def service(ctx,p,cmd,*args):
    # Native commands re-use the five original receiver labels in both arms.
    # Only identity() needs this canonical command table. Events stay intact.
    return R["service"](ctx,dict(p,commands=R["COMMANDS"]),cmd,*args)


audit_process = bind(K["process"],service=service)


def analyze(ctx,p,pin,rows):
    check(len(rows)<=len(ORDER),"extra launches")
    data = S["cases"](ctx,N)
    prior = p["parent"]["ended_ns"]
    seen,recorded = set(p["parent"]["samples"]),set(p["parent"]["callbacks"])
    refs,owners = {arm:{} for arm in ARMS},{}
    runs = []
    for i,raw in enumerate(rows):
        j,arm = ORDER[i]
        row = dict(raw)
        projection = row.pop("projection")
        stderr = b"M5_SHARED_PACKED "+encode(projection)
        check(digest(stderr)==row.pop("stderr_sha256"),ERR)
        item = audit_process(ctx,p,pin,i,row,prior,seen,refs[arm],owners,data)
        try:
            route = V["check_route"](stderr,j,arm,row["events"])
        except (ValueError,TypeError,KeyError):
            raise ValueError(ERR) from None
        check(route["retained_bytes"]==item["retained"] and route["max_required_bytes"]==item["required"]
              and route["reserve_bytes"]==p["reserve"],ERR)
        for signature in callbacks(row):
            check(signature not in recorded,"duplicate callback clock sequence")
            recorded.add(signature)
        tx = row["events"][0]["contract"]
        if tx:
            signature = digest(encode(tx["token_times_ns"]))
            check(signature not in recorded,"duplicate cancellation callbacks")
            recorded.add(signature)
        prior = row["ended_ns"]
        times = [0.]+[x["seconds"] for x in row["trace"]["samples"]]+[row["ack_ns"]*1e-9]
        gap = max(b-a for a,b in zip(times,times[1:]))
        reasons = []
        if not item["sampled_below_12_gib"]:
            reasons.append("sampled residency reached 12 GiB")
        if item["missed_polls"]:
            reasons.append("missed memory polls")
        if gap>p["max_gap_s"]:
            reasons.append("memory poll gap over 1.5 s")
        item.update(index=i,case_index=j,arm=arm,stage="control" if i<CONTROLS else "loaded",
                    **{k:row[k] for k in ("started_ns","ended_ns","elapsed_ns","ack_ns")},
                    projection=projection,max_gap_s=gap,failures=reasons,clocks=M["intervals"](row["events"]))
        check(not reasons or i==len(rows)-1,"continued after resource failure")
        runs.append(item)
    return runs


def attest(ctx,args):
    g = helper("ProjectSharedPacked/stage.py",GENERATOR)
    check(args.binary.name=="project-probe" and args.binary.resolve(strict=True)==args.binary,
          "dedicated executable required")
    receipt = g["check"](args.native,args.pbench,args.binary.parent)
    check(digest(encode(receipt))==V["STAGE"] and receipt["parent_stage"]==R["STAGE"]
          and receipt["execution"]==K["PROFILE"] and receipt["commands"]==R["COMMANDS"]
          and receipt["packed_execution"]==V["expected"](0,"packed")["execution"],"different stage")
    P["sources"](ROOT,P["LIVE"],P["HOST"])
    return P["inspect"](ctx,args)


def capture(ctx,args,p):
    j,arm = ORDER[args.index]
    def launch(cmd,**kw):
        check(cmd[2:]==[str(N),*R["COMMANDS"][j]] and "OS_SHARED_PACKED" not in kw["env"],ERR)
        kw["env"]["OS_SHARED_PACKED"] = "1" if arm=="packed" else "0"
        return K["launch"](cmd,**kw)
    base = bind(K["C"]["capture"],subprocess=SimpleNamespace(PIPE=K["subprocess"].PIPE,Popen=launch))
    row = base(ctx,args,p)
    raw = read(args.root,f"{args.index:02}.stderr")
    try:
        receipt = V["check_marker"](raw,j,arm)
    except ValueError:
        raise ValueError(ERR) from None
    return dict(row,projection=receipt,stderr_sha256=digest(raw))


class Study:
    def __init__(self,ctx,tokenizer,screen,fast,shared,receiver):
        self.ctx = ctx
        self.link = parents(ctx,tokenizer,screen,fast,shared,receiver)

    def collect(self,root,pin,ctx):
        root = Path(root)
        check(H["receipt"](pin) and root.is_dir() and not root.is_symlink(),"registration required")
        parse = ctx[0]["parse"]
        raw = read(root,"plan.json",pin)
        p = registration(ctx,self.link,parse(raw)["binary_sha256"])
        check(raw==encode(p),"different study registration")
        files,rows,bad,previous = {"plan.json":pin},[],None,pin
        names = {x.name for x in root.iterdir()}
        def load(name):
            raw = read(root,name)
            obj = parse(raw)
            check(encode(obj)==raw,"noncanonical evidence")
            files[name] = digest(raw)
            return obj
        for i in range(len(ORDER)):
            opened,ok,failed = (f"{i:02}."+suffix for suffix in ("started","json","failure.json"))
            if opened not in names:
                break
            link = marker(p,pin,i,previous)
            check(encode(load(opened))==encode(link),"changed start or launch order")
            if ok not in names:
                bad = dict(reason="interrupted")
                if failed in names:
                    payload = load(failed)
                    bad = payload["failure"]
                    check(encode(payload)==encode(dict(link,failure=bad)),"failed launch binding")
                    if set(bad)=={"reason"}:
                        check(bad["reason"] in K["REASONS"]|set(ERRORS.values()),"unregistered reason")
                    else:
                        try:
                            R["identity"](p,i,bad["case"],bad["ids"],bad["cache_sha256"])
                        except R["Drift"] as exc:
                            check(encode(exc.diagnostic)==encode(bad),"changed failure evidence")
                        else:
                            raise ValueError("unsubstantiated failure")
                break
            rows.append(load(ok))
            previous = files[ok]
        check(set(files)==names,"extra or omitted files")
        runs = analyze(ctx,p,pin,rows)
        failures = [dict(index=r["index"],reason=x) for r in runs for x in r["failures"]]
        if bad:
            check(not failures,"attempt after resource failure")
            failures.append(dict(index=len(rows),**bad))
        complete = len(rows)==len(ORDER) and not failures
        controls = len(rows)>=CONTROLS and not any(x["index"]<CONTROLS for x in failures)
        total = sum(x["completed_ids"] for x in runs)
        cancelled = sum(x["cancelled_prefix_ids"] for x in runs)
        report = dict(pin=pin,stamp=digest(encode(files)),profile=p["profile"],n=N,
                      parent={k:self.link[k] for k in ("pin","stamp","fast","shared")},
                      stage_sha256=V["STAGE"],prefix_sha256=p["prefix_sha256"],
                      complete=complete,contract_verified=complete,controls_verified=controls,
                      receiver_a_verified=complete,verified=len(rows),failures=failures,
                      pending=list(range(len(rows)+int(bool(bad)),len(ORDER))),runs=runs,
                      predictions=total,cancelled_prefix_ids=cancelled,total_delivered_ids=total+cancelled,
                      cache_audits=sum(x["count"] for x in runs),
                      matched_predictions=sum(x["completed_ids"] for x in runs[CONTROLS:]),
                      matched_active_caches=sum(x["count"] for x in runs[CONTROLS:]),
                      comparison=M["compare"](runs,complete),timing_eligible=False,release_qualified=False)
        return p,rows,files,previous,report

    def step(self,args):
        check(type(args.index) is int and 0<=args.index<len(ORDER),"unknown index")
        run = bind(K["step"],collect=self.collect,attest=attest,capture=capture,analyze=analyze,ERRORS=ERRORS)
        return run(self.ctx,args)

    def seal(self,root,pin,out):
        return bind(K["seal"],collect=self.collect)(self.ctx,root,pin,out)


def replay(folder,pin,stamp,tokenizer,screen,fast,shared,receiver):
    ctx = S["context"](ROOT,Path(tokenizer))
    result = Study(ctx,tokenizer,screen,fast,shared,receiver).collect(folder,pin,ctx)[-1]
    check(H["receipt"](stamp) and result["stamp"]==stamp and
          (result["complete"] or result["failures"]),"wrong seal or clean partial")
    return result


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("init","step","partial","seal","replay"))
    cli.add_argument("root",type=Path)
    cli.add_argument("--tokenizer",type=Path,required=True)
    for name in ("screen","fast","shared","receiver"):
        cli.add_argument("--"+name,nargs=3,required=True,metavar=("DIR","PIN","STAMP"))
    cli.add_argument("--binary",type=Path)
    cli.add_argument("--native",type=Path,default=ROOT.parent/"project-combined")
    cli.add_argument("--pbench",type=Path)
    cli.add_argument("--fixtures",type=Path)
    cli.add_argument("--model",type=Path)
    cli.add_argument("--index",type=int,choices=range(len(ORDER)))
    cli.add_argument("--pin")
    cli.add_argument("--stamp")
    cli.add_argument("--out",type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    links = (args.screen,args.fast,args.shared,args.receiver)
    if args.action=="replay":
        report = replay(args.root,args.pin,args.stamp,args.tokenizer,*links)
    else:
        ctx = S["context"](ROOT,args.tokenizer)
        study = Study(ctx,args.tokenizer,*links)
        if args.action in ("init","step"):
            check(os.getenv("OS_REQUIRE_POWER")==os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1"
                  and args.model and args.binary and args.fixtures and args.pbench and
                  shutil.disk_usage(args.root.parent).free>10<<30,"exclusive AC queue and explicit inputs required")
            if args.action=="init":
                raw = encode(registration(ctx,study.link,attest(ctx,args)))
                args.root.mkdir(mode=0o700,parents=True,exist_ok=False)
                K["write"](args.root/"plan.json",raw)
                print(digest(raw))
                return
            for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
                signal.signal(sig,K["interrupted"])
            report = study.step(args)
        elif args.action=="seal":
            check(args.out is not None,"new archive directory required")
            report = study.seal(args.root,args.pin,args.out)
        else:
            report = study.collect(args.root,args.pin,ctx)[-1]
    print(json.dumps(report,sort_keys=True,indent=2,allow_nan=False))
    if args.action=="step" and report["failures"]:
        raise SystemExit(1)


if __name__=="__main__":
    try:
        main()
    except (OSError,KeyError,ValueError,TypeError,IndexError):
        raise SystemExit("Packed project parent, registration or evidence rejected.") from None
