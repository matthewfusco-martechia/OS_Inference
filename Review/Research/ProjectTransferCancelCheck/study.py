"""One authenticated gap receipt per process, tested at two cancellation boundaries."""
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
EDGE = ROOT/"docs/prefill/project-cycle2/evidence/t-edge-32704-02/data"
PARENT = dict(pin="3f0b825985f5c41283cc6a4489289756e0e1c5fc8e5043a4ede246a1e696fbae",
              evidence="ed2edbcf3155aef195e466a9af66a411cf627de04cc1efc4af4a3457ac234162")
GENERATOR = "1ab9610d0a60842b3ab2d720d0e377eb28a80c7d7dfba2038aced3d67d82dbe3"
STAGE = "84f08e55a1175cd6f8c7388e45a81ac8713a774a24f9fbf0313c8fc8d19da492"
SOURCE = {
    "ProjectPathCheck/transition.py":"2df549060e0a600c63b0d24438fa27312097201d3e2e50069a4da7279dd0852c",
    "ProjectPathCheck/handoff.py":"006018c8d1228636c1c7926c1b567252ee105ac0c1c455cd0be6fd8f1d0c2c1e",
    "ProjectPathCheck/sender_study.py":"8faf3413f1c24b88fafc4662a537143a577f87979b912149299d0b0b29149649",
    "ProjectPathCheck/receipt.py":"781f6d85a3c1351adbfddcc00b3b45f0132c45dd4174c33335c80e8c78f5bb80",
    "ProjectLiveCheck/check_transition.py":"e46d9f5278aa87d85de0ed1ed8fdcd2b071a3104b6c05060fe2450db64dc03c8",
    "ProjectLiveCheck/check_handoff.py":"aafdca35a88724d1d23100e7f5412255cf8716cf97e54c9ebbb81578a8b6aa42",
    "ProjectLiveCheck/check_interactive.py":"abd578f87e541e91cf0fad9fc5b2def22e068b735a9ed4884bfa058d9da0576b",
    "ProjectLiveCheck/contract.py":"8f6b1bd0bff34bc34646a82c936b8f68e82df7bd4f278ba81ca5fe03b263d2bc",
    "ProjectLiveCheck/interactive.py":"ec9c52ac38a0dd391f8d6a0fe98817febddfdbc2306c68f3e23de30a7dee321d",
    "ProjectLiveCheck/windows.py":"5ecd9185b34dc2e80fcacf13aa3152123bd0e5c3eca3e13aecbfd3cde627023e",
    "ProjectCombinedCheck/study.py":"48b464c96063e429731c8d1158c402f9bd7f183ff5174d2d5a08300ffe00cb8d",
    "ProjectCombinedCheck/design.py":"36709506a92478426dd73fd4d3c3e444f8e18fca4ef56cee67b39be9563fc9bd",
    "ProjectCombinedCheck/audit.py":"c6793134b02d48e3377b7e8ed0cf9290a2734d0d47c1ed10e648cea10f47376c",
    "ProjectStopCheck/stop.py":"e52b1a9d0de6cc1e19d8bcff78389ee255665ea2a7fdcec05ae277009df7a9dd"}
for name,h in SOURCE.items():
    path = HERE.parent/name
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=h:
        raise ValueError("changed source dependency")

G = runpy.run_path(str(HERE.parent/"ProjectPathCheck/transition.py"))
L = G["L"]
C,S,P,H,R = (L[k] for k in ("C","S","P","H","R"))
check,read,encode,digest = (L[k] for k in ("check","read","encode","digest"))
W = runpy.run_path(str(HERE.parent/"ProjectLiveCheck/check_transition.py"))
I = W["I"]
keys,eq,order = (I[k] for k in ("keys","exact","timeline"))
N,CAP,WIDTH = 32704,30660,2044
FAULTS = ("success","cancel-gap","cancel-four")
CMD = [["transfer-cancel",f"transfer-{N}-{i:02}",f,"64"] for i,f in enumerate(FAULTS)]
PROOF = ("fault wait_start_ns joined_ns wait_limit_ms queued_ns cancel_ns transfer separate "
         "same_receipt queued_in_gap request_count direct_retries resolution idle published")


def parent(ctx,folder):
    pinned = L["Study"](ctx,G["Transition"])
    report = pinned.replay(folder,PARENT["evidence"])
    p = pinned.load(folder,PARENT["pin"])
    t = report["summary"]
    check(report["pin"]==PARENT["pin"] and t["eligible"] and t["advance"] and t["complete"]
          and t["processes"]==12 and t["late"]["new"]["transferred"]==4 and
          t["matched_active_states"]==36 and t["delivered_ids"]==672,"unqualified transfer parent")
    refs = I["references"](ROOT/"docs/prefill/project-cycle/evidence/stop-32704",N)
    eq(p["controls"],refs,"changed natural answers")
    eq([len(v["ids"]) for v in refs],[21,28,7],"changed stops")
    eq([p["scores"][k]["exact"] for k in S["NAMES"]],[False,True,True],"reference quality drift")
    check(not any(p["scores"]["agent_a"]["correct"].values()),"changed G64 miss")
    return p,P["records"](folder,ctx[0],12)


def bind(f,**overlay):
    return FunctionType(f.__code__,dict(f.__globals__,**overlay),f.__name__,f.__defaults__)


def agents(e,refs,pickup,success):
    a,b,c = e["agent_a"],e["agent_b"],e["chat"]
    def settled(n,cap,route,slot):
        retained,admit = I["ledger"](n,cap,route,slot)
        # The receiver keeps its private tail, but no cancelled slot 2.
        if slot==1 and not success:
            retained -= 512*I["ROW"]
        return retained,admit
    job = bind(I["check_job"],ledger=settled)
    final = {str(i):job(turn,i,refs[i],N,CAP,"agent_b") for i,turn in enumerate((a,b))}
    I["check_agent"](a,N,CAP,WIDTH,None)
    if pickup:
        W["check_first_pickup"](b,N,CAP,WIDTH,c,e["probe"]["transfer"])
    else:
        I["check_agent"](b,N,CAP,WIDTH,None)
    for j in (a,b):
        order(j["first_callback_ns"],j["visible_ns"],j["token_times_ns"][1])
    eq(e["opened_ns"],a["opened_ns"],"A open")
    order(e["clock_ns"],a["enqueued_ns"],b["enqueued_ns"],a["received_ns"])
    order(a["return_ns"],e["signal_ns"],b["received_ns"],b["return_ns"],e["end_ns"],e["audited_ns"])
    return final


def cancelled(c,ref,begin,cancel,submitted):
    keys(c,I["JOB"])
    expected = dict(slot=2,status="cancelled",prompt_sha256=ref["prompt_sha256"],limit=64,
                    enqueued_ns=submitted,active_tokens=None,cache_sha256=None,allocated_bytes=None,
                    reused=None,gate_ns=None)
    if begin:
        times,calls = c["token_times_ns"],c["callback_times_ns"]
        check(type(times) is list and type(calls) is list and len(times)==len(calls)==4,
              "cancel callback count")
        expected.update(ids=ref["ids"][:4],first_ns=times[0],last_ns=times[-1],first_callback_ns=calls[0],
                        admission=I["ledger"](N,CAP,"agent_b",2)[1])
        order(*times,strict=True)
        order(*calls,strict=True)
        order(c["received_ns"],c["begin_ns"],*(x for pair in zip(times,calls) for x in pair),
              cancel,c["end_ns"],c["return_ns"])
        order(calls[0],c["visible_ns"],times[1])
    else:
        expected.update(ids=[],token_times_ns=[],callback_times_ns=[],admission=None,
                        first_ns=None,last_ns=None,visible_ns=None,first_callback_ns=None,
                        begin_ns=None,return_ns=None)
    eq({k:c[k] for k in expected},expected,"cancelled foreground state")


def inspect(ctx,e,cmd,p):
    label,fault = cmd[1:3]
    success,pickup = fault=="success",fault!="cancel-gap"
    keys(e,I["FIELDS"]+" between probe")
    x = e["probe"]
    keys(x,PROOF)
    fixed = dict(schema=1,n=N,run=label,width=WIDTH,mode="decode",trigger="missed",value=64,
                 due_ns=None,owner_denied=True,disposition="served" if success else "cancelled",
                 route="agent_b" if pickup else "gap")
    eq({k:e[k] for k in fixed},fixed,"wrong transfer or trigger")
    required = dict(fault=fault,separate=True,queued_in_gap=True,same_receipt=True,
                    wait_limit_ms=5000,request_count=1,direct_retries=0,idle=True,
                    published=success,resolution="delivered" if success else "refused")
    eq({k:x[k] for k in required},required,"receipt identity or settlement")
    a,b,c = e["agent_a"],e["agent_b"],e["chat"]
    submitted,received = e["submit_ns"],e["received_ns"]
    eq([c["enqueued_ns"],c["received_ns"],c["end_ns"]],[submitted,received,e["outcome_ns"]],
       "replaced receipt clocks")
    # Both threads leave the missed ordinal signal. The producer may finish
    # before the reader calls wait, so there is no ordering of these starts.
    order(e["signal_ns"],submitted,received,e["reply_ns"],x["joined_ns"])
    order(e["signal_ns"],x["wait_start_ns"],x["joined_ns"],x["queued_ns"],b["received_ns"])
    check(x["joined_ns"]-x["wait_start_ns"]<=5_000_000_000,"producer wait")
    order(received,b["opened_ns"],strict=True)
    proof = x["transfer"]
    if pickup:
        keys(proof,"start_ns received_ns admitted_ns")
        eq([proof["start_ns"],proof["received_ns"]],[a["polls"][-1]["at_ns"],received],
           "unbound receipt")
    else:
        check(proof is None,"unexpected child after cancellation")
    eq(e["between"],proof if success else None,"unexpected committed transfer")
    refs = p["controls"]
    final = agents(e,refs,pickup,success)
    if success:
        check(x["cancel_ns"] is None,"unexpected cancellation")
        final["2"] = I["check_job"](c,2,refs[2],N,CAP,"agent_b")
        order(c["first_callback_ns"],c["visible_ns"],c["token_times_ns"][1])
        # Require all legacy route checks on the successful command.
        base = dict(e)
        del base["probe"]
        G["Transition"].verify(ctx,p,base,None,
                              ["interactive",label,"decode","64"],"new",e["audited_ns"])
    else:
        cancelled(c,refs[2],pickup,x["cancel_ns"],submitted)
        if not pickup:
            order(x["queued_ns"],x["cancel_ns"],c["end_ns"],b["received_ns"])
    eq(e["final"],final,"unexpected committed slots")
    check(type(e["peak_mlx_bytes"]) is int and 0<e["peak_mlx_bytes"]<=48<<30,"allocator peak")
    return dict(fault=fault,transferred=pickup,committed=success,chat_ids=len(c["ids"]),
                cancelled_ids=0 if success else len(c["ids"]),agent_ids=49,
                matched_active_states=len(final),retained=b["allocated_bytes"],
                agent_a_exact=False,agent_b_exact=True,prior_32k_a_miss=True,
                peak_mlx_bytes=e["peak_mlx_bytes"])


def launch(cmd,**kwargs):
    kwargs["env"].update(OS_REQUIRE_POWER="1",OS_PROJECT_HANDOFF="1")
    return subprocess.Popen(cmd,**kwargs)


# Keep the standard launch clock and the sender's final held-reader poll.
capture = bind(C["study"]["capture"],relative=C["relative"],receive=R["receive"],
               subprocess=SimpleNamespace(PIPE=subprocess.PIPE,Popen=launch))
REASONS = {"interrupted","preflight","capture failed","unverified process","changed inputs",
           "change in swap counter","power or device","missing retained reader measurement",
           "process sampling gap over 1.5 seconds","no loaded in-service sample",
           "missing final sample of live reader","missing or oversized host response",
           "failed process or unexpected output","unexpected stderr","experiment time limit",
           "receipt identity or settlement","wrong transfer or trigger","unexpected committed slots",
           "cancel callback count","cancelled foreground state","unbound receipt","producer wait",
           "replaced receipt clocks","unexpected committed transfer","unexpected child after cancellation",
           "control, admission or callback mismatch","wrong admission","out of order","swap-out"}


def persist(path,raw):
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(path.parent,os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def attest(ctx,args):
    path = HERE.parent/"ProjectTransferCancel/stage.py"
    read(HERE.parent,"ProjectTransferCancel/stage.py",GENERATOR)
    g = runpy.run_path(str(path))
    check(args.binary.name=="project-probe" and args.binary.resolve(strict=True)==args.binary and
          C["native"](args.native)==G["Transition"].source and g["commands"]()==CMD and
          digest(encode(g["check"](args.native,args.binary.parent)))==STAGE,
          "unregistered transfer source")
    P["sources"](ROOT,P["LIVE"],P["HOST"])
    return P["inspect"](ctx,args)


class Study:
    def __init__(self,ctx):
        self.ctx = ctx
        self.old,rows = parent(ctx,EDGE)
        self.after = rows[-1]["ended_ns"]
        self.samples = {digest(encode(r["trace"]["samples"])) for r in rows}
        self.callbacks = {digest(encode(r["events"][0][k]["callback_times_ns"]))
                          for r in rows for k in ("agent_a","agent_b","chat")}

    def plan(self,binary):
        check(H["receipt"](binary) and binary!=self.old["binary"] and
              all(H["receipt"](v) for v in (GENERATOR,STAGE)),"new registered host required")
        return dict(schema=1,n=N,profile="transfer-cancel",parent=PARENT,commands=CMD,
                    host=self.old["host"],checkpoint=self.old["checkpoint"],inputs=self.old["inputs"],
                    binary=binary,controls=self.old["controls"],scores=self.old["scores"],
                    collector=digest(read(HERE,"study.py")),sources=SOURCE,generator=GENERATOR,
                    stage=STAGE,revision=G["Transition"].revision,hold_until_ack=True,
                    wait_limit_ms=5000,max_gap_s=1.5,memory_limit_exclusive=12<<30,
                    timing_eligible=False,release_qualified=False)

    def analyze(self,p,pin,rows):
        seen,callbacks,prior = self.samples.copy(),self.callbacks.copy(),self.after
        runs = []
        classic = self.ctx[0]["classic"]
        for i,r in enumerate(rows):
            cmd = CMD[i]
            trace = r["trace"]
            check(set(r)==L["BRANCH_FIELDS"]-{"arm","marker"} and set(trace)==H["TRACE"],"process schema")
            eq([r["pin"],r["index"]],[pin,i],"wrong registration or sequence")
            check(type(r["events"]) is list and len(r["events"])==1,"missing or duplicate event")
            event = r["events"][0]
            item = inspect(self.ctx,event,cmd,p)
            start,end,elapsed,ack = (r[k] for k in ("started_ns","ended_ns","elapsed_ns","ack_ns"))
            order(prior,start,end,strict=True)
            order(event["audited_ns"],ack,elapsed,strict=True)
            check(elapsed<=640_000_000_000,"experiment time limit")
            check(type(r["swap_before"]) is type(r["swap_after"]) is int and
                  0<=r["swap_before"]==r["swap_after"],"swap-out")
            classic["fields"](trace,"clocks",power_start="AC Power",power_end="AC Power",swapouts=0,
                              elapsed_s=elapsed*1e-9,wall_s=(end-start)*1e-9)
            proc = classic["process"](trace,cmd,p["binary"],event["audited_ns"]*1e-9)
            sig = digest(encode(trace["samples"]))
            check(proc["samples"] and sig not in seen,"repeated or empty samples")
            seen.add(sig)
            for key in ("agent_a","agent_b","chat"):
                seq = event[key]["callback_times_ns"]
                sig = digest(encode(seq))
                check(not seq or sig not in callbacks,"repeated callbacks")
                callbacks.add(sig)
            R["check_held"](trace,event["audited_ns"],ack)
            proc.update(R["coverage"](trace,event,ack))
            bad = []
            if proc["missed_polls"]:
                bad.append("missed memory polls")
            if not proc["sampled_below_12_gib"]:
                bad.append("sampled residency reached 12 GiB")
            check(not bad or i==len(rows)-1,"continued after failed check")
            runs.append(dict(proc,**item,index=i,failures=bad,started_ns=start,ended_ns=end,
                             elapsed_ns=elapsed,ack_ns=ack))
            prior=end
        return runs

    def collect(self,root,pin):
        root = Path(root)
        check(H["receipt"](pin) and root.is_dir() and not root.is_symlink(),"registration required")
        files,rows,failures = {},[],[]
        def take(k):
            raw = read(root,k)
            obj = self.ctx[0]["parse"](raw)
            check(encode(obj)==raw,"noncanonical archive")
            files[k]=digest(raw)
            return obj
        p = take("plan.json")
        check(files["plan.json"]==pin and encode(p)==encode(self.plan(p["binary"])),"changed plan")
        names = {f.name for f in root.iterdir()}
        previous = pin
        for i,cmd in enumerate(CMD):
            start,record,failed = (f"{i:02}."+s for s in ("started","json","failure.json"))
            if start not in names:
                break
            link = dict(plan=pin,index=i,previous=previous,command=cmd)
            eq(take(start),link,"changed attempt")
            if record not in names:
                reason = "interrupted"
                if failed in names:
                    value = take(failed)
                    reason = value["reason"]
                    check(reason in REASONS,"unknown failure")
                    eq(value,dict(link,reason=reason),"wrong failure receipt")
                failures.append(dict(index=i,reason=reason))
                break
            rows.append(take(record))
            previous = files[record]
        check(set(files)==names,"missing or extra evidence")
        runs = self.analyze(p,pin,rows)
        if runs and runs[-1]["failures"]:
            check(not failures,"launch after resource hold")
            failures=[dict(index=len(rows)-1,reason=v) for v in runs[-1]["failures"]]
        complete = len(rows)==3 and not failures
        attempted = sum(name.endswith(".started") for name in names)
        reply = dict(pin=pin,stamp=digest(encode(files)),parent=PARENT,profile=p["profile"],n=N,
                     stage_sha256=STAGE,complete=complete,contract_verified=complete,
                     verified=len(rows),attempted=attempted,runs=runs,failures=failures,
                     pending=list(range(attempted,3)),
                     prior_32k_a_miss=True,scores=p["scores"],timing_eligible=False,release_qualified=False,
                     matched_agent_ids=sum(v["agent_ids"] for v in runs),
                     matched_active_states=sum(v["matched_active_states"] for v in runs),
                     committed_chat_ids=sum(v["chat_ids"] for v in runs if v["committed"]),
                     cancelled_prefix_ids=sum(v["cancelled_ids"] for v in runs),
                     total_delivered_ids=sum(v["agent_ids"]+v["chat_ids"] for v in runs))
        return p,rows,files,previous,reply

    def step(self,args):
        root,pin,i = args.root,args.pin,args.index
        p,rows,_,previous,report = self.collect(root,pin)
        check(type(i) is int and i==len(rows)<3 and not report["failures"],"wrong index or past failure")
        link = dict(plan=pin,index=i,previous=previous,command=CMD[i])
        persist(root/f"{i:02}.started",encode(link))
        reason = "preflight"
        try:
            check(attest(self.ctx,args)==p["binary"],"changed inputs")
            reason = "capture failed"
            with TemporaryDirectory(prefix="transfer-cancel-") as temp:
                private = Path(temp)
                row = capture(self.ctx,Namespace(**dict(vars(args),root=private)),
                              dict(p,device=p["host"],binary_sha256=p["binary"]))
                check(not (private/f"{i:02}.stderr").stat().st_size,"unexpected stderr")
            check(attest(self.ctx,args)==p["binary"],"changed inputs")
            reason = "unverified process"
            self.analyze(p,pin,rows+[row])
        except BaseException as exc:
            if isinstance(exc,(KeyboardInterrupt,SystemExit)):
                reason = "interrupted"
            elif str(exc) in REASONS:
                reason = str(exc)
            persist(root/f"{i:02}.failure.json",encode(dict(link,reason=reason)))
        else:
            persist(root/f"{i:02}.json",encode(row))
        return self.collect(root,pin)[-1]

    def seal(self,root,pin,out):
        _,_,files,_,result = self.collect(root,pin)
        check(result["complete"] or result["failures"],"partial clean group")
        check(root.resolve() not in out.resolve().parents,"export outside run")
        out.mkdir(mode=0o700,parents=True,exist_ok=False)
        for name,h in files.items():
            persist(out/name,read(root,name,h))
        eq(self.collect(out,pin)[-1],result,"failed export")
        return result


def replay(folder,pin,stamp,tokenizer):
    report = Study(S["context"](ROOT,Path(tokenizer))).collect(folder,pin)[-1]
    check(H["receipt"](stamp) and stamp==report["stamp"] and
          (report["complete"] or report["failures"]),"wrong evidence or clean prefix")
    return report


def interrupted(*_):
    raise KeyboardInterrupt()


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("init","step","partial","seal","replay"))
    cli.add_argument("root",type=Path)
    cli.add_argument("--tokenizer",type=Path,required=True)
    cli.add_argument("--native",type=Path,default=ROOT.parent/"project-safe-transition")
    for k in ("binary","fixtures","model","out"):
        cli.add_argument("--"+k,type=Path)
    cli.add_argument("--pin")
    cli.add_argument("--stamp")
    cli.add_argument("--index",type=int,choices=range(3))
    args=cli.parse_args()
    os.umask(0o077)
    if args.action=="replay":
        report=replay(args.root,args.pin,args.stamp,args.tokenizer)
    else:
        study=Study(S["context"](ROOT,args.tokenizer))
        if args.action in ("init","step"):
            check(all(os.getenv(k)=="1" for k in ("OS_REQUIRE_POWER","OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE"))
                  and args.model and args.binary and args.fixtures and shutil.disk_usage(args.root.parent).free>10<<30,
                  "exclusive AC queue and explicit assets required")
            if args.action=="init":
                raw=encode(study.plan(attest(study.ctx,args)))
                args.root.mkdir(mode=0o700,parents=True,exist_ok=False)
                persist(args.root/"plan.json",raw)
                print(digest(raw))
                return
            for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
                signal.signal(sig,interrupted)
            report=study.step(args)
        elif args.action=="seal":
            check(args.out is not None,"new output directory required")
            report=study.seal(args.root,args.pin,args.out)
        else:
            report=study.collect(args.root,args.pin)[-1]
    print(json.dumps(report,sort_keys=True,indent=2,allow_nan=False))
    if args.action=="step" and report["failures"]:
        raise SystemExit(1)


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,TypeError,KeyError,IndexError):
        raise SystemExit("Transfer cancellation registration or evidence rejected.") from None
