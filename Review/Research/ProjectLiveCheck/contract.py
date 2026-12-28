"""Pin, collect and independently replay one live two-agent cancellation contract."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
study = runpy.run_path(str(HERE.parent/"ProjectCombinedCheck/study.py"))
S,P,D,H = (study[k] for k in ("S","P","D","H"))
check,read,encode,digest = (S[k] for k in ("check","read","encode","digest"))
PHASES = [
    ("seed","served",64,"served",64), ("cancel_foreground","served",64,"cancelled",4),
    ("consumer_error","served",64,"failed",4), ("cancel_paused","cancelled",0,"served",64),
    ("revoke_background","denied",4,"served",64), ("revoke_before_publish","denied",8,"served",64),
    ("revoke_foreground","served",64,"denied",4), ("retry","served",64,"served",64),
    ("close","denied",0,"denied",4)]
DENIED = {4:[0],5:[1],6:[2],8:[0,1,2]}
CMD = ["live","live-agent-flow","contract"]
SLOTS = ("agent_a","agent_b","chat_short")
REV = "8bcc069b468e15c59a452e6889a238c87291b8bd"
DIGEST = "2aa71ba0640bd5b0f4d27789ef6597b0cb35aa4853491d32a4484a60f4412939"
VERIFIER = "5d738314cb4ab95e7ac079c3f126e088fe7c6ee8fb52127f7879007b633c2672"


def verify_external(events,refs):
    read(HERE,"check_live.py",VERIFIER)
    return runpy.run_path(str(HERE/"check_live.py"))["verify"](events,refs,CMD[1])


def native(repo):
    dirs = ("Research/ProjectSession","Sources/OscillaEngine","Apps/BaselineBench/Sources/OscillaSessionKit")
    paths = ["scripts/project/build.sh"]+[str(p.relative_to(repo)) for d in dirs for p in (repo/d).rglob("*")
            if p.is_file() and p.suffix in {".h",".hpp",".swift",".mm",".cpp",".metal"}]
    return digest(encode({p:digest(read(repo,p)) for p in paths}))


def plan(ctx,binary,src):
    check(H["receipt"](binary) and src==DIGEST,"missing identity")
    lease = ctx[0]["registration"](binary)
    return dict(schema=1, base=study["REV"], sources=src,revision=REV,secondary=VERIFIER,host=ctx[0]["classic"]["HOST"],
                binary=binary,checkpoint=lease["checkpoint_sha256"],inputs=lease["inputs_sha256"],
                original=study["anchors"](ctx,8192),command=CMD,phases=PHASES,
                driver=digest(read(HERE,"contract.py")),sampler=digest(read(HERE.parent/"ProjectCombinedCheck","study.py")),
                deadline_s=640,hold_until_ack=True, profile="live",cap_bytes=D["LIMIT"],resident_limit=12<<30,
                purpose="External ownership, cancellation and rejection under deterministic test rendezvous. "
                        "No service latency claims.")


def register(ctx,args):
    P["sources"](ROOT,P["LIVE"],P["HOST"])
    raw = encode(plan(ctx,P["inspect"](ctx,args),native(args.native)))
    args.root.mkdir(mode=0o700,parents=True)
    with (args.root/"plan.json").open("xb") as f:
        f.write(raw)
    return digest(raw)


def validate(ctx,root,pin):
    check(type(pin) is str and H["receipt"](pin),"explicit preregistration hash required")
    raw = read(root,"plan.json",pin)
    parsed = ctx[0]["parse"](raw)
    check(raw==encode(plan(ctx,parsed["binary"],parsed["sources"])),"unrecognized live plan")
    return parsed


def relative(row,origin,key=None):
    if isinstance(row,dict):
        return {k:relative(v,origin,k) for k,v in row.items()}
    if isinstance(row,list):
        return [relative(v,origin,key) for v in row]
    if row is not None and key and key.endswith("_ns"):
        check(type(row) is int and row>origin,"foreign clock")
        return row-origin
    return row


def capture(ctx,args,registered):
    check(os.getenv("OS_LOCAL_M5_QUEUE")==os.getenv("OS_CORE_QUEUE")=="1" and
          shutil.disk_usage(args.root).free>10<<30,"exclusive queue and free storage required")
    P["sources"](ROOT,P["LIVE"],P["HOST"])
    def attest():
        check(registered["sources"]==native(args.native),"native drift")
        check(P["inspect"](ctx,args)==registered["binary"],"executable or model drift")
    attest()
    driver = ctx[0]["chat"]["load_driver"]()
    env = {k:os.environ[k] for k in ("PATH","HOME","TMPDIR","LANG","OS_LOCAL_M5_QUEUE") if k in os.environ}
    env.update(OS_CORE_QUEUE="1",OSCILLA_MODEL_DIR=str(args.model.resolve()),HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",OS_PROJECT_COMBINED_ACK="1")
    cmd = [args.binary.resolve(),args.fixtures.resolve(),"8192",*CMD]
    trace = dict(command=CMD,binary_sha256=registered["binary"],power_start=driver.power(),
                 attempted=0,samples=[],missed=[])
    check(trace["power_start"]=="AC Power" and driver.platform()==registered["host"],"power or device")
    with (args.root/"started").open("xb") as f:
        f.write((args.pin+"\n").encode())
    swaps = driver.system_swaps()
    with (args.root/"private.stderr").open("xb") as stderr:
        wall = time.time_ns()
        start = time.monotonic_ns()
        with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr,
                              env=env,bufsize=0) as child:
            try:
                ack,raw = study["receive"](child,trace,start,driver,swaps)
            except BaseException:
                if child.poll() is None:
                    child.kill()
                raise
        elapsed = time.monotonic_ns()-start
        end = time.time_ns()
    trace["power_end"] = driver.power()
    final = driver.system_swaps()
    trace.update(elapsed_s=elapsed*1e-9,wall_s=(end-wall)*1e-9,swapouts=final-swaps,
                 sampled_peak_bytes=max((driver.estimate(x)["estimated_resident_bytes"]
                                         for x in trace["samples"]),default=0))
    meta = dict(trace=trace,started_ns=wall,ended_ns=end,elapsed_ns=elapsed,ack_ns=ack,
                swap_before=swaps,swap_after=final,pin=args.pin)
    with (args.root/"trace.json").open("xb") as f:
        f.write(encode(meta))
    with (args.root/"events.jsonl").open("xb") as f:
        for row in raw:
            f.write(encode(relative(ctx[0]["parse"](row),start)))
    attest()


def service(ctx,registered,events,ack):
    check(len(events)==len(PHASES),"missing transition")
    fields = ctx[0]["classic"]["fields"]
    witness = verify_external(events,[registered["original"]["forced-"+s] for s in SLOTS])
    after = {}
    prev,peak,count,commits,aborted,reuses = 0,0,0,0,0,0
    summary = []
    for i,(r,(phase,agent_s,agent_n,chat_s,chat_n)) in enumerate(zip(events,PHASES,strict=True)):
        fields(r,"phase",schema=1,run=CMD[1],sequence=i,phase=phase,owner_denied=True,
               before=after,denied_slots=DENIED.get(i,[]))
        check(prev<r["clock_ns"]<r["end_ns"]<=r["audited_ns"]<=ack,"transition order")
        prev = r["audited_ns"]
        check(type(r["peak_mlx_bytes"]) is int and peak<=r["peak_mlx_bytes"]<=48<<30,"memory clock")
        peak = r["peak_mlx_bytes"]
        check(all(x["external"] is True and r["clock_ns"]<=x["start_ns"]<=x["end_ns"]<=r["end_ns"]
                  for x in r["actions"]),"external observer")
        check([x["event"] for x in r["actions"][:2]]==["submit","full"],"missing backpressure check")
        updated = dict(after)
        for name,slot,status,n in (("chat",2,chat_s,chat_n),("agent",i%2,agent_s,agent_n)):
            x = r[name]
            ref = registered["original"]["forced-"+SLOTS[slot]]
            fields(x,"receipt",status=status,slot=slot,prompt_sha256=ref["prompt_sha256"],
                   ids=ref["ids"][:n],limit=8 if name=="agent" and i==5 else 64)
            check(r["clock_ns"]<=x["received_ns"]<=x["begin_ns"]<=x["end_ns"]<=x["return_ns"]<=r["end_ns"],
                  "event timing")
            check(len(x["token_times_ns"])==n,"ID timestamps")
            study["A"]["ordered"]([x["begin_ns"],*x["token_times_ns"],x["end_ns"]],"ID order")
            grant = x["admission"]
            check(grant["accepted"]==1 and grant["limit"]==D["LIMIT"] and
                  grant["required"]==grant["peak"]+(0 if slot==2 else D["RESERVE"])<=D["LIMIT"] and
                  grant["held"]+grant["extra"]==grant["peak"],"admission")
            check(grant["shared_rows"]==(0 if slot==2 else 6144),"wrong prefix length")
            check(grant["paused"]==(r["agent"]["admission"]["extra"] if slot==2 else 0),"pause ledger")
            count += n
            if status=="served":
                expected = {k:ref[k] for k in ("cache_sha256","active_tokens")}
                reused = 0 if slot==2 or i==0 else 6144
                fields(x,"committed",reused=reused,**expected)
                updated[str(slot)] = expected
                commits += 1
                reuses += reused
            else:
                fields(x,"abandoned",reused=None,allocated_bytes=None,active_tokens=None,cache_sha256=None)
                aborted += 1
        check(r["agent"]["begin_ns"]<=r["chat"]["begin_ns"]<=r["chat"]["return_ns"]<=r["resume_ns"]<=r["end_ns"],
              "foreground order")
        fields(r,"publication",after=updated)
        after = updated
        summary.append(dict(phase=phase,agent=agent_s,chat=chat_s,callbacks=agent_n+chat_n,
                            denied_slots=r["denied_slots"],private_slots=sorted(after)))
    fields(witness,"separate audit",status="verified",rows=len(PHASES),attempted_jobs=commits+aborted,
           delivered_ids=count,committed_slots=len(after),peak_mlx_bytes=peak)
    return dict(phases=summary,secondary=witness,matched_ids=count,exact_commits=commits,nonpublications=aborted,
                revoked_retries_denied=sum(map(len,DENIED.values())),reused_tokens=reuses,
                peak_mlx_bytes=peak,terminal_ns=prev)


def review(ctx,root,pin):
    p = validate(ctx,root,pin)
    raw = read(root,"events.jsonl")
    events = [ctx[0]["parse"](line) for line in raw.splitlines()]
    check(read(root,"started")== (pin+"\n").encode("ascii"),"registration at launch")
    check(raw==b"".join(encode(e) for e in events),"noncanonical records")
    meta = ctx[0]["parse"](read(root,"trace.json"))
    fields = ctx[0]["classic"]["fields"]
    fields(meta,"pin",pin=pin)
    elapsed,ack = meta["elapsed_ns"],meta["ack_ns"]
    check(0<ack<elapsed<=p["deadline_s"]*10**9 and meta["swap_before"]==meta["swap_after"],"timing or swap")
    trace = meta["trace"]
    fields(trace,"host",power_start="AC Power",power_end="AC Power",elapsed_s=elapsed*1e-9,
           wall_s=(meta["ended_ns"]-meta["started_ns"])*1e-9)
    result = service(ctx,p,events,ack)
    q = ctx[0]["classic"]["process"](trace,CMD,p["binary"],result["terminal_ns"]*1e-9)
    check(q["samples"]>0 and max(x["seconds"] for x in trace["samples"])<=ack*1e-9+1e-6,"missing sample")
    check(0 < trace["sampled_peak_bytes"]==q["sampled_peak_bytes"],"peak mismatch")
    return dict(result,process=q,signal_eligible=q["sampled_below_12_gib"] and q["missed_polls"]==0,
                pin=pin,events_sha256=digest(raw),trace_sha256=digest(read(root,"trace.json")))


def main():
    q = ArgumentParser(description=__doc__)
    q.add_argument("action",choices=("init","capture","replay"))
    q.add_argument("root",type=Path)
    q.add_argument("--tokenizer",type=Path,required=True)
    q.add_argument("--pin")
    q.add_argument("--stamp")
    q.add_argument("--fixtures",type=Path)
    q.add_argument("--native",type=Path,default=ROOT.parent/"project-live-submit")
    q.add_argument("--binary",type=Path)
    q.add_argument("--model",type=Path)
    args = q.parse_args()
    ctx = S["context"](ROOT,args.tokenizer)
    if args.action=="init":
        print(register(ctx,args))
        return
    if args.action=="capture":
        capture(ctx,args,validate(ctx,args.root,args.pin))
    report = review(ctx,args.root,args.pin)
    stamp = digest(encode(report))
    if args.action=="replay":
        check(args.stamp==stamp,"evidence digest")
    print(json.dumps(dict(report,stamp=stamp),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
