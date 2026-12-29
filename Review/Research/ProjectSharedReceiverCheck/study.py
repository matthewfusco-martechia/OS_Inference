"""Natural 32K receiving in both agent orders, gated by the full shared-K32 smoke."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import shutil
import signal

HERE = Path(__file__).resolve().parent
PARENT = "844b2867bda841152e26c4d4a8a67b8ee486b5ace47178c5852e5e0eaef425f9"
GENERATOR = "79abb2ffbbbfa0b838d33a3f2e2c0e6f420441fe3f1649ac88c5a826223fa1e3"
STAGE = "01db7d9cdaa3f29243a66cac0973d48a26e60f163683504e58665ab27892bc38"
source = HERE.parent/"ProjectSharedKeysCheck/study.py"
if source.resolve()!=source or sha256(source.read_bytes()).hexdigest()!=PARENT:
    raise ValueError("wrong parent checker")
K = runpy.run_path(str(source))
ROOT,N,ROW,A,B,T,D,S,P,H,Drift = (K[k] for k in "ROOT N ROW A B T D S P H Drift".split())
check,encode,read,digest,bind,marker = (K[k] for k in "check encode read digest bind marker".split())
BASE = K["C"]["A"]
NAMES = (A,B,T)
HIT = 30660
COMMANDS = [["combined",f"32704-receiver-{i:03}","natural",
             *(["0","0","alone"] if i<3 else ["1","1","contract"]),*cases]
            for i,cases in enumerate(((A,),(B,),(T,),(A,B,T),(B,A,T)))]


def parent(ctx,triple):
    folder,pin,stamp = triple
    plan,rows,_,_,report = K["collect"](Path(folder),pin,ctx)
    check(H["receipt"](stamp) and report["stamp"]==stamp and report["complete"] and
          report["contract_verified"] and report["controls_verified"] and not report["failures"] and
          len(rows)==14 and report["matched_active_caches"]==24 and report["matched_predictions"]==762
          and report["cancelled_prefix_ids"]==4,"complete verified parent required")
    refs = {name:{k:rows[i+3]["events"][0][k] for k in
                 ("prompt_sha256","ids","cache_sha256","active_tokens")} for i,name in enumerate(NAMES)}
    return dict(pin=pin,stamp=stamp,stage=plan["stage"],binary=plan["binary_sha256"],
                ended_ns=rows[-1]["ended_ns"],controls=refs,
                samples=[digest(encode(r["trace"]["samples"])) for r in rows],
                callbacks=[digest(encode(e["token_times_ns"])) for r in rows for e in r["events"]])


def registration(ctx,link,binary):
    check(H["receipt"](STAGE) and H["receipt"](GENERATOR) and H["receipt"](binary) and
          binary!=link["binary"],"receiver binary and source registration")
    data = S["cases"](ctx,N)
    ids = [ctx[0]["parse"](ctx[3][data[name]["path"]]) for name in NAMES]
    public = ids[0][:HIT]
    check(public==ids[1][:HIT] and ids[0][HIT:]!=ids[1][HIT:] and
          all(data[name]["width"]==2044 and data[name]["project_tokens"]==HIT and
              data[name]["project"]=="orchard" for name in (A,B)) and
          data[T]["project_tokens"]==0 and data[T]["project"]=="willow","authorized rows changed")
    for name,x in zip(NAMES,ids,strict=True):
        check(digest(encode(x))==data[name]["sha256"]==link["controls"][name]["prompt_sha256"],
              "different synthetic request")
    reg = ctx[0]["registration"](binary)
    return dict(schema=1,n=N,commands=COMMANDS,profile="receiver",profile_label=K["PROFILE"],
                binary_sha256=binary,checkpoint_sha256=reg["checkpoint_sha256"],
                inputs_sha256=reg["inputs_sha256"],fixture_hashes={k:digest(x) for k,x in ctx[3].items()},
                device=ctx[0]["classic"]["HOST"],parent=link,parent_checker=PARENT,stage=STAGE,
                collector=digest(read(HERE,"study.py")),generator=GENERATOR,
                prefix_rows=HIT,prefix_sha256=digest(encode(public)),chunks=15,width=2044,
                key_group=32,value_group=64,kv_bits=4,row_bytes=ROW,pitch_rows=512,
                stop_inclusive=list(S["STOPS"]),max_tokens=64,reserve=K["RESERVE"],limit=D["LIMIT"],
                max_gap_s=1.5,resident_limit_exclusive=12<<30,timing_eligible=False,release_qualified=False)


def mode(command):
    check(command in COMMANDS,"unregistered role order")
    # The mode switches match the forward contract. The ledger below uses
    # the actual first and second names. No input, event or slot is relabelled.
    return D["mode"](COMMANDS[3] if command==COMMANDS[4] else command)


account = bind(D["account"],mode=mode)


def identity(plan,index,case,ids,h):
    check(case in plan["commands"][index][6:] and type(ids) is list and len(ids)<=64 and
          all(type(x) is int and 0<=x<151936 for x in ids) and H["receipt"](h),"invalid observation")
    ref = plan["parent"]["controls"][case]
    if ids!=ref["ids"] or h!=ref["cache_sha256"]:
        first = next((i for i,(x,y) in enumerate(zip(ids,ref["ids"])) if x!=y),None)
        if first is None and ids!=ref["ids"]:
            first = min(len(ids),len(ref["ids"]))
        raise Drift(dict(case=case,ids=ids,cache_sha256=h,first_difference=first,
                         reason="parent response mismatch" if first is not None else "parent active digest mismatch"))


def transaction(rows,final,elapsed):
    first,second,ticket = rows
    tx = first["contract"]
    check(type(tx) is dict and set(tx)==BASE["CONTRACT"],"missing transaction")
    before = {str(r["slot"]):final[str(r["slot"])] for r in (first,ticket)}
    check(str(second["slot"]) not in before and encode(tx["before"])==encode(tx["after"])==encode(before),
          "changed producer, chat or cancelled receiver")
    check(encode(tx["admission"])==encode(second["admission"]) and
          encode(tx["ids"])==encode(second["ids"][:4]) and
          type(tx["token_times_ns"]) is list and len(tx["token_times_ns"])==4,"wrong cancelled receiver")
    BASE["ordered"]([first["end_ns"],tx["start_ns"],*tx["token_times_ns"],tx["end_ns"],
                     second["start_ns"],second["end_ns"]],"receiver retry order")
    check(encode([tx["removals"],tx["revoked_calls"]])==b"[1,3]\n","revocation coverage")
    BASE["ordered"]([first["done_ns"]+first["final_audit_ns"],tx["revoke_ns"],tx["revoked_ns"],elapsed],
                    "revocation timing")
    return tx["revoked_ns"]


def service(ctx,plan,cmd,events,elapsed,refs,owners,data):
    fields = ctx[0]["classic"]["fields"]
    names = cmd[6:]
    loaded = len(names)>1
    index = COMMANDS.index(cmd)
    check(type(events) is list and len(events)==len(names) and
          all(type(e) is dict and set(e)==BASE["EVENT"] for e in events),"event inventory")
    ledger,deny = account(data,cmd)
    check(deny is None,"unexpected deferral")
    first = events[0]
    start,duration = first["clock_ns"],first["final_audit_ns"]
    check(type(start) is type(duration) is int and 0<start==first["start_ns"] and duration>0,
          "process or audit clock")
    check((type(first["resume_ns"]) is int and first["contract"] is not None) if loaded else
          (first["resume_ns"] is None and first["contract"] is None),"interruption state")
    common = {k:first[k] for k in ("layer_events_ns","resume_ns","contract")}
    tasks,final = {},{}
    for j,(e,name) in enumerate(zip(events,names,strict=True)):
        slot = NAMES.index(name)
        case = data[name]
        q,allocated = ledger[name]
        hit = HIT if loaded and j==1 else 0
        fields(e,"request or authorization",schema=1,route="combined",run=cmd[1],size=N,sequence=j,
               slot=slot,case=name,length=case["length"],prompt_sha256=case["sha256"],
               forced=False,reuse_enabled=loaded and name!=T,reused=hit,admission=q,
               allocated_bytes=allocated,owner_denied=True,boundary_rows=0,deferral=None,clock_ns=start,
               final_audit_ns=duration,arrival_ns=start+(250_000_000 if loaded and name==T else 0),
               **mode(cmd),**common)
        h,ids = e["cache_sha256"],e["ids"]
        identity(plan,index,name,ids,h)
        active = case["length"]+len(ids)-1
        fields(e,"active history",active_tokens=active)
        check(owners.setdefault(h,name)==name,"cache alias")
        if loaded:
            check((ids,h,active)==refs[name],"fresh control mismatch")
        else:
            check(name not in refs,"repeated fresh control")
            refs[name] = ids,h,active
        score = S["answer"](ctx,case,ids,False)
        check(score["exact"] and score["visible"] and score["stopped"],"incorrect or invisible task")
        times = S["timing"](e,score,elapsed)
        ticks = e["token_times_ns"]
        check(type(ticks) is list and len(ticks)==len(ids) and ticks[0]==e["first_ns"] and
              ticks[-1]==e["last_ns"] and e["visible_ns"]<=ticks[1],"first visible or completion drift")
        BASE["ordered"](ticks,"callback order")
        final[str(slot)] = dict(active_tokens=active,cache_sha256=h)
        tasks[name] = dict(**times,slot=slot,emitted=len(ids),score=score,active_bytes=active*ROW,
                           reused=hit,processed=case["length"]-hit,required=q["required"])
    BASE["interruption"](events,mode(cmd),first["contract"])
    agents = [r for r in events if r["case"]!=T]
    end = max(r["end_ns"] for r in events)
    for e in events:
        fields(e,"final slots or completion",final=final,done_ns=end,
               agents_last_ns=max((r["last_ns"] for r in agents),default=None),
               agents_end_ns=max((r["end_ns"] for r in agents),default=None))
    terminal = transaction(events,final,elapsed) if loaded else end+duration
    order = [events[2],events[0],events[1]] if loaded else events
    peaks = [e["peak_mlx_bytes"] for e in order]
    check(all(type(x) is int and 0<x<=48<<30 for x in peaks) and peaks==sorted(peaks),
          "MLX lifetime peak")
    return dict(loaded=loaded,producer=names[0] if loaded else None,receiver=names[1] if loaded else None,
                prefix_rows=HIT if loaded else 0,cancelled_prefix_ids=4 if loaded else 0,
                completed_ids=sum(len(e["ids"]) for e in events),count=len(names),tasks=tasks,
                contract=loaded,exact=sum(t["score"]["exact"] for t in tasks.values()),
                all_visible=all(t["score"]["visible"] for t in tasks.values()),
                required=max(t["required"] for t in tasks.values()),retained=order[-1]["allocated_bytes"],
                peak_mlx_bytes=peaks[-1],terminal_ns=terminal),terminal


audit_process = bind(K["process"],service=service)


def analyze(ctx,p,pin,rows):
    check(len(rows)<=5,"too many launches")
    data = S["cases"](ctx,N)
    prior,seen,refs,owners = p["parent"]["ended_ns"],set(p["parent"]["samples"]),{},{}
    callbacks = set(p["parent"]["callbacks"])
    runs = []
    for i,row in enumerate(rows):
        item = audit_process(ctx,p,pin,i,row,prior,seen,refs,owners,data)
        for turn in row["events"]:
            signature = digest(encode(turn["token_times_ns"]))
            check(signature not in callbacks,"duplicate callback clock sequence")
            callbacks.add(signature)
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
        item.update(index=i,stage="loaded" if i>=3 else "control",
                    **{k:row[k] for k in ("started_ns","ended_ns","elapsed_ns","ack_ns")},
                    max_gap_s=gap,failures=reasons)
        check(not reasons or i==len(rows)-1,"continued after resource failure")
        runs.append(item)
    return runs


ERRORS = dict(K["ERRORS"],**{k:k for k in (
    "changed producer, chat or cancelled receiver","wrong cancelled receiver","receiver retry order",
    "interruption state","incorrect or invisible task","event inventory","missing transaction",
    "revocation timing","fresh control mismatch","first visible or completion drift",
    "duplicate callback clock sequence","empty or duplicate sample array")})


def attest(ctx,args):
    path = HERE.parent/"ProjectSharedReceiver/stage.py"
    read(HERE.parent,"ProjectSharedReceiver/stage.py",GENERATOR)
    g = runpy.run_path(str(path))
    check(args.binary.name=="project-probe" and args.binary.resolve(strict=True)==args.binary,
          "dedicated executable required")
    receipt = g["check"](args.native,args.binary.parent)
    check(digest(encode(receipt))==STAGE and receipt["parent_stage"]==K["STAGE"] and
          receipt["parent_commands"]==[3,4,5,8,8] and receipt["execution"]==K["PROFILE"] and
          receipt["commands"]==g["commands"]()==COMMANDS,"different stage")
    P["sources"](ROOT,P["LIVE"],P["HOST"])
    return P["inspect"](ctx,args)


class Study:
    def __init__(self,ctx,triple):
        self.ctx = ctx
        self.link = parent(ctx,triple)

    def collect(self,root,pin,ctx):
        check(H["receipt"](pin) and root.is_dir() and not root.is_symlink(),"registration required")
        parse = ctx[0]["parse"]
        raw = read(root,"plan.json",pin)
        p = registration(ctx,self.link,parse(raw)["binary_sha256"])
        check(raw==encode(p),"different study registration")
        files,rows,bad,previous = {"plan.json":pin},[],None,pin
        names = {x.name for x in root.iterdir()}
        def load(name):
            data = read(root,name)
            obj = parse(data)
            check(encode(obj)==data,"noncanonical evidence")
            files[name] = digest(data)
            return obj
        for i in range(5):
            opened,ok,failed = (f"{i:02}."+x for x in ("started","json","failure.json"))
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
                            identity(p,i,bad["case"],bad["ids"],bad["cache_sha256"])
                        except Drift as exc:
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
        complete = len(rows)==5 and not failures
        controls = len(rows)>=3 and not any(x["index"]<3 for x in failures)
        total = sum(x["completed_ids"] for x in runs)
        cancelled = sum(x["cancelled_prefix_ids"] for x in runs)
        report = dict(pin=pin,stamp=digest(encode(files)),profile=p["profile"],n=N,
                      parent=dict(pin=self.link["pin"],stamp=self.link["stamp"]),
                      stage_sha256=STAGE,prefix_sha256=p["prefix_sha256"],
                      complete=complete,contract_verified=complete,controls_verified=controls,
                      receiver_a_verified=complete,verified=len(rows),failures=failures,
                      pending=list(range(len(rows)+int(bool(bad)),5)),runs=runs,
                      predictions=total,cancelled_prefix_ids=cancelled,total_delivered_ids=total+cancelled,
                      cache_audits=sum(x["count"] for x in runs),
                      matched_predictions=sum(x["completed_ids"] for x in runs[3:]),
                      matched_active_caches=sum(x["count"] for x in runs[3:]),
                      timing_eligible=False,release_qualified=False)
        return p,rows,files,previous,report

    def step(self,args):
        # Bind the original supervised ACK collector and durable attempt protocol.
        # The receiver schedule has three controls and five jobs in total.
        check(type(args.index) is int and 0<=args.index<5,"unknown index")
        prior = self.collect(args.root,args.pin,self.ctx)[-1]
        check(not prior["failures"] and prior["verified"]==args.index and
              (args.index<3 or prior["controls_verified"]),"control failure, missing or spent index")
        run = bind(K["step"],collect=self.collect,attest=attest,analyze=analyze,ERRORS=ERRORS)
        return run(self.ctx,args)

    def seal(self,root,pin,out):
        return bind(K["seal"],collect=self.collect)(self.ctx,root,pin,out)


def replay(folder,pin,stamp,tokenizer,parent):
    ctx = S["context"](ROOT,Path(tokenizer))
    result = Study(ctx,parent).collect(Path(folder),pin,ctx)[-1]
    check(H["receipt"](stamp) and result["stamp"]==stamp and
          (result["complete"] or result["failures"]),"bad stamp or clean partial prefix")
    return result


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("init","step","partial","seal","replay"))
    cli.add_argument("root",type=Path)
    cli.add_argument("--tokenizer",type=Path,required=True)
    cli.add_argument("--parent",nargs=3,required=True,metavar=("DIR","PIN","STAMP"))
    cli.add_argument("--binary",type=Path)
    cli.add_argument("--native",type=Path,default=ROOT.parent/"project-combined")
    cli.add_argument("--fixtures",type=Path)
    cli.add_argument("--model",type=Path)
    cli.add_argument("--index",type=int,choices=range(5))
    cli.add_argument("--pin")
    cli.add_argument("--stamp")
    cli.add_argument("--out",type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    if args.action=="replay":
        report = replay(args.root,args.pin,args.stamp,args.tokenizer,args.parent)
    else:
        ctx = S["context"](ROOT,args.tokenizer)
        study = Study(ctx,args.parent)
        if args.action in ("init","step"):
            check(os.getenv("OS_REQUIRE_POWER")==os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1"
                  and args.model and args.binary and args.fixtures and shutil.disk_usage(args.root.parent).free>10<<30,
                  "exclusive AC queue and explicit inputs required")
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
    except (OSError,KeyError,TypeError,ValueError,IndexError):
        raise SystemExit("Receiver registration, parent or evidence rejected.") from None
