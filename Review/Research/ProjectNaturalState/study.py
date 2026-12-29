"""AC-02 natural G64 instrumented panel. Only run can start one native child."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import signal
import tempfile
import threading
from time import monotonic_ns

HERE = Path(__file__).resolve().parent
STAGE = "838d2207312370678c38ea70b4a067bba0b1c8dd0d02f04c93fff69c4c257479"
CLOCK = "ab7c5414e18de26ca0e6dbdc4651c5deb6a65de8a9fdbe66cea126211aa44fc6"


def load(name,pin):
    path = HERE/name
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("observer changed")
    return runpy.run_path(str(path))


S,C = load("stage.py",STAGE),load("clocks.py",CLOCK)
T,R,O = (C[k] for k in ("T","R","O"))
check,same,enc,digest,parse,bounded,put,PLAN,ENTRIES,A,NS,LIMIT = (T[k] for k in
    ("check","same","enc","digest","parse","bounded","put","PLAN","ENTRIES","A","NS","LIMIT"))
JOBS = [k for k in PLAN["schedule"] if not k.startswith("audit-")]
COMMAND = T["COMMAND"]+["--stop-at-eos"]
SIG = b"NATURAL_STATE "
FIELDS = T["FIELDS"]-{"visible_ns"}
side = S["bind"](T["side"],FIELDS=FIELDS,SIG=SIG)
FAIL = set(T["FAIL"])|{"observer","guard","signal","report"}
check(len(JOBS)==16 and len({ENTRIES[k]["row"]["prompt_sha256"] for k in JOBS})==4,
      "wrong AC scope")


def timed(root,pin,evidence):
    """Bind the independent, complete forced parent, including both active hashes per pair."""
    plan,_,doc = T["review"](Path(root).absolute(),pin)
    check(doc["complete"] and doc["verified"]==8 and doc["failure"] is None
          and doc["evidence"]==evidence and T["sha"](evidence),"unverified TimedState")
    anchors = {}
    for j,row in zip(plan["jobs"],doc["rows"]):
        check(not row["issues"] and row["matched_ids"]==64 and j["archive"]==row["job"],"parent stream")
        key = j["prompt"]
        value = [row["prompt_after_sha256"],row["active_sha256"]]
        same(anchors.setdefault(key,value),value,"parent pair")
    check(len(anchors)==4,"parent coverage")
    return dict(pin=pin,evidence=evidence,anchors=anchors,build=plan["build"])


def registration(build,parent):
    S["validate"](build)
    forced = T["registration"](parent["build"])
    check(not set(build["binaries"].values()) & set(parent["build"]["binaries"].values()),"binary reuse")
    base = {(j["n"],j["document"],j["arm"]):j for j in forced["jobs"]}
    jobs = []
    for i,name in enumerate(JOBS):
        doc,arm,size,rep = name.split("-")
        r = ENTRIES[name]["row"]
        j = base[int(size),doc,arm]
        check(j["prompt"]==r["prompt_sha256"] and j["predictions"]==r["tokens_sha256"],"changed reference")
        natural = C["natural"](r["token_ids"])
        prefix,full = parent["anchors"][j["prompt"]]
        jobs.append(dict(j,index=i,archive=name,repeat=int(rep),binary=build["binaries"][j["route"]],
                         prompt_sha256=j["prompt"],prefix_anchor=prefix,active_anchor=full if len(natural)==64 else None,
                         expected_count=len(natural),expected_stop=natural[-1] if natural[-1] in C["STOPS"] else None))
    check(not {j["prompt"] for j in jobs} & {r["prompt_sha256"] for r in O["SLOTS"].values()},
          "competitor scope changed")
    return dict(schema=1,study="ac-02-natural-state-v1",ac=S["AC"],timed=parent,build=build,jobs=jobs,
                command=COMMAND,flag="OS_NATURAL_STATE=1",policy="natural",limit=64,stops=list(C["STOPS"]),
                host=forced["host"],checkpoint=forced["checkpoint"],tokenizer=forced["tokenizer"],tokenizers="0.22.2",
                power="AC Power",reuse=0,peak_exclusive=LIMIT,swapouts=0,cpu_min=65,gpu_max=15,
                max_load_checks=3,max_ns=C["TTL"],poll_ns=R["POLL"],gap_ns=R["GAP"],reap_ns=O["REAP"],
                late_poll_ns=NS//4,wall_skew_ns=NS//10,min_live_samples=2,
                code=dict(stage=STAGE,clock=CLOCK,parents=C["PINS"],study=digest(bounded(HERE/"study.py"))),
                matched_competitor=False,release=False,timing_eligible=False)


def stderr(event,j):
    stamp = event["state"]
    order = event["side_order"]
    check(type(order) is list and sorted(order)==sorted(stamp)==sorted(FIELDS),"state fields")
    tag = (" ".join(j["marker"])+"\n").encode() if j["marker"] else b""
    line = json.dumps({k:stamp[k] for k in order},separators=(",",":"),allow_nan=False).encode()
    raw = tag+SIG+line+b"\n"
    check(digest(raw)==event["stderr_sha256"] and side(raw,j)==stamp,"route or state signature")
    return stamp


def state_check(e,j,clock,health):
    a = stderr(e,j)
    count,n = len(clock["events"]),j["n"]
    fixed = dict(schema=1,n=n,route=j["route"],count=count,reused=0,key_group=64,value_group=64,
                 prompt_sha256=j["prompt"],tokens_sha256=clock["tokens_sha256"],prompt_bytes=n*46080,
                 pitch=j["pitch"],allocated_bytes=j["allocated"],active_rows=n+count-1,
                 active_bytes=(n+count-1)*46080,first_ns=clock["events"][0][1],last_ns=clock["events"][-1][1],
                 returned_ns=clock["engine_drain_ns"])
    same({k:a[k] for k in fixed},fixed,"cursor, scope or clock")
    check(a["allocated_bytes"]==a["pitch"]*46080 and a["active_rows"]==clock["cache_rows"] and
          (a["active_sha256"]==a["prompt_after_sha256"])==(count==1),"active range")
    check(0<a["setup_ns"]<a["ready_ns"]<=a["turn_ns"] and a["ready_ns"]<=clock["ready_ns"] and
          a["last_ns"]<=a["drained_ns"]<=a["returned_ns"]<=a["audit_start_ns"]<a["audit_end_ns"]
          and max(a["turn_ns"],clock["go_ns"])+a["audit_end_ns"]<=health["launch_to_exit_seen_ns"],
          "audit chronology")
    check(set(e["memory"])=={"footprint","resident"} and all(C["positive"](v) for v in e["memory"].values())
          and digest(enc(e["memory"]))==e["stdout_sha256"],"memory sidecar")
    return dict(active_sha256=a["active_sha256"],prompt_after_sha256=a["prompt_after_sha256"],
                active_rows=a["active_rows"],active_bytes=a["active_bytes"],allocated_bytes=a["allocated_bytes"],
                audit_ns=a["audit_end_ns"]-a["audit_start_ns"],through_audit_ns=a["audit_end_ns"],
                last_to_native_drain_ns=a["drained_ns"]-a["last_ns"],**e["memory"])


def validate(e,j,mark,decode):
    required = {"ticket","wire_sha256","clock","monitor","peak_rss","before_ns","collect_ns","after_ns","failure"}
    same(e["ticket"],mark,"wrong attempt")
    check(e["failure"] is None or e["failure"] in FAIL,"unregistered error")
    check(all(C["positive"](e[k]) for k in ("before_ns","collect_ns","after_ns"))
          and e["collect_ns"]>=e["clock"]["elapsed_ns"],"supervision costs")
    c = e["clock"]
    facts = C["replay"](c,j,decode,e["wire_sha256"])
    health = R["monitor"](e["monitor"],c)
    check(T["sha"](e["wire_sha256"]) and (C["positive"](e["peak_rss"]) if health["reaped"]
                                         else e["peak_rss"] is None),"exit evidence")
    result = dict(facts,**health,status=c["status"],elapsed_ns=c["elapsed_ns"],peak_rss=e["peak_rss"],
                  before_ns=e["before_ns"],after_ns=e["after_ns"],collect_ns=e["collect_ns"],
                  supervision_ns=e["before_ns"]+e["collect_ns"]+e["after_ns"])
    issues = result["issues"]
    if e["failure"]:
        issues.append(e["failure"])
    if health["guard"]:
        issues.append("guard_"+health["guard"])
    if (e["peak_rss"] or 0)>=LIMIT:
        issues.append("peak_rss")
    if "state" in e:
        required.update(("state","memory","stderr_sha256","stdout_sha256","side_order"))
        check(c["status"]=="ok","unverified wire")
        result.update(state_check(e,j,c,health))
        if max(result["footprint"],result["resident"])>=LIMIT:
            issues.append("memory")
        if result["prompt_after_sha256"]!=j["prefix_anchor"]:
            issues.append("timed_prompt_state")
        if j["active_anchor"] and result["active_sha256"]!=j["active_anchor"]:
            issues.append("timed_full_state")
    else:
        check(c["status"]!="ok" or e["failure"] is not None,"missing active audit")
    check(set(e)==required,"observation fields")
    return result


def marker(pin,previous,i):
    return dict(pin=pin,previous=previous,index=i,archive=JOBS[i])


def summary(rows):
    groups = {}
    for n in (8192,32704):
        for arm in ("original","current"):
            group = [r for r in rows if (r["n"],r["arm"])==(n,arm)]
            good = [r for r in group if r["verified"]]
            successful = [r for r in good if r["outcome"]=="correct_stop"]
            costs = [r["elapsed_ns"] for r in group if "elapsed_ns" in r]
            metrics = ("engine_ttft_ns","launch_to_visible_ns","prepared_to_visible_ns",
                       "launch_to_answer_ns","prepared_to_answer_ns")
            groups[f"{n}/{arm}"] = dict(scheduled=4,observed_costs=len(costs),verified=len(good),
                  failed_or_unverified=sum(not r["verified"] and r["status"]!="deferred" for r in group),
                  deferred=sum(r["status"]=="deferred" for r in group),
                  outcomes={k:sum(r["outcome"]==k for r in group)
                            for k in ("correct_stop","wrong_stop","capped_wrong","capped_exact","unknown")},
                  correct_stopped=len(successful),correct_launch_ns=[r["launch_to_correct_ns"] for r in successful],
                  observed_process_ns=sum(costs) if costs else None,all_four_process_ns=sum(costs) if len(costs)==4 else None,
                  totals_ns={k:sum(r[k] for r in good) if len(good)==4 and all(r[k] is not None for r in good)
                             else None for k in metrics})
    return groups


def review(root,pin,parent,decode):
    check(root.is_absolute() and root.resolve()==root and root.is_dir(),"records location")
    files = {}
    def read(key):
        data=bounded(root/key)
        obj=parse(data)
        check(data==enc(obj),"record encoding")
        files[key]=digest(data)
        return obj
    plan=read("plan.json")
    check(files["plan.json"]==pin,"registration digest")
    same(plan,registration(plan["build"],parent),"registration")
    rows,states,previous,stop = [],{},pin,None
    for i,j in enumerate(plan["jobs"]):
        name=f"{i:02}"
        start,receipt,outer = [name+s for s in (".started",".json",".outer")]
        row=dict(index=i,archive=j["archive"],arm=j["arm"],route=j["route"],n=j["n"],
                 repeat=j["repeat"],document=j["document"],outer_returncode=None,status="deferred",
                 verified=False,outcome="unknown",issues=[])
        rows.append(row)
        if stop is not None:
            continue
        launched = (root/start).exists()
        if not launched and not (root/outer).exists():
            continue
        check(i==0 or rows[-2]["verified"],"noncontiguous attempts")
        mark = marker(pin,previous,i)
        if launched:
            same(read(start),mark,"marker")
        if (root/receipt).exists():
            check(launched,"receipt without marker")
            item = read(receipt)
            same(item["marker"],mark,"attempt")
            if "event" in item:
                check(set(item)=={"marker","event"},"event")
                row.update(validate(item["event"],j,mark,decode))
                if "active_sha256" in row:
                    old = states.setdefault(j["prompt"],row["active_sha256"])
                    if old!=row["active_sha256"]:
                        row["issues"].append("paired_active_state")
            else:
                check(set(item)=={"marker","failure","spent_ns"} and item["failure"] in FAIL
                      and C["positive"](item["spent_ns"]),"failure")
                row.update(status=item["failure"],supervision_ns=item["spent_ns"],issues=[item["failure"]])
        else:
            row.update(status="interrupted" if launched else "outer_before_start",issues=["missing_receipt"])
        if (root/outer).exists():
            g=read(outer)
            code=g["returncode"]
            check(type(code) is int and -255<=code<=255,"outer exit")
            same(g,dict(marker=mark,started=files.get(start),receipt=files.get(receipt),returncode=code),"outer")
            row["outer_returncode"]=code
            previous=files[outer]
            if code:
                row["issues"].append("outer_failed")
        else:
            row["issues"].append("missing_outer")
        row["verified"]=not row["issues"]
        if not row["verified"]:
            stop=dict(index=i,issues=row["issues"])
    check(set(files)=={p.name for p in root.iterdir()},"unexpected or continued records")
    verified=sum(r["verified"] for r in rows)
    report=dict(pin=pin,evidence=digest(enc(files)),timed_pin=parent["pin"],timed_evidence=parent["evidence"],
                complete=verified==16,verified=verified,failure=stop,rows=rows,groups=summary(rows),
                ranking_eligible=False,release=False,timing_eligible=False,adaptive_authority=False)
    return plan,files,report


def outer(root,pin,i,code):
    """Run outside the lock immediately on return. Never infer this status from the child."""
    check(root.is_absolute() and root.resolve()==root and root.is_dir() and type(i) is int and 0<=i<16
          and type(code) is int and -255<=code<=255 and digest(bounded(root/"plan.json"))==pin,"outer")
    key=f"{i:02}"
    last=pin if not i else digest(bounded(root/f"{i-1:02}.outer"))
    def stamp(suffix):
        p=root/(key+suffix)
        return digest(bounded(p)) if p.exists() else None
    started,receipt=stamp(".started"),stamp(".json")
    check(code or (started and receipt),"missing successful receipt")
    put(root/(key+".outer"),dict(marker=marker(pin,last,i),started=started,receipt=receipt,returncode=code))


def seal(root,pin,parent,decode,out):
    _,files,doc=review(root,pin,parent,decode)
    check(out.is_absolute() and out.resolve()==out and not out.exists() and root not in out.parents,
          "new export location")
    out.mkdir(mode=0o700)
    for name,h in files.items():
        A["IO"]["sync_write"](out/name,bounded(root/name,h))
    same(doc,review(out,pin,parent,decode)[2],"export drift")
    return doc


def replay(root,pin,evidence,timed_args,tokenizer):
    doc=review(root,pin,timed(*timed_args),decoder(tokenizer)[1])[2]
    check(doc["evidence"]==evidence,"seal")
    return doc


def decoder(path):
    import tokenizers
    check(tokenizers.__version__=="0.22.2","tokenizer version")
    tok=T["lib"]["work"]["tokenizer"](Path(path))
    return tok,lambda ids:tok.decode(ids,skip_special_tokens=True)


def verify_host(base,root,pb,slot,plan,model,j):
    cli=slot/S["NAMES"][j["route"]]/"oscilla"
    same(S["inventory"](pb,slot),plan["build"],"different binaries")
    same(T["reg"]["inspect"](model,cli),T["reg"]["registration"](j["binary"]),"identity")
    same(T["driver"]["platform"](),T["classic"]["HOST"],"host")
    A["guard"](base,root)
    return cli


def init(a,parent):
    root=a.folder
    check(root.is_absolute() and root.resolve()==root and not root.exists() and ".build" in root.parts,
          "new private directory below .build")
    base=T["guarded"](root.parent)
    plan=registration(S["inventory"](a.pbench,a.slot),parent)
    model=Path(os.environ["OSCILLA_MODEL_DIR"]).resolve(strict=True)
    verify_host(base,root.parent,a.pbench,a.slot,plan,model,plan["jobs"][0])
    tok,_=decoder(model/"tokenizer.json")
    seen=set()
    for j in plan["jobs"]:
        if j["prompt"] not in seen:
            T["stimulus"](tok,j)
            seen.add(j["prompt"])
    check(len(seen)==4,"scope")
    A["guard"](base,root.parent)
    root.mkdir(mode=0o700)
    put(root/"plan.json",plan)
    return digest(enc(plan))


def attach(tmp,event,j):
    raw=bounded(tmp/"stderr")
    stamp=side(raw,j)
    output=bounded(tmp/"stdout")
    memory=parse(output)
    check(set(memory)=={"resident","footprint"} and output==enc(memory)
          and all(C["positive"](v) for v in memory.values()),"memory")
    event.update(state=stamp,side_order=list(stamp),stderr_sha256=digest(raw),
                 memory=memory,stdout_sha256=digest(output))


def launch(a,parent):
    root,pin,i=a.folder,a.pin,a.index
    check(root.is_absolute() and root.resolve()==root and ".build" in root.parts
          and root.stat().st_mode&0o077==0 and all(os.environ.get(k)=="1" for k in T["GUARD"]),
          "authorization")
    model=Path(os.environ["OSCILLA_MODEL_DIR"]).resolve(strict=True)
    tok,decode=decoder(model/"tokenizer.json")
    plan,files,doc=review(root,pin,parent,decode)
    check(doc["failure"] is None and doc["verified"]==i,"not the next attempt")
    cancel=threading.Event()
    for sig in (signal.SIGINT,signal.SIGHUP,signal.SIGTERM):
        signal.signal(sig,lambda *_:cancel.set())
    j=plan["jobs"][i]
    mark=marker(pin,pin if not i else files[f"{i-1:02}.outer"],i)
    charged=monotonic_ns()
    put(root/f"{i:02}.started",mark)
    phase,event="host",None
    try:
        base=T["guarded"](root)
        phase="identity"
        cli=verify_host(base,root,a.pbench,a.slot,plan,model,j)
        phase="input"
        ids=T["stimulus"](tok,j)
        with tempfile.TemporaryDirectory(dir=root.parent,prefix="natural-") as name:
            tmp=Path(name)
            path=tmp/COMMAND[1]
            A["IO"]["sync_write"](path,enc(ids))
            env=dict(O["child_env"](model),OS_NATURAL_STATE="1",**j["settings"])
            phase="busy"
            load=A["before_launch"](T["long"]["compare"]["pre_run_load"])
            A["guard"](base,root)
            check(not cancel.is_set() and bounded(path)==enc(ids),"interrupted")
            phase="observer"
            before=monotonic_ns()
            event,rss=C["collect"]([cli,"probe",path,*COMMAND[2:]],env,j,mark,decode,base,
                                   [*load["cpu_idle_pct"],load["gpu_busy_pct"]],cancel,tmp)
            after=monotonic_ns()
            event.update(before_ns=before-charged,collect_ns=after-before,peak_rss=rss,failure=None)
            phase="report"
            if event["clock"]["status"]=="ok":
                attach(tmp,event,j)
            check(bounded(path)==enc(ids),"input")
        phase="postflight"
        verify_host(base,root,a.pbench,a.slot,plan,model,j)
        event["monitor"]["post"]="interrupted" if cancel.is_set() else O["health"](base)
        event["after_ns"]=monotonic_ns()-after
        phase="sampling"
        validate(event,j,mark,decode)
        item=dict(marker=mark,event=event)
    except BaseException as exc:
        if cancel.is_set() or isinstance(exc,(KeyboardInterrupt,InterruptedError)):
            phase="interrupted"
        elif str(exc) in FAIL:
            phase=str(exc)
        item=dict(marker=mark,failure=phase,spent_ns=monotonic_ns()-charged)
        # Preserve authenticated clocks and their full cost on an outer check failure.
        if event is not None and "peak_rss" in event:
            event.update(failure=phase,after_ns=monotonic_ns()-after)
            sanitized={k:v for k,v in event.items()
                       if k not in ("state","side_order","memory","stderr_sha256","stdout_sha256")}
            for candidate in (event,sanitized):
                try:
                    validate(candidate,j,mark,decode)
                except Exception:
                    continue
                item=dict(marker=mark,event=candidate)
                break
    put(root/f"{i:02}.json",item)
    row=review(root,pin,parent,decode)[2]["rows"][i]
    print(enc(row).decode(),end="")
    return int(row["issues"]!=["missing_outer"])


def main():
    p=ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest="mode",required=True)
    for name in ("init","run","outer","status","seal","replay"):
        sub=modes.add_parser(name)
        sub.add_argument("folder",type=Path)
        if name!="init":
            sub.add_argument("--pin",required=True)
        if name!="outer":
            sub.add_argument("--timed",nargs=3,required=True,metavar=("SEALED","PIN","EVIDENCE"))
        if name in ("init","run"):
            sub.add_argument("--slot",type=Path,required=True)
            sub.add_argument("--pbench",type=Path,required=True)
        elif name!="outer":
            sub.add_argument("--tokenizer",type=Path,required=True)
        if name in ("run","outer"):
            sub.add_argument("--index",type=int,choices=range(16),required=True)
        if name=="outer":
            sub.add_argument("--code",type=int,required=True)
        if name=="seal":
            sub.add_argument("--out",type=Path,required=True)
        if name=="replay":
            sub.add_argument("--evidence",required=True)
    a=p.parse_args()
    if a.mode=="outer":
        outer(a.folder,a.pin,a.index,a.code)
        return 0
    parent=timed(*a.timed)
    if a.mode=="init":
        print(init(a,parent))
        return 0
    if a.mode=="run":
        return launch(a,parent)
    decode=decoder(a.tokenizer)[1]
    if a.mode=="seal":
        doc=seal(a.folder,a.pin,parent,decode,a.out)
    else:
        doc=review(a.folder,a.pin,parent,decode)[2]
        if a.mode=="replay":
            check(doc["evidence"]==a.evidence,"seal")
    print(enc(doc).decode(),end="")
    return int(doc["failure"] is not None or (a.mode!="status" and not doc["complete"]))


if __name__=="__main__":
    os.umask(0o077)
    raise SystemExit(main())
