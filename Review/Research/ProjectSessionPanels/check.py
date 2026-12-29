"""Read-only replay and report guards. No driver actions or catalog paths."""
from functools import lru_cache
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
import runpy

HERE=Path(__file__).resolve().parent
LIVE,LONG="live-budget","long-handoff"
CODE={LIVE:("ProjectLiveBudget","98acaa49959df85b39b5f41739d3332966f6dfb66f5619e87579052010f74ef3"),
      LONG:("ProjectLongHandoff","9a526925826d56635b3e655034a8536ce83d76266e1fbf9c1f0be63e463a43c2")}


def need(ok,reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def receipt(x):
    return type(x) is str and bool(re.fullmatch("[0-9a-f]{64}",x))


def read(path):
    need(path.resolve(strict=True)==path.absolute() and path.is_file() and
         0<path.stat().st_size<=16*1024**2,"unsafe evidence file")
    return path.read_bytes()


@lru_cache(maxsize=2)
def supervisor(kind):
    need(kind in CODE,"unknown session")
    name,pin=CODE[kind]
    path=HERE.parent/name/"study.py"
    need(digest(read(path))==pin,"different supervisor")
    return runpy.run_path(str(path))


def inventory(kind,names):
    """Validate bare filenames before reading. A failed wrapper may be the sole final record."""
    names=list(names)
    have=set(names)
    need(len(names)==len(have) and "plan.json" in have,"duplicate or missing filename")
    if kind==LONG:
        need(have=={"plan.json","registry.json","verified.json","00.json","01.json","02.json"},
             "expected three sealed processes")
    else:
        need(kind==LIVE,"unknown session")
        n=sum(k.endswith(".outer") for k in names)
        need(1<=n<=4,"missing wrapper receipt")
        prefix={"plan.json"}|{f"{i:02}.{s}" for i in range(n-1) for s in ("started","json","outer")}
        key=f"{n-1:02}."
        need(prefix<=have and have-prefix in [{key+s for s in suffix} for suffix in
             (("outer",),("outer","started"),("outer","started","json"))],"incomplete or skipped request")
    return sorted(names)


def requirements(kind,plan):
    """Map each plan role to a required, independently trusted (kind, plan, evidence)."""
    if kind==LIVE:
        sources={"timed":"timed-state","footprint":"launch-footprint","natural":"natural-state"}
        p=plan["parents"]
        need(plan["study"]=="live-budget-v1" and set(p)==set(sources),"unexpected live parents")
        out={k:(v,p[k]["plan"],p[k]["evidence"]) for k,v in sources.items()}
    else:
        need(kind==LONG and plan["study"]==kind,"wrong study")
        sources={"short":"sustained-chat","g64":"warm","parent":"shared-k32",
                 "receiver":"receiver","control":"warm-keys","screen":"warm-keys"}
        if plan["sustained_g64"] is not None:
            sources["sustained_g64"]="sustained-long"
        out={k:(v,plan[k]["pin"],plan[k]["stamp"]) for k,v in sources.items()}
    for i in (1,2):
        ids=[triple[i] for triple in out.values()]
        need(all(map(receipt,ids)) and len(set(ids))==len(ids),"ambiguous ancestor")
    return out


def snapshot(folder,names):
    need(folder.is_dir() and folder.resolve()==folder.absolute() and
         set(names)=={f.name for f in folder.iterdir()},"unexpected files")
    return {k:digest(read(folder/k)) for k in names}


def replay(kind,folder,pin,evidence,parents,tokenizer,stopped=False):
    """Call the original authenticated verifier with caller-resolved, never plan-selected, folders."""
    root=Path(folder).absolute()
    names=inventory(kind,(f.name for f in root.iterdir()))
    files=snapshot(root,names)
    need(receipt(pin) and receipt(evidence) and files["plan.json"]==pin,"untrusted plan")
    plan=json.loads(read(root/"plan.json"))
    links=requirements(kind,plan)
    need(set(links)==set(parents),"missing or extra parent")
    trusted={}
    for role,(_,p,e) in links.items():
        directory,x,y=parents[role]
        directory=Path(directory).absolute()
        need((x,y)==(p,e) and digest(read(directory/"plan.json"))==p,"misbound "+role)
        trusted[role]=(directory,p,e)
    m=supervisor(kind)
    if kind==LIVE:
        raw=m["replay"](root,pin,evidence,tokenizer=Path(tokenizer),**trusted)
    else:
        # The supervisor uses the two pinned public archives directly. Also
        # check the external catalog supplied copies, including all raw clocks.
        for k,ref in (("short",m["SHORT"]),("g64",(m["G"]["BANK"]/"w-screen-32704-01/data",
                                               m["G"]["G64"],m["W"]["G64_STAMP"]))):
            path,x,y=trusted.pop(k)
            expected=snapshot(ref[0],[v.name for v in ref[0].iterdir()])
            need((x,y)==ref[1:] and snapshot(path,expected)==expected,"different "+k)
        previous=trusted.pop("sustained_g64",None)
        raw=m["replay"](root,pin,evidence,Path(tokenizer),**trusted,g64=previous)
    need(files==snapshot(root,names),"changed during replay")
    doc=dict(raw,session=dict(plan=plan,files=files,evidence=evidence,stopped=stopped))
    validate(kind,doc,pin,evidence,stopped)
    return doc


def live(m,doc,p,files,stopped):
    rows=doc["rows"]
    good=doc["verified"]
    attempts=good+int(stopped)
    need(type(good) is int and good>=0 and len(rows)==len(p["jobs"])==4 and
         (0<=good<4 if stopped else good==4) and attempts==doc["attempts"] and
         attempts==sum(k.endswith(".outer") for k in files),"bad completion count")
    m["same"](p["policy"],m["G"]["POLICY"],"changed limits")
    m["same"](doc["parents"],p["parents"],"parent drift")
    need((doc["timed_pin"],doc["timed_evidence"])==tuple(p["parents"]["timed"][k] for k in ("plan","evidence"))
         and doc["status"]==("Stopped" if stopped else "NotBounded") and doc["complete"] is not stopped
         and doc["scratch_bound_bytes"] is doc["device_bound_bytes"] is None and
         all(doc[k] is False for k in ("adaptive_authority","ranking_eligible","release",
                                      "timing_eligible","fallback_authorized")),"scope")
    need(doc["known_supervision_ns"]==sum(r.get("supervision_ns",0) for r in rows)
         and doc["costs_complete"] is all("supervision_ns" in r for r in rows[:attempts]),
         "unaccounted supervision")
    labels=[]
    for i,(r,j) in enumerate(zip(rows,p["jobs"],strict=True)):
        n,count,correct=(8192,56,True) if i<2 else (32704,57,False)
        arm=("original","current")[i%2]
        name=f"dictionary-{arm}-{n}-1"
        need((j["index"],j["archive"])==(m["PHYSICAL"][i],name) and
             (r["index"],r["archive"],r["n"],r["arm"])==(i,name,n,arm)
             and r["verified"] is (i<good) and (r["status"]=="deferred")== (i>=attempts),
             "out-of-order service")
        if "pre" in r:
            pre,ready=r["pre"],r["ready"]
            action=("check_failed" if pre is None else
                    "spawn_veto" if (not pre["live"] or pre["report"]["issues"]) else
                    "no_ready_proof" if ready is None else "go_withheld" if r["send_ns"] is None else
                    "send_uncertain" if r["sent_ns"] is None else "go_sent")
            reasons=[reason for point in (pre,ready) if point for reason in point["report"]["issues"]]
            need(r["action"]==action and r["budget_issues"]==reasons and r["dispatch_allowed"] is False
                 and (action in ("go_sent","send_uncertain") or
                      (r.get("received",0)==0 and r["send_ns"] is r["sent_ns"] is None)),
                 "uncertain or missing dispatch evidence")
        else:
            need(r.get("action") in (None,"no_check"),"unwitnessed action")
        if i>=good:
            labels.append("rejected" if i<attempts else "untested")
            need(bool(r["issues"])==(i<attempts),"missing failure or late work")
            if i<attempts:
                need(r["outer_returncode"] is not None,"unrecorded wrapper return")
                if f"{i:02}.json" not in files:
                    need(r["outer_returncode"]!=0 and "missing_receipt" in r["issues"],"missing receipt")
            continue
        for key in ("pre","ready"):
            point=r[key]
            verdict=m["G"]["evaluate"](j,point["raw"],r["pre"]["raw"]["swapouts"],
                                      point["end_ns"]-point["begin_ns"],key=="ready")
            m["same"](point["report"],verdict,"counter drift")
            need(not verdict["issues"] and point["live"] is True,"unsafe GO")
        high=max(m["peak"](r),r["ready"]["report"]["process_observed_bytes"])
        need(not r["issues"] and not r["budget_issues"] and r["outer_returncode"]==0
             and r["status"]=="ok" and r["action"]=="go_sent" and r["execution_ok"] is True
             and r["dispatch_allowed"] is False and high==r["max_process_observation"]
             and 0<=r["observed_host_margin"]==m["G"]["LIMIT"]-high-m["G"]["CHAT"]
             and r["allocated_bytes"]==j["allocated"] and r["active_sha256"]==j["active"]
             and r["active_rows"]==n+count-1 and r["active_bytes"]==r["active_rows"]*46080
             and r["received"]==count and r["correct_positions"]==(8 if correct else 0)
             and r["outcome"]==j["outcome"]==("correct_stop" if correct else "wrong_stop")
             and (r["launch_to_correct_ns"] is not None)==correct and r["exact"] is correct,
             "invalid observation or incorrect credit")
        labels.append("verified_correct" if correct else "verified_wrong")
    m["same"](doc["failure"],dict(index=good,issues=rows[good]["issues"]) if stopped else None,"stop drift")
    m["same"](doc["groups"],[dict(n=rows[i]["n"],reference=labels[i],candidate=labels[i+1],
              reference_correct_and_verified=labels[i]=="verified_correct",fallback_executed=False,
              selected=None) for i in (0,2)],"changed group")
    action=rows[good].get("action") if stopped else None
    status=("veto" if action in ("spawn_veto","go_withheld") else "stopped") if stopped else "not_bounded"
    return dict(status=status,attempted=attempts,verified=good,correct=labels.count("verified_correct"),
                wrong=labels.count("verified_wrong"),untested=4-attempts,labels=labels)


def validate(kind,doc,pin,evidence,stopped):
    """Reconcile a catalog report. Only replay() authenticates observations and rechecks parents."""
    try:
        m=supervisor(kind)
        body=dict(doc)
        panel=body.pop("session")
        files,p=panel["files"],panel["plan"]
        inventory(kind,files)
        encode=m["enc" if kind==LIVE else "encode"]
        need(receipt(pin) and receipt(evidence) and doc["pin"]==pin==digest(encode(p))==files["plan.json"]
             and all(map(receipt,files.values())) and len(set(files.values()))==len(files)
             and panel["evidence"]==evidence and type(stopped) is bool and panel["stopped"] is stopped,
             "session identity")
        requirements(kind,p)
        if kind==LIVE:
            need(evidence==doc["evidence"]==digest(encode(files)),"budget evidence")
            return live(m,body,p,files,stopped)
        reg=dict(schema=1,pin=pin,files={k:v for k,v in files.items() if k[0].isdigit()},
                 report_sha256=files["verified.json"])
        need(not stopped and digest(encode(reg))==evidence==files["registry.json"] and
             digest(encode(body))==files["verified.json"],"sealed handoff")
        m["control_check"](p)
        m["eq"](doc["scores"],p["scores"],"K32 answer drift")
        s=doc["summary"]
        m["eq"](s,m["Policy"].outcome(doc["runs"],p),"changed sustained outcome")
        need(s["complete"] is True,"partial handoff")
        return dict(status="functional" if s["functional_screen"] else "hold",attempted=s["attempted"],
                    correct=s["correct"],wrong=s["incorrect"],cancelled=s["cancelled"],untested=s["deferred"])
    except (KeyError,TypeError,IndexError,AttributeError,OverflowError) as exc:
        raise ValueError("malformed session report") from exc


def view(kind,name,doc,link,table):
    need(type(name) is str and re.fullmatch("[a-z0-9][a-z0-9-]{0,62}",name),"unsafe link")
    panel=doc["session"]
    status=validate(kind,doc,doc["pin"],panel["evidence"],panel["stopped"])
    if kind==LIVE:
        lines=[]
        for r,label in zip(doc["rows"],status["labels"],strict=True):
            margin=r.get("observed_host_margin") if r["verified"] else None
            action=" · ".join([r.get("action",r["status"]),*r.get("budget_issues",[])])
            lines.append([f'{r["n"]:,} · {r["arm"]}',escape(action.replace("_"," ")),
                          escape(label.replace("_"," ")),"—" if margin is None else f'{margin/2**20:,.2f} MiB'])
        return ('<h3>Live memory checks for fresh requests</h3>'+
            table(["Tokens · route","Last action","Answer","Observed margin"],lines)+
            f'<p>{status["correct"]}/4 scheduled answers correct, {status["wrong"]} verified wrong, '
            f'{status["untested"]} untested. The margin includes a 112.5 MiB chat reserve. '
            'Unknown scratch prevents a capacity guarantee. No fallback or automatic selection. '+link(name)+'</p>')
    s=doc["summary"]
    lines=[[r["arm"].capitalize(),f'{r["correct"]}/{r["attempted"]}',str(r["cancelled"]),
            str(r["nonterminal_resumes"]),f'{r["peak_required_kv_bytes"]/2**20:,.2f} MiB'] for r in doc["runs"]]
    prior=s["known_g64_control"]
    previous=("The separate G64 run retained four wrong A answers." if prior else
              "No separate sustained G64 result was linked.")
    quality="Functional checks passed." if s["functional_screen"] else "Functional checks on hold."
    return ('<h3>Two agents replacing shared 32K histories</h3>'+
        table(["K32 service","Correct","Cancelled","Resumed answers","Required KV"],lines)+
        f'<p>{quality} {previous} Four loaded windows cannot establish p95. '+link(name)+'</p>')
