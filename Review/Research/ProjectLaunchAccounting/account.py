"""Offline observer/child accounting. No collector, renderer or device dependency."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

BANK=Path(__file__).resolve().parents[2]/"docs/prefill/project-cycle2/evidence"
PUBLIC={
    "tight-01":"e98bd8ef4c5be51e6bbd390f41d1b6a2f6b5e1114e1c6315e0c98c302a6dc49e",
    "control8k-01":"e51f8fac63c943c1d8d413f296a1ab294a284bf9a5f0cc19a56549ded4692aca",
}
G64,K32="ac-02-natural-state-v1","fast-k32-natural-v1"
SOURCE={G64:"982250ea90c4c3ff7329905320a954191b60e6dd05353534aecd9e52b7912640",
        K32:"efaab5d2b84e4480ff297b696632085bbfcaabfae810443ca17c38d2bdebd164"}
NS=10**9


def check(ok,why):
    if not ok:
        raise ValueError(why)


def enc(x):
    return (json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def sha(raw):
    return sha256(raw).hexdigest()


def same(x,y):
    check(enc(x)==enc(y),"receipt mismatch")


def read(path,digest=None):
    check(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<8<<20,"receipt type")
    data=path.read_bytes()
    check(digest is None or sha(data)==digest,"receipt digest")
    return data


def opened(folder,pin,evidence,n,suffixes):
    # Derive the inventory without trusting file names in the input index.
    names={"plan.json"}|{f"{i:02}.{s}" for i in range(n) for s in suffixes}
    check(folder.absolute()==folder.resolve() and {x.name for x in folder.iterdir()}==names,"record inventory")
    raw={k:read(folder/k) for k in names}
    stamps={k:sha(v) for k,v in raw.items()}
    check(stamps["plan.json"]==pin and sha(enc(stamps))==evidence,"plan or file seal")
    return {k:json.loads(v) for k,v in raw.items()},stamps


def bundle(path,expected):
    path=Path(path)
    check(type(expected) is str and len(expected)==64 and path.absolute()==path.resolve(),
          "missing pin or redirected bundle")
    ix=json.loads(read(path/"index.json",expected))
    study=ix["study"]
    pin,receipt=study["pin"],study["evidence"]
    check(ix["schema"]==1 and study["stopped"] is False and ix["files"]["plan.json"]==pin
          and sha(enc(ix["files"]))==receipt,"index")
    read(path/"summary.json",ix["summary_sha256"])
    report=read(path/"verified.json",ix["report_sha256"])
    return path/"data",report,pin,receipt,ix["report_sha256"]


def ns(seconds):
    check(type(seconds) in (int,float) and math.isfinite(seconds) and 0<seconds<=600,"seconds")
    return round(NS*seconds)


def ticks(*xs):
    check(all(type(x) is int and 0<x<=600*NS for x in xs) and list(xs)==sorted(xs),"clock order")


def finish(study,pin,evidence,rows):
    # First occurrence of a binary is defined over the registered order,
    # including audits and earlier lengths. Never restart at an arm boundary.
    initial={}
    for r in rows:
        first=initial.setdefault(r["binary"],r["index"])
        r["first_in_panel"]=r["index"]==first
    contrasts=[]
    for binary,i in initial.items():
        base=rows[i]
        later=[r for r in rows[i+1:] if r["binary"]==binary and r["n"]==base["n"]]
        if later:
            d=dict(first_index=i,n=base["n"],later_indices=[r["index"] for r in later])
            for k in ("outside_child_ns","launch_to_entry_ns","after_audit_to_exit_seen_ns"):
                if k not in base:
                    continue
                # First minus later median bounds, with endpoints reversed.
                lo,hi=base[k]
                d[k]=[lo-median(r[k][1] for r in later),hi-median(r[k][0] for r in later)]
            contrasts.append(d)
    return dict(study=study,pin=pin,evidence=evidence,rows=rows,
                first_minus_same_binary_length_later_median=contrasts,
                timing_eligible=False,ranking_eligible=False,dispatch=False)


def forced(name,bank=BANK):
    folder,raw,pin,receipt,_=bundle(Path(bank)/name,PUBLIC[name])
    tight=name=="tight-01"
    count,suffixes=(8,("started","json")) if tight else (20,("attempt.json","trace.json","result.json"))
    rec,hashes=opened(folder,pin,receipt,count,suffixes)
    plan,report=rec["plan.json"],json.loads(raw)
    jobs,review=plan["jobs"],report["rows" if tight else "cases"]
    check(report["complete"] is True and len(jobs)==len(review)==count,"missing observations")
    rows=[]
    previous=pin
    for i,(j,r) in enumerate(zip(jobs,review)):
        key=f"{i:02}."
        if tight:
            item=rec[key+"json"]
            same(rec[key+"started"],dict(archive=j["archive"],index=i,pin=pin,previous=previous,tight=j["tight"]))
            same(item["marker"],rec[key+"started"])
            e=item["event"]
            s,p=e["state"],e["process"]
            check(p["previous"]==previous and p["binary_sha256"]==j["binary"] and not r["issues"]
                  and r["matched_ids"]==64 and s["count"]==64 and r["route"]==j["route"]
                  and s["tight_decision"]==j["tight"]==r["tight_request"]
                  and r["active_sha256"]==s["active_sha256"] and
                  s["tokens_sha256"]==j["predictions"]==sha(enc(e["token_ids"])[:-1]),"tight join")
            same([r["process"]["elapsed_s"],r["entry_to_turn_ns"],r["through_audit_ns"],r["last_ns"]],
                 [p["elapsed_s"],s["turn_ns"],s["audit_end_ns"],s["last_ns"]])
            ticks(s["first_ns"],s["last_ns"],s["drained_ns"],s["returned_ns"],s["audit_start_ns"],s["audit_end_ns"])
            endpoint=s["turn_ns"]+s["audit_end_ns"]
            detail=dict(mode=j["route"],tight=j["tight"],audit=True,
                        audit_ns=s["audit_end_ns"]-s["audit_start_ns"],exact=e["exact_answer"],
                        endpoint="audit_end",document=j["document"],
                        preflight_ns=e["preflight_ns"],postflight_ns=e["postflight_ns"])
            previous=hashes[key+"json"]
        else:
            same(rec[key+"attempt.json"],dict(index=i,plan=pin,previous=previous))
            p=rec[key+"trace.json"]
            e,s=rec[key+"result.json"],p["route"]
            check(p["previous_sha256"]==previous and p["exit_code"]==0 and not r["failures"]
                  and p["binary_sha256"]==plan["registered_cli"][j["group"]]
                  and s["profile"]==j["group"]==r["arm"] and r["mode"]==s["mode"]==j["mode"]
                  and s["audit"]==j["audit"]==r["audit"] and r["score"]["predictions_sha256"]
                  ==j["anchor_sha256"]==sha(enc(e["token_ids"])[:-1]),"8K join")
            endpoint=s["returned_ns"]
            same([r["elapsed_s"],r["entry_to_turn_s"],r["return_from_entry_s"]],
                 [p["elapsed_s"],s["turn_ns"]/NS,endpoint/NS])
            detail=dict(mode=j["mode"],group=j["group"],audit=j["audit"],exact=r["score"]["exact"],
                        endpoint="returned_from_entry",document=j["name"])
            previous=hashes[key+"trace.json"]
        elapsed=ns(p["elapsed_s"])
        last=ns(e["ttft_s"]+63/e["decode_tps"])
        ticks(s["setup_ns"],s["ready_ns"],s["turn_ns"],s["turn_ns"]+last,endpoint,elapsed)
        check(r["index"]==i==j["index"] and len(e["token_ids"])==64 and
              p["power_start"]==p["power_end"]=="AC Power" and p["swapouts"]==0,"forced observation")
        rest=elapsed-endpoint
        rows.append(dict(index=i,binary=p["binary_sha256"],n=j["n"],elapsed_ns=elapsed,
                         entry_to_turn_ns=s["turn_ns"],turn_to_id64_ns=last,entry_to_endpoint_ns=endpoint,
                         outside_child_ns=[rest,rest],launch_to_entry_ns=[0,rest],
                         endpoint_to_observer_ns=[0,rest],**detail))
    return finish(name,pin,receipt,rows)


def bound(s,c,exit_seen):
    """Enclose child entry in parent-relative ns using causal order only."""
    ready,go,wire,elapsed=(c[k+"_ns"] for k in ("ready","go","host_drain","elapsed"))
    turn,end=s["turn_ns"],s["audit_end_ns"]
    ticks(ready,go,wire,elapsed)
    ticks(s["setup_ns"],s["ready_ns"],turn)
    ticks(s["first_ns"],s["last_ns"],s["drained_ns"],s["returned_ns"],s["audit_start_ns"],end)
    ticks(exit_seen,elapsed)
    check(c["engine_drain_ns"]==s["returned_ns"] and end>s["audit_start_ns"],"return or audit")
    tail=exit_seen-turn-end
    lo=max(0,go-turn)
    hi=min(ready-s["ready_ns"],wire-turn-s["returned_ns"],tail)
    prev,arrival=0,go
    check(type(s["count"]) is int and 1<=s["count"]<=64 and len(c["events"])==s["count"],"events")
    for i,(token,callback,received,rendered) in enumerate(c["events"]):
        check(type(token) is int and 0<=token<151936 and
              (token in (151643,151645))==(rendered is None) and
              (rendered is not None or i+1==s["count"]),"stop/render order")
        ticks(prev+1,callback)
        ticks(arrival,received,received if rendered is None else rendered,wire)
        prev,arrival=callback,rendered if rendered is not None else received
        hi=min(hi,received-turn-callback)
    check(lo<=hi and s["first_ns"]==c["events"][0][1] and prev==s["last_ns"],"no common entry offset")
    return dict(launch_to_entry_ns=[lo,hi],after_audit_to_exit_seen_ns=[tail-hi,tail-lo],
                exit_seen_to_observer_ns=elapsed-exit_seen,
                endpoint_to_observer_ns=[elapsed-turn-end-hi,elapsed-turn-end-lo],
                outside_child_ns=[elapsed-turn-end]*2,
                entry_to_endpoint_ns=turn+end,endpoint="audit_end",elapsed_ns=elapsed,
                launch_to_ready_ns=ready,go_ns=go,engine_return_ns=s["returned_ns"],
                audit_ns=end-s["audit_start_ns"])


def natural(records,verified,expected_pin,expected_evidence,expected_report_sha256):
    """Only consume an independently replayed and sealed NaturalState/K32Completion panel."""
    raw=verified if type(verified) is bytes else enc(verified)
    check(sha(raw)==expected_report_sha256,"unbound parent review")
    report=json.loads(raw)
    rec,hashes=opened(Path(records),expected_pin,expected_evidence,16,("started","outer","json"))
    plan=rec["plan.json"]
    kind=plan["study"]
    g64=kind==G64
    check(kind in SOURCE and plan["code" if g64 else "sources"]["study"]==SOURCE[kind] and
          plan["reuse"]==0 and plan["limit"]==64 and report["pin"]==expected_pin and
          report["evidence"]==expected_evidence and report["failure"] is None and report["complete"] is True
          and report["verified"]==len(report["rows"])==len(plan["jobs"])==16,"ineligible panel")
    parent=plan["timed" if g64 else "parent"]
    check(parent["pin" if g64 else "fast"]==report["timed_pin" if g64 else "fast_pin"] and
          parent["evidence"]==report["timed_evidence" if g64 else "fast_evidence"],"different parent")
    rows=[]
    previous=expected_pin
    for i,(j,r) in enumerate(zip(plan["jobs"],report["rows"])):
        key=f"{i:02}."
        mark=dict(pin=expected_pin,previous=previous,index=i,archive=j["archive"])
        item=rec[key+"json"]
        e=item["event"]
        for stored in (rec[key+"started"],item["marker"],e["ticket"]):
            same(stored,mark)
        same(rec[key+"outer"],dict(marker=mark,started=hashes[key+"started"],
                                   receipt=hashes[key+"json"],returncode=0))
        previous=hashes[key+"outer"]
        s,c,m=e["state"],e["clock"],e["monitor"]
        order=e["side_order"]
        check(sorted(order)==sorted(s),"state receipt fields")
        if g64:
            marker=(" ".join(j["marker"])+"\n").encode() if j["marker"] else b""
            side=marker+b"NATURAL_STATE "+json.dumps({k:s[k] for k in order},
                        separators=(",",":"),allow_nan=False).encode()+b"\n"
        else:
            side=b"K32_COMPLETION "+enc(s)
        check(sha(side)==e["stderr_sha256"],"unmatched child clock receipt")
        check(r["verified"] is True and r["issues"]==[] and r["execution_ok"] is True and
              r["guard"] is e["failure"] is m["fault"] is None and m["post"]=="ok" and
              m["reaped"] is True and r["status"]==c["status"]=="ok","unverified observation")
        same([c["returncode"],r["outer_returncode"],r["returncode"]],[0,0,0])
        same([r["index"],c["index"],j["index"],r["archive"]],[i,i,i,j["archive"]])
        same([r[k] for k in ("arm","n","route","document","repeat")],
             [j[k] for k in ("arm","n","route","document","repeat")])
        same([c[k] for k in ("arm","n","route","binary","prompt_sha256")],
             [j[k] for k in ("arm","n","route","binary","prompt_sha256")])
        binary=plan["build"]["binaries"][j["route"]] if g64 else plan["build"]["binary"]
        check(binary==j["binary"] and c["policy"]=="natural" and
              s["tokens_sha256"]==c["tokens_sha256"]==sha(enc([a[0] for a in c["events"]])[:-1]),
              "observer contract")
        b=bound(s,c,m["exit_seen_ns"])
        wire=f'R {j["arm"]} natural {j["n"]} {j["prompt_sha256"]}\n'
        wire+="".join(f"I {k} {token} {t}\n" for k,(token,t,_,_) in enumerate(c["events"]))
        wire+=f'D {s["count"]} {s["returned_ns"]} {c["cache_rows"]}\n'
        check(sha(wire.encode())==e["wire_sha256"],"wire receipt")
        ticks(c["elapsed_ns"],e["collect_ns"])
        same([e[k] for k in ("before_ns","collect_ns","after_ns")],
             [r[k] for k in ("before_ns","collect_ns","after_ns")])
        check(r["supervision_ns"]==e["before_ns"]+e["collect_ns"]+e["after_ns"],"supervision")
        same([r[k] for k in ("elapsed_ns","launch_to_ready_ns","go_ns","audit_ns","engine_return_ns")],
             [b[k] for k in ("elapsed_ns","launch_to_ready_ns","go_ns","audit_ns","engine_return_ns")])
        same([r["launch_to_exit_seen_ns"],r["launch_to_wire_drain_ns"],r["engine_ttft_ns"],
              r["engine_last_ns"],r["launch_to_visible_ns"],r["received"]],
             [m["exit_seen_ns"],c["host_drain_ns"],s["first_ns"],s["last_ns"],c["visible_ns"],s["count"]])
        if g64:
            same(r["through_audit_ns"],s["audit_end_ns"])
        else:
            same([r["engine_setup_ns"],r["engine_ready_ns"],r["engine_drained_ns"]],
                 [s["setup_ns"],s["ready_ns"],s["drained_ns"]])
        active=s["active_sha256"] if g64 else s["proof"]["active_kv"]["final"]["sha256"]
        check(active==r["active_sha256"] and s["count"]==j["expected_count" if g64 else "count"]
              and c["cache_rows"]==r["active_rows"]==j["n"]+s["count"]-1,"active extent")
        stopped=c["events"][-1][0] in (151643,151645)
        answer=c["events"][-1][2 if stopped else 3]
        check(r["launch_to_answer_ns"]==answer and (stopped or s["count"]==64),"answer boundary")
        good=r["exact"] is True and c["visible_ns"] is not None
        check(r["outcome"]==(("correct_stop" if good else "wrong_stop") if stopped else
                            ("capped_exact" if good else "capped_wrong")),"unearned stop")
        correct=answer if good and stopped else None
        same(r["launch_to_correct_ns" if g64 else "launch_to_credited_stop_ns"],correct)
        rows.append(dict(index=i,binary=binary,n=j["n"],document=j["document"],arm=j["arm"],
                         mode=j["route"],audit=True,outcome=r["outcome"],launch_to_answer_ns=answer,
                         launch_to_correct_stop_ns=correct,supervision_ns=r["supervision_ns"],**b))
    return finish(kind,expected_pin,expected_evidence,rows)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--natural",nargs=2,metavar=("PUBLISHED_DIR","TRUSTED_INDEX_SHA256"))
    a=p.parse_args()
    result=natural(*bundle(*a.natural)) if a.natural else [forced(k) for k in PUBLIC]
    print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))
