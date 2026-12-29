"""K32 private feedback cancellation. Only step can launch a supervised probe."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import shutil
import signal

HERE = Path(__file__).resolve().parent
PARENT = "742417d2fd427defd417b4ac82481767c925abe52a753b95a22b57745e435330"
ATTRIBUTION = "cd2630aefaf3474e76dd38bfb5103f157b1a7dc8e3fce54bcdc155e4dad3b5e7"
GENERATOR = "d8b29c1f2dbf6c7b6d0e3ff6d1e3f92f9d0d2784d6849282ec979c50fc9e44d9"
STAGE = "0eedd1962b197f0e2d68d8ed4438a7aba7f6c1d1c53985ef9ba40bf39e7b07b5"


def trusted(path,pin):
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("changed late receiver dependency")
    return runpy.run_path(str(path))


R = trusted(HERE.parent/"ProjectSharedReceiverCheck/study.py",PARENT)
Q = trusted(HERE.parent/"ProjectSharedAttribution/review.py",ATTRIBUTION)
K,S,P,H,BASE,ROOT,N,A,B,T = (R[k] for k in "K S P H BASE ROOT N A B T".split())
encode,digest,bind,check = (R[k] for k in ("encode","digest","bind","check"))
K["read"](HERE,"stage.py",GENERATOR)
COMMANDS = [["combined",f"32704-late-{i:03d}",*cmd[2:]] for i,cmd in enumerate(R["COMMANDS"])]
CUT = 23


def reason(cases,forced,controls):
    """Anchor the cutoff in K32-02 and confirm it with actually stopped controls."""
    check(set(controls)==set(forced)=={A,B},"missing roles")
    proof = Q["cancellation"](cases,{"k32":forced})["k32"]
    check(proof["both_canonical"] and proof["same_first_four"] and
          proof["verified_distinguishing_field"]=="private" and
          proof["first_callback_after_feedback"]==CUT and proof["stop_ordinals"]==[28,28] and
          proof["logical_rows_after_feedback"]==N+CUT-1,
          "unjustified cancellation point")
    for name in (A,B):
        ids = controls[name]
        grade = Q["score"](cases[name],ids,False)
        check(grade["literal"] and grade["correct_stop"] and ids==Q["stopped"](forced[name]),
              "natural answer differs from forced prefix")
    first = Q["first_difference"](controls[A],controls[B])
    check(first==proof["first_difference_index"]==CUT-2 and
          all(x[first]==15+int(cases[n]["expected"][-1][0]) and x[:first].count(220)==3 and
              x[first-1]==220 and CUT<len(x)-1 for n,x in controls.items()), "wrong feedback boundary")
    return proof


def parents(ctx,shared,receiver):
    prior = R["Study"](ctx,shared)  # Includes all fourteen shared-key replays.
    folder,pin,stamp = receiver
    p,rows,_,_,report = prior.collect(Path(folder),pin,ctx)
    check(H["receipt"](stamp) and report["stamp"]==stamp and report["complete"] and
          report["contract_verified"] and report["controls_verified"] and report["receiver_a_verified"] and
          not report["failures"] and len(rows)==5 and report["matched_predictions"]==126 and
          report["matched_active_caches"]==6 and report["cancelled_prefix_ids"]==8 and
          [r["receiver"] for r in report["runs"][3:]]==[B,A],"successful receiver parent required")
    link = prior.link
    forced = {n:x["forced"] for n,x in K["controls"](ctx)[0].items() if n in (A,B)}
    proof = reason(S["cases"](ctx,N),forced,{n:rows[j]["events"][0]["ids"] for j,n in enumerate((A,B))})
    return dict(pin=pin,stamp=stamp,binary=p["binary_sha256"],stage=p["stage"],
                shared={k:link[k] for k in ("pin","stamp","stage","binary")}, controls=link["controls"],
                proof=proof,ended_ns=rows[-1]["ended_ns"],
                samples=link["samples"]+[digest(encode(r["trace"]["samples"])) for r in rows],
                callbacks=link["callbacks"]+[digest(encode(e["token_times_ns"])) for r in rows for e in r["events"]])


def registration(ctx,link,binary):
    check(binary!=link["shared"]["binary"],"shared binary reused")
    original = bind(R["registration"], HERE=HERE, PARENT=PARENT, GENERATOR=GENERATOR,
                    COMMANDS=COMMANDS, STAGE=STAGE)(ctx,link,binary)
    return dict(original, profile="late-receiver", cancel_after=CUT, attribution=ATTRIBUTION,
                active_interpretation="logical feedback only", physical_erasure_verified=False)


def transaction(rows,final,elapsed):
    """Use the full observed abort sequence, never a truncated four-ID surrogate."""
    first,second,ticket = rows
    tx = first["contract"]
    check(type(tx) is dict and set(tx)==BASE["CONTRACT"],"missing transaction")
    prior = {str(e["slot"]):final[str(e["slot"])] for e in (first,ticket)}
    check(str(second["slot"]) not in prior and encode(tx["before"])==encode(tx["after"])==encode(prior),
          "changed producer, chat or cancelled receiver")
    values = tx["ids"]
    check(encode(tx["admission"])==encode(second["admission"]) and
          type(values) is list and len(values)==CUT and encode(values)==encode(second["ids"][:CUT]) and
          type(tx["token_times_ns"]) is list and len(tx["token_times_ns"])==CUT,
          "wrong cancelled receiver")
    check(Q["first_difference"](values,first["ids"][:CUT])==CUT-2 and
          all(15<=v<=24 for v in values[-2:]) and not set(values).intersection(S["STOPS"]),
          "unverified private digit or feedback")
    BASE["ordered"]([first["end_ns"],tx["start_ns"],*tx["token_times_ns"],tx["end_ns"],
                     second["start_ns"],second["end_ns"]],"receiver retry order")
    check(encode([tx["removals"],tx["revoked_calls"]])==b"[1,3]\n","revocation coverage")
    BASE["ordered"]([first["done_ns"]+first["final_audit_ns"],tx["revoke_ns"],tx["revoked_ns"],elapsed],
                    "revocation timing")
    return tx["revoked_ns"]


# Bind the receiver's original role-aware ledger, interruption, process, resource,
# attempt and sealing checks in private namespaces. All records stay unchanged.
mode = bind(R["mode"],COMMANDS=COMMANDS)
account = bind(K["D"]["account"],mode=mode)
service = bind(R["service"],COMMANDS=COMMANDS,mode=mode,account=account,transaction=transaction)
original_analysis = bind(R["analyze"],audit_process=bind(K["process"],service=service))


def analyze(ctx,p,pin,rows):
    runs = original_analysis(ctx,p,pin,rows)
    if len(rows)>=3:
        controls = {n:rows[j]["events"][0]["ids"] for j,n in enumerate((A,B))}
        forced = {n:x["forced"] for n,x in K["controls"](ctx)[0].items() if n in (A,B)}
        proof = reason(S["cases"](ctx,N),forced,controls)
        check(proof==p["parent"]["proof"],"fresh ordinal changed")
        seen = set(p["parent"]["callbacks"]) | {
            digest(encode(e["token_times_ns"])) for row in rows for e in row["events"]}
        for info,row in zip(runs[3:],rows[3:],strict=True):
            producer,receiver,chat = row["events"]
            tx = receiver["contract"]
            signature = digest(encode(tx["token_times_ns"]))
            check(signature not in seen and info["required"]==1805<<20 and
                  info["retained"]==36352*48640,"duplicate abort clock or wrong allocation")
            seen.add(signature)
            check(tx["ids"]==controls[receiver["case"]][:CUT] and
                  tx["ids"]!=controls[producer["case"]][:CUT],"unverified private digit or feedback")
            info.update(cancelled_prefix_ids=len(tx["ids"]), cancelled_ids_sha256=digest(encode(tx["ids"])),
                        first_private_delivery=CUT-1,feedback_delivery=CUT,
                        logical_rows_through_feedback=N+CUT-1,aborted_cache_observed=False)
    return runs


ERRORS = dict(R["ERRORS"],**{k:k for k in ("unverified private digit or feedback",
              "duplicate abort clock or wrong allocation","fresh ordinal changed")})


def attest(ctx,args):
    G = trusted(HERE/"stage.py",GENERATOR)
    check(args.binary.name=="project-probe" and args.binary.resolve(strict=True)==args.binary,
          "dedicated executable required")
    receipt = G["check"](args.native,args.binary.parent)
    check(digest(encode(receipt))==STAGE and receipt["parent_stage"]==R["STAGE"] and
          receipt["cancel_after"]==CUT and receipt["execution"]==K["PROFILE"] and
          receipt["commands"]==G["commands"]()==COMMANDS,"different stage")
    P["sources"](ROOT,P["LIVE"],P["HOST"])
    return P["inspect"](ctx,args)


class Study(R["Study"]):
    def __init__(self,ctx,shared,receiver):
        self.ctx = ctx
        self.link = parents(ctx,shared,receiver)

    _collect = bind(R["Study"].collect,registration=registration,analyze=analyze,ERRORS=ERRORS,STAGE=STAGE)
    step = bind(R["Study"].step,attest=attest,analyze=analyze,ERRORS=ERRORS)

    def collect(self,root,pin,ctx):
        result = self._collect(Path(root),pin,ctx)
        doc = result[-1]
        doc["parent"]["shared"] = self.link["shared"]
        doc.update(ordinal_proof=self.link["proof"], cancel_after=CUT,
                   feedback_verified=doc["complete"], feedback_scope="logical decode dependency",
                   aborted_cache_observed=False, physical_erasure_verified=False)
        return result


def replay(folder,pin,stamp,tokenizer,shared,receiver):
    ctx = S["context"](ROOT,Path(tokenizer))
    report = Study(ctx,shared,receiver).collect(folder,pin,ctx)[-1]
    check(H["receipt"](stamp) and report["stamp"]==stamp and
          (report["complete"] or report["failures"]),"wrong stamp or incomplete")
    return report


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("init","step","partial","seal","replay"))
    cli.add_argument("root",type=Path)
    cli.add_argument("--tokenizer",type=Path,required=True)
    for key in ("shared","receiver"):
        cli.add_argument("--"+key,nargs=3,required=True,metavar=("DIR","PIN","STAMP"))
    cli.add_argument("--native",type=Path,default=ROOT.parent/"project-combined")
    for key in ("binary","fixtures","model","out"):
        cli.add_argument("--"+key,type=Path)
    cli.add_argument("--index",type=int,choices=range(5))
    cli.add_argument("--pin")
    cli.add_argument("--stamp")
    args = cli.parse_args()
    os.umask(0o077)
    if args.action=="replay":
        report = replay(args.root,args.pin,args.stamp,args.tokenizer,args.shared,args.receiver)
    else:
        ctx = S["context"](ROOT,args.tokenizer)
        study = Study(ctx,args.shared,args.receiver)
        if args.action in ("init","step"):
            check(os.getenv("OS_REQUIRE_POWER")==os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1"
                  and args.model and args.binary and args.fixtures and shutil.disk_usage(args.root.parent).free>10<<30,
                  "exclusive AC queue and explicit inputs required")
            if args.action=="init":
                raw = encode(registration(ctx,study.link,attest(ctx,args)))
                args.root.mkdir(mode=0o700,exist_ok=False)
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
        raise SystemExit("Late receiver registration, parent or evidence rejected.") from None
