"""K32/V64 physical inventory. Five observation jobs after the sealed K32 smoke."""
from hashlib import sha256
from pathlib import Path
import runpy
import subprocess
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
ADAPTER="742417d2fd427defd417b4ac82481767c925abe52a753b95a22b57745e435330"
GENERATOR="fe1bd5b282ea16fdd89798f1491c7d911ac4b820541687a532ea55bc0d47827c"
CHECKER="15e32955faa8b221a9360186401055dda179e253296f2ffbc0d6535568cffd3e"
CPU="52c4d3b5b865d246b216952d0b2b8567119be3c0d3d67e64c5aefb7606f43f15"
STAGE="c9ca1969b9c8c70b0104e1b07b471cd55cbfc45ce4ece1cfe03fccbc7f097ab5"


def pinned(path,pin):
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("unreviewed source")
    return runpy.run_path(str(path))


R=pinned(HERE.parent/"ProjectSharedReceiverCheck/study.py",ADAPTER)
I=pinned(HERE/"inventory.py",CHECKER)
G=pinned(HERE/"stage.py",GENERATOR)
K,P,S,ROOT,check,encode,digest,bind=(R[k] for k in ("K","P","S","ROOT","check","encode","digest","bind"))
COMMANDS=G["commands"]()
check(G["INDICES"]==I["INDICES"] and
      [c[2:] for c in COMMANDS]==[K["COMMANDS"][j][2:] for j in I["INDICES"]],"command drift")
base_registration=bind(R["registration"],COMMANDS=COMMANDS,STAGE=STAGE,GENERATOR=GENERATOR,HERE=HERE)


def registration(ctx,link,binary):
    plan=base_registration(ctx,link,binary)
    check(digest(R["read"](HERE,"check_native.py"))==CPU,"changed CPU witness")
    check(digest(encode(I["vectors"]()))==I["VECTORS"],"different CPU admission proof")
    return dict(plan,profile="width-inventory",adapter=ADAPTER,checker=CHECKER,cpu=CPU,ledger=I["LEDGER"],
                admission=I["ADMISSION"],vectors=I["VECTORS"],parent_commands=list(I["INDICES"]),
                observation="OS_PROJECT_WIDTH_INVENTORY=1",ack_required=True,
                whole_device_bound_bytes=None,dispatch_authorized=False)


def compare_answer(r,score,name,solo,forced,refs,owners):
    # The forced arms were already checked by the sealed 14-process parent.
    # Each new independent natural control must reproduce that parent's result.
    h=r["cache_sha256"]
    check(forced is False and owners.setdefault(h,name)==name,"cache alias or policy")
    check(score["exact"] and score["stopped"] and score["visible"],"incorrect or invisible task")
    check(r["visible_ns"]<=r["token_times_ns"][1],"late first visible")
    current=(r["ids"],h,r["active_tokens"],score)
    if solo:
        check(name not in refs,"duplicate control")
        refs[name]=current
    else:
        check(refs[name]==current,"fresh control mismatch")


# Keep the ordinary Combined audit for the K32 ledger. Unlike the reverse-order
# trial this preserves both the cancellation and the real denial/release arm.
process=bind(K["process"],service=bind(K["service"],compare_answer=compare_answer))


def audit_process(ctx,p,pin,i,row,prior,seen,refs,owners,data):
    check(type(row["events"]) is list and [e["case"] for e in row["events"]]==COMMANDS[i][6:],
          "order or case drift")
    events=[dict(e) for e in row["events"]]
    receipt=events[0].pop("inventory")
    for event in events:
        R["identity"](p,i,event["case"],event["ids"],event["cache_sha256"])
    result=process(ctx,p,pin,i,dict(row,events=events),prior,seen,refs,owners,data)
    proof=I["verify"](i,events,receipt)
    check(result["retained"]==proof["retained_bytes"] and
          result["deferred"]==proof["deferred"] and
          result["required"]==proof["max_accepted_kv_bytes"],"ledger reconciliation")
    return dict(result,completed_ids=result["emitted"],cancelled_prefix_ids=proof["cancelled_prefix_ids"],
                inventory=proof)


analyze=bind(R["analyze"],audit_process=audit_process)
ERRORS=dict(R["ERRORS"],**{s:s for s in ("admission clock","width observation differs",
    "width inventory or physical charge drift","ledger reconciliation","cache alias or policy")})


def relative(event,start):
    event=K["C"]["relative"](event,start)
    if "inventory" in event:
        for sample in event["inventory"]["samples"]:
            for node in (sample,sample.get("paused")):
                if node is None:
                    continue
                for key in ("at_ns","end_ns"):
                    check(type(node[key]) is int and node[key]>start,"admission clock")
                    node[key]-=start
    return event


def launch(cmd,**kwargs):
    kwargs["env"]["OS_PROJECT_WIDTH_INVENTORY"]="1"
    return K["launch"](cmd,**kwargs)


capture=bind(K["C"]["capture"],relative=relative,subprocess=SimpleNamespace(PIPE=subprocess.PIPE,Popen=launch))


def attest(ctx,args):
    check(args.binary.name=="project-probe" and args.binary.resolve(strict=True)==args.binary,
          "dedicated executable required")
    receipt=G["check"](args.native,args.binary.parent)
    check(digest(encode(receipt))==STAGE and receipt["parent_stage"]==K["STAGE"] and
          receipt["parent_commands"]==list(I["INDICES"]) and receipt["execution"]==K["PROFILE"] and
          receipt["commands"]==COMMANDS,"different stage")
    P["sources"](ROOT,P["LIVE"],P["HOST"])
    return P["inspect"](ctx,args)


class Study(R["Study"]):
    # Inherit the full K32 parent replay, attempt chain and isolated export.
    original=bind(R["Study"].collect,registration=registration,STAGE=STAGE,analyze=analyze,ERRORS=ERRORS)
    step=bind(R["Study"].step,K=dict(K,step=bind(K["step"],capture=capture)),attest=attest,
              analyze=analyze,ERRORS=ERRORS)

    def collect(self,root,pin,ctx):
        p,rows,files,previous,report=self.original(root,pin,ctx)
        report.pop("receiver_a_verified")
        proofs=[r["inventory"] for r in report["runs"]]
        report.update(inventory_verified=report["complete"],admissions=sum(r["admissions"] for r in proofs),
                      samples=sum(r["samples"] for r in proofs),whole_device_bound_bytes=None,
                      dispatch_authorized=False)
        if report["complete"]:
            check([report[k] for k in ("admissions","samples","predictions","cancelled_prefix_ids",
                   "total_delivered_ids","cache_audits","matched_predictions","matched_active_caches")]
                  ==[11,30,189,4,193,9,126,6],"incomplete five-job panel")
        return p,rows,files,previous,report


replay=bind(R["replay"],Study=Study)
main=bind(R["main"],Study=Study,replay=replay,registration=registration,attest=attest,__doc__=__doc__)


if __name__=="__main__":
    try:
        main()
    except (OSError,KeyError,TypeError,ValueError,IndexError):
        raise SystemExit("Inventory registration, parent or evidence rejected.") from None
