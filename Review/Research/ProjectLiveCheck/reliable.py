"""Require every aborted sender and claimed foreground job to settle before a retry."""
from argparse import ArgumentParser
import json
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
C = runpy.run_path(str(HERE/"contract.py"))
check,read,digest,encode = (C[k] for k in ("check","read","digest","encode"))
COLLECTOR = "8f6b1bd0bff34bc34646a82c936b8f68e82df7bd4f278ba81ca5fe03b263d2bc"
NATIVE = "e6c43d12eb89116a99e3f28fd76c6e90c22dfab0fde297c3160d03319f3de784"
REV = "a21dc7fac2ce96e5e376af82a3367e11bbeb2167"
VERIFIER = "1f11aa9f1a5ddccbc6b395cd1074140fba2f4a8f9fc202239271eca3e212adb2"
CMD = ["reliable","recovery-8192","contract"]
RECEIPT = HERE.parent/"ProjectPathCheck"/"receipt.py"
HOLD = runpy.run_path(str(RECEIPT))


def checker():
    read(HERE,"contract.py",COLLECTOR)
    read(HERE,"check_reliable.py",VERIFIER)
    return runpy.run_path(str(HERE/"check_reliable.py"))


def plan(ctx,binary,src):
    check(src==NATIVE and C["H"]["receipt"](binary),"unrecognized probe")
    checker()
    lease = ctx[0]["registration"](binary)
    original = C["study"]["anchors"](ctx,8192)
    return dict(schema=1,revision=REV,sources=NATIVE,host=ctx[0]["classic"]["HOST"],binary=binary,
                driver=digest(read(HERE,"reliable.py")),secondary=VERIFIER,collector=COLLECTOR,
                sampler=digest(read(RECEIPT.parent,RECEIPT.name)),
                checkpoint=lease["checkpoint_sha256"],inputs=lease["inputs_sha256"],
                original=[original["natural-"+s] for s in C["SLOTS"]],command=CMD,deadline_s=640,
                hold_until_ack=True,profile="reliable",cap_bytes=640<<20,resident_limit=12<<30,
                purpose="Deny B before opening for each trigger. Throw after claim in four cases. "
                        "Require independent and stable A, B and chat state on recovery.")


def service(ctx,registered,events,ack):
    row, = events
    check(0<row["clock_ns"]<row["end_ns"]<=row["audited_ns"]<=ack,"service outside sampling window")
    refs = registered["original"]
    peer = checker()["verify"](row,refs,CMD[1])
    ctx[0]["classic"]["fields"](peer,"independent verifier",status="verified",producers_stopped=2,
                                faults=4,independent_matches=3,delivered_ids=63)
    check(all(r["after"]=={"0":row["final"]["0"]} and r["idle"] for r in
              row["interruptions"]+row["denials"]),"prior owner modified")
    return dict(secondary=peer,terminal_ns=row["audited_ns"],matched_ids=peer["delivered_ids"],
                stopped_producers=peer["producers_stopped"],settled_faults=peer["faults"],
                matches=peer["independent_matches"],observer_status=[
                    {k:r[k] for k in ("case","parent","child","delivered","stale_denied")} for r in row["interruptions"]],
                scope="Test-only 640 MiB admission ceiling. No service latency or sustained-load claim.")


def bind(name,**extra):
    """Use the fixed earlier collector with the registered command and recovery contract."""
    f = C[name]
    return FunctionType(f.__code__,dict(f.__globals__,CMD=CMD,plan=plan,**extra),name,f.__defaults__)


register = bind("register")
validate = bind("validate")
capture = bind("capture",study=dict(C["study"],receive=HOLD["receive"]))
review = bind("review",validate=validate,service=service)


def replay(ctx,root,pin):
    result = review(ctx,root,pin)
    meta = ctx[0]["parse"](read(root,"trace.json",result["trace_sha256"]))
    HOLD["check_held"](meta["trace"],result["terminal_ns"],meta["ack_ns"])
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("init","capture","replay"))
    parser.add_argument("root",type=Path)
    parser.add_argument("--tokenizer",type=Path,required=True)
    parser.add_argument("--pin")
    parser.add_argument("--stamp")
    parser.add_argument("--native",type=Path,default=C["ROOT"].parent/"project-reliable-interactive")
    for key in ("model","fixtures","binary"):
        parser.add_argument("--"+key,type=Path)
    args = parser.parse_args()
    ctx = C["S"]["context"](C["ROOT"],args.tokenizer)
    if args.action=="init":
        print(register(ctx,args))
        return
    if args.action=="capture":
        capture(ctx,args,validate(ctx,args.root,args.pin))
    report = replay(ctx,args.root,args.pin)
    stamp = digest(encode(report))
    if args.action=="replay":
        check(args.stamp==stamp,"evidence digest")
    print(json.dumps(dict(report,stamp=stamp),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
