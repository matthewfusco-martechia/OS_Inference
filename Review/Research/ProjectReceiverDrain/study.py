"""One registered 32K receiver comparison. Only a supervised operator may collect."""
from argparse import ArgumentParser
from pathlib import Path
import json
import os
import runpy
import shutil
import tempfile


HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE/"audit.py"))
C,S,P,H,G,ROOT,check,read,digest,encode,parse = [
    M[k] for k in ("C","S","P","H","G","ROOT","check","read","digest","encode","parse")]
COUNT = 4


def registration(parent,build):
    G["validate"](build,M["STAGE"])
    ref = parent["plan"]
    require = ("n","device","profile_label","checkpoint_sha256","inputs_sha256","limit","reserve",
               "stop_inclusive","max_tokens","max_rows","fixture_hashes","long_private","ack_required")
    check(build["binary"]!=ref["binary_sha256"],"stock binary cannot report receiver evidence")
    return dict(schema=1,profile="receiver-drain",**{k:ref[k] for k in require},
                source_revision=C["REV"],source_tree=C["NATIVE"],parent=M["PARENT"],
                independent_controls=[0,1,4,5,6,9],build=build,binary_sha256=build["binary"],
                helpers=dict(M["CODE"],**{"ProjectReceiverDrain/"+k:digest(read(HERE,k))
                                           for k in ("study.py","audit.py")}),
                dependencies=P["LIB"],collector=P["HOST"],commands=M["COMMANDS"],arms=M["ARMS"],
                pairs=M["PAIRS"],row_bytes=46080,expected_outcomes=[False,True,True],
                rule=dict(exclusive_bytes=M["LIMIT"],minimum_saved_bytes=M["SAVE"],
                          minimum_windows=dict(b_window=4,private_chunk=3,b_decode=1),
                          max_gap_ns=M["GAP"],max_percent_increase=3,
                          elapsed_terms=list(M["TIMES"]),no_peak_increase=list(M["PEAKS"]),
                          require_zero_pre_active_delta=True,require_stable_noop_cache=True,
                          minimum_cache_drop_bytes=M["SAVE"],minimum_process_drop_bytes=M["SAVE"],
                          minimum_b_drop_bytes=M["SAVE"],require_both_pairs=True),
                clock="Parent events since spawn. receiver_drain since A.clock_ns. final_audit_ns duration.",
                live_authority=False,release_qualified=False)


def registered(root,pin,parent):
    check(H["receipt"](pin),"external plan digest")
    raw = read(root,"plan.json",pin)
    plan = parse(raw)
    check(raw==encode(registration(parent,plan["build"])),"registration or helper drift")
    return plan


def collect(root,pin,parent,ctx=None,count=COUNT):
    plan = registered(root,pin,parent)
    rows = [parse(read(root,f"{i:02}.json")) for i in range(count)]
    report = M["analyze"](parent,plan,pin,rows,ctx)
    files = {f"{i:02}.json":digest(encode(row)) for i,row in enumerate(rows)}
    registry = dict(schema=1,pin=pin,parent=M["PARENT"],files=files,report_sha256=digest(encode(report)))
    return report,registry


def replay(root,pin,stamp,ctx=None):
    """Portable call with independent external pins. Pass ctx for fresh tokenizer scoring too."""
    check(H["receipt"](stamp),"external registry digest")
    root = Path(root)
    raw = read(root,"registry.json",stamp)
    report,registry = collect(root,pin,M["parent"](ctx),ctx)
    check(report["complete"] and raw==encode(registry) and read(root,"verified.json")==encode(report),
          "receipt or report drift")
    check({p.name for p in root.iterdir()}==set(registry["files"])|{"plan.json","registry.json","verified.json"},
          "unexpected archive member")
    return report


def attest(ctx,args,parent):
    check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")==os.getenv("OS_REQUIRE_POWER")=="1"
          and shutil.disk_usage(args.root.parent).free>10<<30,"queue, AC guard or free space")
    check(args.binary.name=="project-probe" and args.binary.resolve(strict=True)==args.binary,
          "dedicated absolute binary")
    C["trusted"](args.native)
    build = G["receipt"](args.native,args.binary.parent)
    G["validate"](build,M["STAGE"])
    check(P["inspect"](ctx,args)==build["binary"],"changed executable")
    check(encode(C["make_plan"](ctx,32704,"screen",parent["plan"]["binary_sha256"]))==encode(parent["plan"]),
          "combined runtime or model differs")
    return build


def create(path,raw):
    with path.open("xb") as f:
        f.write(raw)


def init(args,ctx):
    parent = M["parent"](ctx)
    raw = encode(registration(parent,attest(ctx,args,parent)))
    G["private"](args.root).mkdir(mode=0o700,exist_ok=False)
    create(args.root/"plan.json",raw)
    return digest(raw)


def private_records(root,count):
    P["verify_inputs"](root,count)
    for i in range(count):
        err = root/f"{i:02}.stderr"
        check(err.is_file() and not err.is_symlink() and err.stat().st_size==0,"nonempty private diagnostic")


def step(args,ctx):
    root,i = G["private"](args.root),args.index
    check(type(i) is int and 0<=i<COUNT,"unexpected process")
    parent = M["parent"](ctx)
    plan = registered(root,args.pin,parent)
    private_records(root,i)
    if i:
        collect(root,args.pin,parent,ctx,count=i)
    check(encode(attest(ctx,args,parent))==encode(plan["build"]),"preflight identity")
    # A started but incomplete index must never be silently retried.
    create(root/f"{i:02}.started",(args.pin+"\n").encode())
    row = C["capture"](ctx,args,plan)
    pending = root/f"{i:02}.pending"
    create(pending,encode(row))
    check(encode(attest(ctx,args,parent))==encode(plan["build"]),"postflight identity")
    create(root/f"{i:02}.json",read(root,pending.name,digest(encode(row))))
    pending.unlink()
    private_records(root,i+1)
    report,_ = collect(root,args.pin,parent,ctx,count=i+1)
    return dict(index=i,sha256=digest(encode(row)),result=report["runs"][-1])


def seal(args,ctx):
    root,out,pin = G["private"](args.root),args.out,args.pin
    private_records(root,COUNT)
    report,registry = collect(root,pin,M["parent"](ctx),ctx)
    stamp = digest(encode(registry))
    check(report["complete"] and out.resolve()==out.absolute() and not out.exists(),"new output required")
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        folder = Path(temp)/"receipt"
        folder.mkdir(mode=0o700)
        for name,h in {**registry["files"],"plan.json":pin}.items():
            create(folder/name,read(root,name,h))
        create(folder/"registry.json",encode(registry))
        create(folder/"verified.json",encode(report))
        replay(folder,pin,stamp)
        folder.rename(out)
    return stamp


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    for name in ("init","run","seal","replay"):
        p = sub.add_parser(name)
        p.add_argument("root",type=Path)
        p.add_argument("--tokenizer",type=Path,required=name!="replay")
        if name!="init":
            p.add_argument("--pin",required=True)
        if name in ("init","run"):
            for arg in ("fixtures","model","binary","native"):
                p.add_argument("--"+arg,type=Path,required=True)
        if name=="run":
            p.add_argument("--index",type=int,choices=range(4),required=True)
        elif name=="seal":
            p.add_argument("out",type=Path)
        elif name=="replay":
            p.add_argument("--stamp",required=True)
    args = parser.parse_args()
    os.umask(0o077)
    ctx = S["context"](ROOT,args.tokenizer) if args.tokenizer else None
    if args.action=="replay":
        result = replay(args.root,args.pin,args.stamp,ctx)
    else:
        result = dict(init=init,run=step,seal=seal)[args.action](args,ctx)
    print(encode(result).decode().strip() if type(result) is dict else result)


if __name__=="__main__":
    main()
