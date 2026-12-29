"""Single-use G64 m5attnl collective probe and CPU-only replay."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from types import FunctionType
import json
import runpy

HERE=Path(__file__).resolve().parent
RECEIPT="e79f44003ab57d0847085d673641f2dd4e9742404f82a94f0646dbf0e1cb0e08"
MPP={"MPPTensorOpsMatMul2d.h":"2f572492dbdd7328799522fb4dd00094f8d6c59537ed4b7a5734b6725303f1b0",
     "__impl/MPPTensorOpsMatMul2dImpl.h":"7b344600caeca7391f15b113654d77faf99832f445ac23cb764f28d92910bdbb"}


def pinned(name,pin):
    path=HERE/name
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("Changed file "+name)
    return path


JOURNAL=pinned("journal.json",RECEIPT).read_bytes()
meta=json.loads(JOURNAL)
pinned("slab.metal",meta["kernel"])
gen=runpy.run_path(str(pinned("sources.py",meta["generator"])))
PROBE,METHODS,old=(gen[k] for k in ("PROBE","METHODS","old"))
SOURCE=meta["source"]
check,adj,digest,CASES,OBJECTS,ROUNDS=(old[k] for k in
    ("check","adj","digest","CASES","OBJECTS","ROUNDS"))
check(meta["methods"]==METHODS and meta["rounds"]==ROUNDS,"Protocol drift")


def generated(parent):
    f=gen["generate"](parent)
    check(f["manifest.json"]==JOURNAL,"Unregistered source")
    return f


def inherit(fn,**updates):
    # The parent's queue guard, power check, directory creation, limits,
    # event sequence, paired statistics and terminal protocol stay intact.
    env=dict(fn.__globals__,PROBE=PROBE,METHODS=METHODS,RECEIPT=RECEIPT,
             SOURCE=SOURCE,__file__=str(HERE/"schedule.py"),generated=generated)
    return FunctionType(fn.__code__,dict(env,**updates),fn.__name__,fn.__defaults__)


def trace_shape(p):
    d=old["trace_shape"](p)
    d["fp32_words"]=(184*d["slabs"]+66)*128
    return d


_layout=inherit(old["layout"],_layout=inherit(adj["layout"]),trace_shape=trace_shape)


def layout(manifest,executable,objects):
    plan=_layout(manifest,executable,objects)
    return dict(plan,mpp=MPP,scope="Synthetic G64 long full slabs only. Short selector declines, two stock paths.",
        arithmetic="Full BF16 score and FP32 probability products with device K/V. "
                   "K16 ordered comparator, observable FP32 endpoints, unchanged softmax and masked suffix.",
        coverage="All 18 shapes with converter and output checks. FP32 trace for one block of one "
                 "head per shape. Inner MPP operations unobservable. No release or reader authorization.")


stage=inherit(adj["stage"])
_inputs=inherit(adj["inputs"],layout=layout)


def inputs(root):
    # Only registration and execution inspect these public SDK sources.
    headers=Path("/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/"
                 "Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/"
                 "MetalPerformancePrimitives.framework/Headers")
    check(all(digest(gen["read"](headers/key))==pin for key,pin in MPP.items()),"MPP drift")
    return _inputs(root)


register=inherit(adj["register"],inputs=inputs)
run=inherit(old["run"],inputs=inputs)
_totals=inherit(old["totals"])


def totals(rows,indices):
    result=_totals(rows,indices)
    result["scheduled_x2_ns"]=result.pop("staggered_x2_ns")
    return result


def line(raw):
    # Translate exactly one field for the parent parser, after hashing
    # the original raw stream. A stale trial must not parse as a new one.
    event=old["parse"](raw)
    if type(event) is dict and event.get("event")=="trace":
        check("scheduled_diff" in event and "staggered_diff" not in event,"Wrong candidate")
        event["staggered_diff"]=event.pop("scheduled_diff")
    return event


_analyze=inherit(old["analyze"],trace_shape=trace_shape,parse=line,
                 describe=inherit(old["describe"],totals=totals))


def analyze(raw,clock,pin,partial=False):
    result=_analyze(raw,clock,pin,partial)
    if result["first_failure"]:
        observed=result["first_failure"]["observed"]
        if "staggered_diff" in observed:
            observed["scheduled_diff"]=observed.pop("staggered_diff")
    return dict(result,study="direct-visible-slabs",reader_authorized=False,
                scope="Synthetic operator only. 8K observations are stock checks. "
                      "Estimated 32K transfer is conditional, no TTFT or physical footprint measured.")


replay=inherit(old["replay"],layout=layout,analyze=analyze)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest="mode",required=True)
    for name in ("dry","stage","register","run","seal","replay"):
        sub=commands.add_parser(name)
        if name not in ("seal","replay"):
            sub.add_argument("root",type=Path)
        if name not in ("dry","stage"):
            sub.add_argument("out",type=Path)
        if name in ("run","seal","replay"):
            sub.add_argument("--pin",required=True)
        if name=="replay":
            sub.add_argument("--evidence",required=True)
            sub.add_argument("--partial",action="store_true")
    args=p.parse_args()
    if args.mode=="dry":
        generated(args.root.resolve()/"sourcem5attnl")
        print(RECEIPT)
    elif args.mode=="stage":
        print(stage(args.root.resolve()))
    elif args.mode=="register":
        print(register(args.root.resolve(),args.out))
    else:
        if args.mode=="run":
            run(args.root.resolve(),args.out,args.pin)
        report=replay(args.out,args.pin,getattr(args,"evidence",None),
                      args.mode in ("seal","run") or args.partial)
        print(json.dumps(report,indent=2,sort_keys=True,allow_nan=False))
        if not report["complete"] and (args.mode=="run" or
                                       (args.mode=="replay" and not args.partial)):
            raise SystemExit("Stopped pilot. Preserve the receipt.")
