"""One owner-approved transition on a data-bound 8K session. Offline replay by default."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
from types import FunctionType

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PROBE=HERE.parent/"ProjectBackgroundProbe"
STAGE="24b302b38d6179ca6f6be5cd3dd9114f5b1216d26d7fbaa17ee7cab02f13b186"
PINS={
    "ProjectLiveCheck/contract.py":"8f6b1bd0bff34bc34646a82c936b8f68e82df7bd4f278ba81ca5fe03b263d2bc",
    "ProjectCombinedCheck/study.py":"48b464c96063e429731c8d1158c402f9bd7f183ff5174d2d5a08300ffe00cb8d",
    "ProjectCombinedCheck/design.py":"36709506a92478426dd73fd4d3c3e444f8e18fca4ef56cee67b39be9563fc9bd",
    "ProjectCombinedCheck/audit.py":"c6793134b02d48e3377b7e8ed0cf9290a2734d0d47c1ed10e648cea10f47376c",
    "ProjectBackgroundProbe/mock.py":"6427d9791903b321dd94e60c8a76503c162d02d99dc3ca0df2526c389188b6e2",
    "ProjectBackgroundProbe/stage.py":"4f0a257e23506bc80e9881c371070ccee1ad124d6e5f1acceb655d5dffbbf983",
    "ProjectBackgroundProbe/BackgroundProbe.swift":"12f175d1d2a16136a05891be418e43bc604b2538b1c998106b784b602d16d8d6",
    "ProjectBackgroundRelease/Release.swift":"55f0f5339bbfd4de88b45f8dbc4809feb5eec2392b2e13d6da98606507708c63",
    "ProjectBackgroundRelease/check.py":"5442eb60290592cb0a76bf02ff3c791b650e000ac9f414fcb72b0c5115e2d52a",
}
for name,pin in PINS.items():
    path=HERE.parent/name
    if path.is_symlink() or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("source changed "+name)
C=runpy.run_path(str(HERE.parent/"ProjectLiveCheck/contract.py"))
G=runpy.run_path(str(PROBE/"stage.py"))
S,P,D,H=(C[k] for k in ("S","P","D","H"))
check,encode,read,digest=(S[k] for k in ("check","encode","read","digest"))
CMD=["background-release"]
CASES=("agent_a","agent_b","chat_short")
SLOTS=(0,1,2,2,0)
CAP=6144
TIMES="start_ns begin_ns first_ns visible_ns last_ns end_ns".split()
EVENT=set("schema mode n owner_denied clock_ns release_ns released_ns end_ns audited_ns turns checks audits retained_charge_bytes".split())
TURN=set(TIMES)|set("case slot ids prompt_sha256 active_tokens cache_sha256 admission reused prefix_used shared_tokens processed private_bytes allocated_bytes token_times_ns peak_mlx_bytes".split())
PROOF=dict(stale_denied=True,owner_refused=True,replay_denied=True,retained_denied=True,
           retained_callbacks=0,approvals=2)
FILES={"plan.json","started","trace.json","events.jsonl"}


def plan(ctx,binary):
    check(H["receipt"](binary) and binary!="0"*64,"binary pin")
    identity=ctx[0]["registration"](binary)
    anchors=C["study"]["anchors"](ctx,8192)
    data=D["inputs"](ctx,8192)
    controls={}
    for i,name in enumerate(CASES):
        item=anchors["natural-"+name]
        score=S["answer"](ctx,data[name],item["ids"],False)
        check(item["prompt_sha256"]==data[name]["sha256"] and score["visible"] and score["exact"]
              and item["active_tokens"]==data[name]["length"]+len(item["ids"])-1,"invalid natural control")
        controls[name]=item
    return dict(schema=1,command=CMD,n=8192,route="explicit-background-release",host=ctx[0]["classic"]["HOST"],
                binary=binary,checkpoint=identity["checkpoint_sha256"],inputs=identity["inputs_sha256"],
                profile=identity["execution"],sources=STAGE,collector=digest(read(HERE,"study.py")),pins=PINS,
                fixtures={k:digest(v) for k,v in ctx[-1].items()},original=controls,slots=list(SLOTS),
                checks=PROOF,prefix_rows=CAP,deadline_s=640,max_gap_s=1.5,resident_limit_exclusive=12<<30,
                require_ack=True,release_qualified=False,timing_eligible=False)


def attest_source(args):
    root=args.binary.parent
    check(args.binary.name=="project-probe" and args.binary.resolve(strict=True)==args.binary
          and not root.is_symlink(),"dedicated binary only")
    manifest=G["check"](args.native,root)
    check(digest(G["encode"](manifest))==STAGE,"unregistered staged reader")
    return STAGE


def bind(func, **settings):
    return FunctionType(func.__code__,dict(func.__globals__,**settings),func.__name__,func.__defaults__)


def read_plan(ctx,root,pin):
    check(H["receipt"](pin),"missing registration pin")
    raw=read(root,"plan.json",pin)
    p=ctx[0]["parse"](raw)
    check(raw==encode(plan(ctx,p["binary"])),"unknown study")
    return p


def register(ctx,args):
    attest_source(args)
    P["sources"](ROOT,P["LIVE"],P["HOST"])
    raw=encode(plan(ctx,P["inspect"](ctx,args)))
    args.root.mkdir(mode=0o700,parents=True,exist_ok=False)
    with (args.root/"plan.json").open("xb") as f:
        f.write(raw)
    return digest(raw)


def service(ctx,registered,events,ack):
    check(len(events)==1 and type(events[0]) is dict and set(events[0])==EVENT,"expected one event")
    event=events[0]
    fields=ctx[0]["classic"]["fields"]
    fields(event,"release",schema=1,n=8192,mode=CMD[0],owner_denied=True,checks=PROOF)
    data=D["inputs"](ctx,8192)
    check(type(ack) is int and type(event["turns"]) is list and len(event["turns"])==5,"turn count")
    check(all(type(event[k]) is int and 0<event[k]<=ack for k in EVENT if k.endswith("_ns")),"event times")
    audit,expected,active,tails={},{},{},{}
    mapping=previous=peak=matches=0
    allocated=[]
    for i,(slot,turn) in enumerate(zip(SLOTS,event["turns"],strict=True)):
        if i==4:
            check(previous<event["release_ns"]<event["released_ns"],"release before last private replacement")
            previous=event["released_ns"]
            # The chat has its own private reservation. No shared rows survive.
            fields(event,"retained bytes",retained_charge_bytes=tails[2])
            audit.update(after_stale=expected.copy(),after_refusal=expected.copy())
            expected={"2":expected["2"]}
            tails={2:tails[2]}
            active={2:active[2]}
            mapping=0
            audit.update(retained=expected.copy(),after_challenge=expected.copy())
        check(type(turn) is dict and set(turn)==TURN,"turn fields")
        name=CASES[slot]
        ref=registered["original"][name]
        f=data[name]
        shared=0 if slot==2 else CAP
        reused=CAP if slot==1 else 0
        req=D["reservation"](f,shared,slot==0,mapping+sum(tails.values()))
        check(req["required"]<=D["LIMIT"],"unfunded")
        mapping+=req["candidate"]
        tails[slot]=req["tail"]
        active[slot]=(ref["active_tokens"]-shared)*D["ROW"]
        allocated.append(mapping+sum(tails.values()))
        fields(turn,"turn",slot=slot,case=name,admission=req,reused=reused,processed=f["length"]-reused,
               prefix_used=shared,shared_tokens=CAP,allocated_bytes=allocated[-1],private_bytes=sum(active.values()),**ref)
        start,begin,first,visible,last,end=(turn[k] for k in TIMES)
        check(all(type(turn[k]) is int for k in TIMES) and
              previous<start<=begin<first<=visible<=end and first<last<=end<=ack,"turn times")
        stamps=turn["token_times_ns"]
        check(type(stamps) is list and len(stamps)==len(ref["ids"]) and
              all(type(t) is int for t in stamps) and stamps[0]==first and stamps[-1]==last and
              all(a<b for a,b in zip(stamps,stamps[1:])),"callback count or order")
        matches+=len(stamps)
        previous=end
        measured=turn["peak_mlx_bytes"]
        check(type(measured) is int and 0<measured<=48<<30,"MLX peak")
        peak=max(peak,measured)
        expected[str(slot)]={k:ref[k] for k in ("active_tokens","cache_sha256")}
        if i==2:
            audit["before"]=expected.copy()
    audit["final"]=expected
    fields(event,"state and clocks",audits=audit,clock_ns=event["turns"][0]["start_ns"],end_ns=previous)
    check(previous<event["audited_ns"]<=ack,"missing terminal audit")
    return dict(matched_ids=matches,exact_turns=len(SLOTS),distinct_inputs=len(CASES),
                audited_snapshots=len(audit),slot_checks=3*len(audit),reused_tokens=CAP,fresh_seed_reused=0,
                retained_chat_bytes=tails[2],allocation_by_turn=allocated,peak_mlx_bytes=peak,
                terminal_ns=event["audited_ns"],timing_eligible=False,release_qualified=False)


def review(ctx,root,pin):
    names={x.name for x in root.iterdir()}
    check(names==FILES or names==FILES|{"private.stderr"},"unexpected archive entries")
    raw=read(root,"trace.json")
    meta=ctx[0]["parse"](raw)
    keys={"pin","trace","started_ns","ended_ns","elapsed_ns","swap_before","swap_after","ack_ns"}
    check(set(meta)==keys and raw==encode(meta) and set(meta["trace"])==H["TRACE"],"trace shape")
    check(all(type(meta[k]) is int and meta[k]>=0 for k in keys-{"pin","trace"}) and
          0<meta["started_ns"]<meta["ended_ns"],"invalid wall clock")
    result=bind(C["review"],validate=read_plan,CMD=CMD,service=service)(ctx,root,pin)
    trace=meta["trace"]
    times=[0.]+[x["seconds"] for x in trace["samples"]]+[meta["ack_ns"]*1e-9]
    gap=max(b-a for a,b in zip(times,times[1:]))
    return dict(result,max_poll_gap_s=gap,contract_verified=result["signal_eligible"] and gap<=1.5)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("init","capture","replay"))
    parser.add_argument("root",type=Path)
    parser.add_argument("--tokenizer",type=Path,required=True)
    parser.add_argument("--native",type=Path,default=ROOT.parent/"project-combined")
    parser.add_argument("--model",type=Path)
    parser.add_argument("--fixtures",type=Path)
    parser.add_argument("--binary",type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--stamp")
    args=parser.parse_args()
    os.umask(0o077)
    ctx=S["context"](ROOT,args.tokenizer)
    if args.action!="replay":
        check(all((args.model,args.fixtures,args.binary)) and
              os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")==os.getenv("OS_REQUIRE_POWER")=="1",
              "exclusive AC queue required")
        if args.action=="init":
            print(register(ctx,args))
            return
        p=read_plan(ctx,args.root,args.pin)
        check({x.name for x in args.root.iterdir()}=={"plan.json"},"slot already started")
        bind(C["capture"],native=lambda root:attest_source(args),CMD=CMD)(ctx,args,p)
    result=review(ctx,args.root,args.pin)
    stamp=digest(encode(result))
    if args.action=="replay":
        check(args.stamp==stamp,"wrong replay receipt")
    print(json.dumps(dict(result,stamp=stamp),sort_keys=True,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
