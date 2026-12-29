"""Final synthetic affine test. Verify physically contiguous RHS geometry and arithmetic only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
import time

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"ProjectMatrixNext"
PARENT="81df2e30c45ffc389ed166137eb6927e7801acecafe5459fe0fd081b1295d6d4"
DRIVER="dfb476ffb848a9a234f8bc6dd60e9a363f3aafe603cf430d4f4648092e64d4f0"
# Published synthetic hashes, affine-01/data/records/events.jsonl, row 3.
FIRST=["23a13756d2564893744cdbfe6e54e70272f0a7c4032edf77d9ed40eb113c7114",
       "d75bf675f59da7ac63bed6d276979caf612430a7f245f73391cfebe40e55af9a",
       "6c3ba25365d4f54139763b95da573c314d910d7bf0de8aa18b7ff0baf674bca4",
       "d25d752a20e618338d8416a685c78d56a48fe6a620291b653e3ad58a4227d72f",
       "15192ef6b692d829c68c481804ae3c22db5b7987fc0eeeeee47a88ea7441d307",
       "8d26c4d477573f483feea659b370ce8c5579bfdbf0b6fd81d0f17274fa2b1495"]


def check(ok,why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


old=BASE/"probe.py"
check(old.is_file() and not old.is_symlink() and digest(old.read_bytes())==DRIVER,"parent driver")
P=runpy.run_path(str(old))
check(digest(P["stage_manifest"]())==PARENT,"parent source changed")
read,write,enc,parse,valid=[P[k] for k in ("read","write","enc","parse","valid")]
SHAPES,LIMIT=[P[k] for k in ("SHAPES","LIMIT")]


def replace(text,anchor,new):
    check(text.count(anchor)==1,"source drift")
    return text.replace(anchor,new)


def span(text,first,last,new):
    a=text.index(first)
    b=text.index(last,a+len(first))
    return replace(text,text[a:b],new)


def host():
    text=read(BASE/"probe.mm").decode()
    text=replace(text,"One command per arm, coded inputs in their normal NT layout.",
                 "Contiguous physical RHS, numerical and layout diagnostic only.")
    text=replace(text,"view(Buffer b,MPSDataType t,int rows,int cols,bool transpose)",
                 "bindPlane(Buffer b,MPSDataType t,int rows,int cols)")
    text=span(text,"    if (!transpose) return a;","\n}\n\nstatic bool shape","    return a;")
    known="@["+",".join('@"'+s+'"' for s in FIRST)+"]"
    text=replace(text,'    emit(@{@"inputs":before,',
        '    if (index==0) require([[before arrayByAddingObjectsFromArray:truth] isEqualToArray:'
        +known+'],"affine-01 reference");\n    emit(@{@"inputs":before,')
    text=replace(text,'destinationArray:dst];','destinationArray:dst];\n            emit(@{@"encoded":@YES});')
    text=replace(text,'[cb commit];','[cb commit];\n        if (arm) emit(@{@"submitted":@YES});')
    text=replace(text,"    auto def=[[MPSNDArrayAffine",read(HERE/"repack.inc").decode()
                 +"\n    auto def=[[MPSNDArrayAffine")
    text=span(text,"    args=@[view(x,","    dispatch(1,nil,out16);",'''    const auto classDone=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    emit(@{@"affine":@YES,@"class_ns":@(classDone-bindStart)});
    const auto planesStart=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    args=@[bindPlane(x,MPSDataTypeBFloat16,m,k),bindPlane(denseW,MPSDataTypeUInt4,k,n),
           bindPlane(denseS,MPSDataTypeBFloat16,groups,n),bindPlane(denseB,MPSDataTypeBFloat16,groups,n)];
    dst=bindPlane(out32,MPSDataTypeFloat32,m,n);
    const auto planesDone=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    emit(@{@"views":@0,@"group":@64,@"shape_kn":@[@(k),@(n)],@"shape_gn":@[@(groups),@(n)],
           @"descriptor_ns":@(planesDone-planesStart)});
''')
    text=replace(text,'    require([before isEqualToArray:digests()],"MPS input");',
        '''    require([before isEqualToArray:digests()] && [packedBefore isEqualToArray:packedIdentity()]
            && [truth isEqualToArray:@[hashWords(oracle32),hashWords(oracle16)]],"MPS input");''')
    text=replace(text,'emit(@{@"candidate":','emit(@{@"inputs_unchanged":@YES,@"guards":@YES,@"candidate":')
    text=span(text,"    // A warm pair,","    return true;\n}\n\nstatic void run","")
    check(text.count("dispatch(1,nil,out16);")==1 and text.count("dispatch(0,ref")==2 and
          all(name not in text for name in ["arrayView","transposeDimension","times addObject","sizeof(order)"]),
          "unexpected dispatch, timing or view")
    return text.encode()


def files():
    original=P["files"]()
    # Keep the same eight rows of geometry. This diagnostic has no paired timing loop.
    return dict(original,**{"probe.mm":host(),"layout.h":original["layout.h"].split(b"\n",1)[1]})


def manifest():
    return enc(dict(schema=1,parent=PARENT,driver=DRIVER,local={k:digest(read(HERE/k))
            for k in ("probe.py","repack.inc")},
        staged={**{k:digest(v) for k,v in files().items()},"control.metal":P["METAL"]}))


def stage(folder,pb,mlx):
    kernel=P["material"](pb,mlx)
    raw=manifest()
    folder.mkdir(mode=0o700)
    for name,data in {**files(),"control.metal":kernel,"manifest.json":raw}.items():
        write(folder/name,data)
    return digest(raw)


def plan(binary):
    check(valid(binary),"executable digest")
    return enc(dict(schema=1,study="affine_ndarray_contiguous_final",stage=digest(manifest()),parent=PARENT,
        executable=binary,shapes=SHAPES,ram=48<<30,device=P["DEVICE"],power="AC Power",
        max_seconds=LIMIT,swapouts=0,shader=P["METAL"],
        intent="Second and final attempt. The original view stopped before arithmetic. No speed comparison.",
        layout="UInt4[K,N] low column first. BF16 scale and additive minValue [K/64,N]. No views.",
        decision="Stop on first failure. Require exact inverse, all buffers intact and unmodified inputs, "
                 "packed control witnesses and all ordered FP32 and BF16 output words for every shape."))


def registration(folder):
    check(not folder.is_symlink() and read(folder/"manifest.json")==manifest(),"changed stage")
    for name,pin in parse(manifest())["staged"].items():
        read(folder/name,pin)
    for name,pin in P["HEADERS"].items():
        read(P["SDK"]/name,pin)
    return plan(digest(read(folder/"bench")))


def run(folder,pin):
    check(os.environ.get("OS_CORE_QUEUE")==os.environ.get("OS_LOCAL_M5_QUEUE")=="1","exclusive queue")
    box=folder/"records"
    raw=registration(folder)
    check(not box.is_symlink() and digest(raw)==pin and raw==read(box/"plan.json")
          and {p.name for p in box.iterdir()}=={"plan.json"},"changed or attempted")
    swaps=P["state"]()
    with (box/"events.jsonl").open("xb") as f,(folder/"private.stderr").open("xb") as err:
        t,w=time.monotonic_ns(),time.time_ns()
        proc=subprocess.run(["./bench"],cwd=folder,stdout=f,stderr=err,stdin=subprocess.DEVNULL,timeout=LIMIT)
        elapsed,wall=time.monotonic_ns()-t,time.time_ns()-w
    check(P["state"]()==swaps and registration(folder)==raw,"swapout, host or source drift")
    write(box/"clock.json",enc(dict(pin=pin,elapsed_ns=elapsed,wall_ns=wall,power=["AC Power"]*2,
        swapouts=0,exit=proc.returncode,events=digest(read(box/"events.jsonl")))))


def allocation(m,k,n):
    # Eleven explicit buffers with 256-byte guards on both ends, excluding system allocations.
    raw=k*n//2+4*(k//64)*n
    return dict(extra_payload_bytes=raw,extra_allocated_bytes=raw+3*512,
                explicit_buffer_bytes=2*raw+2*m*k+12*m*n+11*512)


def analyze(events,code):
    check(type(code) is int and -128<code<=255,"exit")
    check(events and enc(events[0])==enc(dict(device=P["DEVICE"],ram=48<<30,source=P["METAL"])),"identity")
    rows=[dict(m=m,k=k,n=n,status="not_run",repack_verified=False,layout_bound=False,
               encoded=False,submitted=False,command_completed=False)
          for m,k,n in SHAPES]
    seen=set()
    j=1
    why=None
    row=None

    def take():
        nonlocal j
        if j==len(events):
            raise StopIteration
        check(type(events[j]) is dict,"event")
        j+=1
        return events[j-1]

    def unique(values,size):
        check(type(values) is list and len(values)==size,"hash count")
        for val in values:
            check(valid(val) and val not in seen,"repeated or malformed hash")
            seen.add(val)

    def setup(event,names):
        for name in names:
            t=event[name]
            check(type(t) is int and 0<=t<LIMIT*10**9,"invalid initialization interval")
            row[name]=t

    phase="control_setup"
    try:
        for i,(m,k,n) in enumerate(SHAPES):
            check(enc(take())==enc(dict(begin=i,m=m,k=k,n=n)),"geometry")
            row=rows[i]
            phase="control"
            ref=take()
            check(set(ref)=={"inputs","oracle","words","witness"} and type(ref["words"]) is int and
                  ref["words"]==m*n and type(ref["witness"]) is int and ref["witness"]==5,"control")
            unique(ref["inputs"],4)
            unique(ref["oracle"],2)
            check(i!=0 or ref["inputs"]+ref["oracle"]==FIRST,"first reference changed")
            row.update(words=m*n,control_witnesses=5)
            phase="inverse_reorder"
            event=take()
            count=dict(new_bytes=k*n//2+4*n*(k//64),code_words=k*n//8,bf16_words=2*n*(k//64))
            check(set(event)==set(count)|{"reordered","alloc_ns","pack_ns","inverse_ns"} and
                  all(type(event[a]) is int and event[a]==b for a,b in count.items()),"repack sizes")
            setup(event,("alloc_ns","pack_ns","inverse_ns"))
            check(row["pack_ns"]>0 and row["inverse_ns"]>0,"no conversion time")
            unique(event["reordered"],3)
            row.update(repack_verified=True,**allocation(m,k,n))
            phase="mps_init"
            event=take()
            check(set(event)=={"affine","class_ns"} and event["affine"] is True,"class")
            setup(event,("class_ns",))
            phase="contiguous_layout"
            event=take()
            check(set(event)=={"views","group","shape_kn","shape_gn","descriptor_ns"} and
                  enc({a:b for a,b in event.items() if a!="descriptor_ns"})==
                  enc(dict(views=0,group=64,shape_kn=[k,n],shape_gn=[k//64,n])),"layout")
            setup(event,("descriptor_ns",))
            row["layout_bound"]=True
            phase="mps_encode"
            check(enc(take())==enc(dict(encoded=True)),"encode event")
            row["encoded"]=True
            phase="cast_or_submit"
            check(enc(take())==enc(dict(submitted=True)),"submit event")
            row["submitted"]=True
            phase="completion_or_guards"
            audit=take()
            check(set(audit)=={"guards","inputs_unchanged","candidate","witness_misses","bad32","bad16","nonfinite"}
                  and audit["guards"] is True and audit["inputs_unchanged"] is True,"output or guards")
            check(all(type(audit[a]) is int and 0<=audit[a]<=m*n for a in ("bad32","bad16","nonfinite"))
                  and type(audit["candidate"]) is list and len(audit["candidate"])==2
                  and all(valid(v) for v in audit["candidate"]),"candidate")
            miss=audit["witness_misses"]
            check(type(miss) is list and all(type(x) is int and 0<=x<5 for x in miss)
                  and miss==sorted(set(miss)) and len(miss)<=audit["bad32"]
                  and audit["nonfinite"]<=audit["bad32"]+audit["bad16"],"witness")
            for index,name in enumerate(("bad32","bad16")):
                check((audit[name]==0)==(audit["candidate"][index]==ref["oracle"][index]),"hash vs mismatch")
            row.update({a:audit[a] for a in ("bad32","bad16","nonfinite","witness_misses")})
            row["command_completed"]=True
            if audit["bad32"] or audit["bad16"] or audit["nonfinite"]:
                check(code==0,"failed checker")
                why=row["status"]="numerical_failure"
                break
            row["status"]="exact"
            phase="between_shapes"
            row=None
        if why is None:
            check(enc(take())==enc(dict(complete=True)) and code==0,"incomplete")
    except StopIteration:
        check(code!=0,"truncated evidence")
        why="stopped_at_"+phase
        if row is not None:
            row["status"]=why
    check(j==len(events),"extra attempt")
    return dict(complete=why is None,all_shapes_exact=why is None,failure=why,exit=code,rows=rows,
                setup_ns=sum(t for r in rows for name,t in r.items() if name.endswith("_ns")),
                timing_study=False,release_qualified=False)


def replay(folder,pin,evidence=None):
    box=folder/"records"
    names=("plan.json","clock.json","events.jsonl")
    check(not box.is_symlink() and {p.name for p in box.iterdir()}==set(names),"archive")
    data={k:read(box/k) for k in names}
    check(digest(data["plan.json"])==pin and plan(parse(data["plan.json"])["executable"])==data["plan.json"],
          "unknown registration")
    stamp=digest(enc({k:digest(v) for k,v in data.items()}))
    check(evidence is None or stamp==evidence,"wrong evidence")
    clock=parse(data["clock.json"])
    t,w,code=clock["elapsed_ns"],clock["wall_ns"],clock["exit"]
    check(type(t) is type(w) is int and 0<t<=LIMIT*10**9 and w>0 and abs(t-w)<500_000_000
          and data["clock.json"]==enc(dict(pin=pin,elapsed_ns=t,wall_ns=w,power=["AC Power"]*2,
              swapouts=0,exit=code,events=digest(data["events.jsonl"]))),"clock")
    result=analyze([parse(l) for l in data["events.jsonl"].splitlines()],code)
    check(result["setup_ns"]<t,"inconsistent setup")
    return dict(result,pin=pin,evidence_sha256=stamp,diagnostic_elapsed_s=t/1e9)


if __name__=="__main__":
    os.umask(0o077)
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["stage","init","run","replay"])
    parser.add_argument("folder",type=Path)
    parser.add_argument("--pbench",type=Path)
    parser.add_argument("--mlx",type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--evidence")
    a=parser.parse_args()
    if a.mode=="stage":
        check(a.pbench and a.mlx,"supply --pbench and --mlx")
        print(stage(a.folder,a.pbench,a.mlx))
    elif a.mode=="init":
        raw=registration(a.folder)
        box=a.folder/"records"
        box.mkdir(mode=0o700)
        write(box/"plan.json",raw)
        print(digest(raw))
    else:
        check(valid(a.pin),"pin required")
        if a.mode=="run":
            check(a.evidence is None,"unseen attempt")
            run(a.folder,a.pin)
        print(json.dumps(replay(a.folder,a.pin,a.evidence),sort_keys=True,allow_nan=False))
