"""One independent retained-chat profile. A complete background-release check is mandatory."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PROBE = HERE.parent/"ProjectRetainedChat"
STAGE = "2cb44321e6ac441625f90bae527850910de90b6d643f5bc3d6368c55a3c00005"
HELPERS = {
    "RetainedHost.swift":"158485d786a1ddeb0a8a78418f3c644f9652710eeb7a59929bffba7920751be9",
    "RetainedReader.swift":"b4e378140712032386924e6508d21a296211a074e288b8c984a8c2f345680743",
    "mock.py":"af2bda316537856a2cfd147296b53ec0178dfd13dc8946793f85cee2fe1a0fee",
    "stage.py":"25e079fb6c0d3504dcdca0f7120e883053c64a09f2fcdaa95a05a3538bf12b32",
}
for name,pin in HELPERS.items():
    path=PROBE/name
    if path.is_symlink() or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("retained source drift "+name)
K = runpy.run_path(str(HERE/"contract.py"))
B,C,H,S = (K[k] for k in ("B","C","H","S"))
P,ROOT,bind = (B[k] for k in ("P","ROOT","bind"))
check,read,digest,encode = (K[k] for k in ("check","read","digest","encode"))
G = runpy.run_path(str(PROBE/"stage.py"))
attest_source = bind(B["attest_source"],G=G,STAGE=STAGE)


def parent(ctx,path,pin,stamp):
    check(H["receipt"](pin) and H["receipt"](stamp),"parent registration")
    result = B["review"](ctx,path,pin)
    check(result["contract_verified"] and digest(encode(result))==stamp,"failed release control")
    return dict(pin=pin,stamp=stamp)


def plan(ctx,binary,profile,source):
    spec=K["design"](profile)
    p=B["plan"](ctx,binary)
    p["execution"]=p.pop("profile")
    p.update(route="private-chat-continuation",profile=profile,command=spec["command"],parent=source,
             sources=STAGE,helpers=HELPERS,previous=K["BASE_PIN"],collector=digest(read(HERE,"study.py")),
             contract=digest(read(HERE,"contract.py")),original=K["controls"](ctx),slots=spec["slots"],
             checks=spec["checks"],layer=spec["layer"],ordinal=spec["ordinal"],
             cancellations=[{"turn":i,"after":n} for i,n in spec["cancel"].items()])
    return p


def read_plan(ctx,root,pin,source):
    check(H["receipt"](pin),"registration digest")
    raw=read(root,"plan.json",pin)
    p=ctx[0]["parse"](raw)
    check(raw==encode(plan(ctx,p["binary"],p["profile"],source)),"changed continuation study")
    return p


def register(ctx,args,source):
    attest_source(args)
    P["sources"](ROOT,P["LIVE"],P["HOST"])
    raw=encode(plan(ctx,P["inspect"](ctx,args),args.profile,source))
    args.root.mkdir(mode=0o700,parents=True,exist_ok=False)
    with (args.root/"plan.json").open("xb") as f:
        f.write(raw)
    return digest(raw)


def review(ctx,root,pin,source):
    def validate(c,r,h):
        return read_plan(c,r,h,source)
    cmd=validate(ctx,root,pin)["command"]
    return bind(B["review"],read_plan=validate,CMD=cmd,service=K["service"])(ctx,root,pin)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("init","capture","replay"))
    p.add_argument("root",type=Path)
    p.add_argument("--tokenizer",required=True,type=Path)
    p.add_argument("--control",required=True,nargs=3,metavar=("SOURCE","PIN","STAMP"))
    p.add_argument("--profile",choices=K["MODES"])
    p.add_argument("--model",type=Path)
    p.add_argument("--native",type=Path,default=ROOT.parent/"project-combined")
    p.add_argument("--binary",type=Path)
    p.add_argument("--fixtures",type=Path)
    p.add_argument("--pin")
    p.add_argument("--stamp")
    args=p.parse_args()
    os.umask(0o077)
    ctx=S["context"](ROOT,args.tokenizer)
    source=parent(ctx,Path(args.control[0]),*args.control[1:])
    if args.action!="replay":
        check(all((args.model,args.binary,args.fixtures,args.profile)) and
              os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")==os.getenv("OS_REQUIRE_POWER")=="1",
              "exclusive AC queue required")
        if args.action=="init":
            print(register(ctx,args,source))
            return
        reg=read_plan(ctx,args.root,args.pin,source)
        check(reg["profile"]==args.profile and {x.name for x in args.root.iterdir()}=={"plan.json"},
              "attempt changed or already started")
        bind(C["capture"],native=lambda r:attest_source(args),CMD=reg["command"])(ctx,args,reg)
    result=review(ctx,args.root,args.pin,source)
    stamp=digest(encode(result))
    if args.action=="replay":
        check(args.stamp==stamp,"retained receipt changed")
    print(json.dumps(dict(result,stamp=stamp),indent=2,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
