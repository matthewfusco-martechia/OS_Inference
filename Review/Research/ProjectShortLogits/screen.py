"""One opt-in 26/42-row experiment. CPU replay uses no private source or device."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
from statistics import median
from struct import pack
from types import FunctionType

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"ProjectStandardDecode"
STAGE = "0908fe62b10530ecf96557f8bd891b584aa422ea9f5f594c529418fb98c26920"
PINS = {
    "ProjectStandardDecode/stage.py":"e19178087bab203ca4a680ecaf25e1553e433e75d7ce47cf042a75844e47d69f",
    "ProjectStandardDecode/screen.py":"9b2ef1427596434e1e624ee8fcd34c24f180791c0be6400c2ff99360804813dd",
    "ProjectShortLogits/stage.py":"12f1ecc4ec9b0d2df1b13486b59b47c086cae4bc0365ec9dac35fb1c89ffb555",
    "ProjectShortLogits/attention.mm":"2707b0c666ff72b3bc95740f4d50ba15e82319e2bdff932768f4af4beedb449f",
}
for rel,pin in PINS.items():
    path = HERE.parent/rel
    if path.is_symlink() or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("changed dependency "+rel)
G = runpy.run_path(str(HERE/"stage.py"))
P = runpy.run_path(str(PARENT/"screen.py"))
encode,parse,check,digest,get,valid = [P[k] for k in ("encode","parse","check","digest","get","valid")]
CASES, ORDER, MSL = (G[k] for k in ("CASES","ORDER","SHADER"))


def bind(f,**overrides):
    # Keep the previously registered launcher, timing checks and replay immutable.
    return FunctionType(f.__code__,f.__globals__ | overrides,f.__name__,f.__defaults__)


def plan(binary):
    check(valid(binary),"binary")
    return encode(dict(schema=1,variant="short-rows",stage=STAGE,metal=MSL,executable=binary,
        sources=PINS,driver=digest(get(HERE/"screen.py")),cases=CASES,order=ORDER,batch=40,
        gate="26 rows only. At least 5 ms and 10% off median GPU batches, >=6/8 wins, "
             "positive median paired saving in both orders. Both shapes bit exact. No promotion."))


def registration(root):
    raw=get(root/"manifest.json")
    check(digest(raw)==STAGE,"unexpected manifest")
    for name,pin in parse(raw)["files"].items():
        check(digest(get(root/name))==pin,"unregistered input")
    return plan(digest(get(root/"bench")))


def oracle(q,k):
    # Independent token-major value oracle for uniform scores.
    def word(x):
        bits=int.from_bytes(pack(">f",x),"big")
        return ((bits+32767+((bits>>16)&1))>>16).to_bytes(2,"little")
    h=sha256()
    for row in range(q):
        live=word(1/(k-q+row+1))*(row+1)+bytes(2*(q-row-1))
        for head in range(8):
            h.update((live+word((head+1)/8)*(128-q))*5)
    return h.hexdigest()


def analyze(report):
    check(type(report) is dict and type(report.get("gen")) is int and 17<=report["gen"]<=99,"NAX")
    fixed=dict(schema=1,device="Apple M5 Pro",gen=report["gen"],source=MSL,batch=40)
    check(encode({k:v for k,v in report.items() if k!="rows"})==encode(fixed)
          and type(report.get("rows")) is list and len(report["rows"])==len(CASES),"setup")
    seen=set()
    results={}
    elapsed=0
    for row,(q,k,pitch) in zip(report["rows"],CASES,strict=True):
        expect=dict(q=q,k=k,pitch=pitch,groups=(q+15)//16,blocks=(k+31)//32,
                    compared_bf16=q*40*128*40*19,known=oracle(q,k))
        check(type(row) is dict and set(row)==set(expect)|{"input","oracle","samples"} and
              encode({key:row[key] for key in expect})==encode(expect),"shape or causal witness")
        check(type(row["input"]) is list and len(row["input"])==3,"inputs")
        for value in [*row["input"],row["known"],row["oracle"]]:
            check(valid(value) and value not in seen,"invalid numerical witness")
            seen.add(value)
        samples=row["samples"]
        check(type(samples) is list and len(samples)==len(ORDER),"paired count")
        for s,arm in zip(samples,ORDER,strict=True):
            check(type(s) is list and len(s)==3 and all(type(v) is int for v in s) and
                  s[0]==arm and 0<s[1]<=s[2]<=120_000_000_000,"clock or order")
            elapsed+=s[2]
        groups=[[],[]]
        for i in range(0,len(ORDER),2):
            a,b=sorted(samples[i:i+2])
            groups[ORDER[i]].append(a[1]-b[1])
        votes=sum(t>0 for group in groups for t in group)
        order_delta=list(map(median,groups))
        a,b=[median(g for m,g,_ in samples if m==arm) for arm in (0,1)]
        passed=q==26 and votes>=6 and min(order_delta)>0 and a-b>=5_000_000 and 10*(a-b)>=a
        results[str(q)]=dict(stock_ms=a/1e6,trimmed_ms=b/1e6,saved_ms=(a-b)/1e6,
            saved_pct=100*(a-b)/a,wins=votes,median_saved_by_order_ns=order_delta,
            compared_bf16=expect["compared_bf16"],advance_to_separate_trial=passed)
    return dict(shapes=results,host_measured_ns=elapsed,release_qualified=False,
        scope="Synthetic repeated 40-dispatch attention batches only. No measured prompt latency.")


replay=bind(P["replay"],plan=plan,analyze=analyze)


if __name__=="__main__":
    os.umask(0o077)
    parser=ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="mode",required=True)
    for mode in ("init","run","replay"):
        p=commands.add_parser(mode)
        p.add_argument("root",type=Path)
        if mode!="init":
            p.add_argument("--pin",required=True)
        if mode=="replay":
            p.add_argument("--evidence",required=True)
    args=parser.parse_args()
    if args.mode=="init":
        raw=registration(args.root)
        box=args.root/"records"
        box.mkdir(mode=0o700)
        with (box/"plan.json").open("xb") as f:
            f.write(raw)
        print(digest(raw))
    else:
        check(valid(args.pin),"pin")
        if args.mode=="run":
            check(os.getenv("OS_SHORT_ROWS")=="1" and "MLX_METAL_GPU_ARCH" not in os.environ,"opt-in")
            bind(P["run"],registration=registration)(args.root,args.pin)
        print(json.dumps(replay(args.root,args.pin,getattr(args,"evidence",None)),sort_keys=True))
