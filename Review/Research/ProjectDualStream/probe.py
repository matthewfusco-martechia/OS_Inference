"""M5 packed FFN concurrently eligible with the next chunk's causal attention."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"ProjectDeviceMatrix"
ROOT = HERE.parents[1]
PROBE = "dualstreamprobe"
PINS = {
    "probe.py":"8d3bb437b03b56b943034ffeefc602645aedf76e47449dc7bc95c90500cc0176",
    "Bench.swift":"a626e6d190455ab1dc087302be932bef9c018292b29c8d81f49c8f10843be321",
    "DeviceMatrix.swift":"a42b374c9c2784d95f8715ce710e0fcb2ca5e8265d96d0091387b055d207e661",
    "device.metal":"0b7951ca1675bb41bc767d380bcdc448c3eb1b00e0d76256d944e96970437f89",
    "evidence/mtx-02/records/samples.jsonl":"30e04af176712977ab7e7341ccd07682cf813927f34c9ac9fc21835e7b11ca9c",
}
BRIDGE = {
    "M5AttentionNext.swift":"448110f13d96adc574afba2fd96dda55f20c9c44b70b91c17af007d4b78f29dd",
    "M5AttentionNextSource.swift":"7f15d58f1b7c5bd3102eec0241b3c75833956e56d8e2787415ee6851f2a2e040",
}
GEN = "scripts/first_read/M5AttentionNextBench.swift"
GEN_PIN = "8b195731cd16105ad11fe36719306ac0155d6cd270322bb90ed3f090fe2699cf"
for name,pin in PINS.items():
    path = BASE/name
    if path.is_symlink() or not path.is_file() or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("Changed control "+name)
base = runpy.run_path(str(BASE/"probe.py"))
check,read,encode,digest,parse = [base[k] for k in ("check","read","encode","digest","parse")]
read(HERE/"budget.py","7d07eb03a0c7eaf61c9b046b4b025412be7a46a61e121eae2fdcde63259c7c63")
budget = runpy.run_path(str(HERE/"budget.py"))
BUDGET = budget["report"]()
check(BUDGET==parse(read(HERE/"budget.json","6dc623b0b8af3483df98c097fca5488405b0c74b1b2a9a95556e4f434bdb3dda")),
      "Budget drift")
BUILD = base["BUILD"].replace(b"bin=devicematrix",b"bin=dualstreamprobe")
PROOFS = [parse(line) for line in read(BASE/"evidence/mtx-02/records/samples.jsonl").splitlines()]
check(len(PROOFS)==12 and BUILD.count(b"bin=dualstreamprobe")==1,"Unexpected ABI")
SHAPES = budget["SHAPES"]
CASES = [(l,n,j) for l in budget["LAYERS"] for n,w in SHAPES.items() for j in range(1,n//w,2)]
ORDER = [1,2, 1,2, 2,1, 2,1, 1,2, 2,1, 1,2, 1,2, 2,1]
TIMEOUT = base["TIMEOUT"]


def bench():
    loader = base["local_files"]()["Bench.swift"].split(b"// The stager prepends")[0]
    src = read(ROOT/GEN,GEN_PIN)
    fixture = src[src.index(b"        let seed = 27 + start + n"):src.index(b"        func output(")]
    body = read(HERE/"Pair.swift")
    slot = b"        // @HISTORY_INPUT"
    check(b"@main" not in loader and b"struct Failure:" in loader and body.count(slot)==1 and
          fixture.count(b"AttentionFailure(")==1 and fixture.count(b"dequantized(")==1,
          "Changed fixture")
    return loader+body.replace(slot,fixture.replace(b"AttentionFailure(",b"Failure("))


def manifest():
    original = base["manifest"]()
    files = dict(base["CONTROL"],**BRIDGE)
    files.update({"Pair.swift":digest(bench()),"build.sh":digest(BUILD)})
    return dict(original,staged=files,frozen=PINS,geometry={GEN:GEN_PIN},evidence=budget["PINS"],
                local={k:digest(read(HERE/k)) for k in ("Pair.swift","budget.py","budget.json","probe.py")})


def generated(root):
    parent = base["generated"](root)
    files = {k:parent[k] for k in base["CONTROL"]}
    files.update({k:read(root/"sourcem5attnl"/k,v) for k,v in BRIDGE.items()})
    files.update({"build.sh":BUILD,"Pair.swift":bench()})
    meta = manifest()
    check(meta["staged"]=={k:digest(v) for k,v in files.items()},"Unexpected stage digest")
    files["manifest.json"] = encode(meta)
    return files


def layout(executable):
    check(base["is_hash"](executable),"Invalid binary")
    return dict(schema=1,stage=manifest(),objects=base["deps"]()[0],executable=executable,
                study="one GPU stream vs two at a single dependency cut",
                device=base["DEVICE"],ram_bytes=48<<30,cases=CASES,order=ORDER,warmup_pairs=1,
                timeout_s=TIMEOUT,power="AC Power",swapouts=0,paired_cost=BUDGET,
                branches=["full FFN of preceding even chunk","conversion and attention of odd chunk"],
                clock="synchronized host ns from graph construction to both streams drained",
                advance="Both lengths exact, >=3% exclusive wait proxy, >=2/3 shape wins and "
                        ">=2/3 layer wins, both arm orders faster, peak increments within allowance",
                scope="Synthetic operands and real FFN weights. Does not include cache append or layer reorder.")


def expected(case):
    layer,n,j = case
    w = SHAPES[n]
    start = w*j
    m = min(w,n-1-start)
    ref, = [r for r in PROOFS if (r["layer"],r["m"])==(layer,w)]
    return dict(model="Qwen3-14B",device=base["DEVICE"],ram_bytes=48<<30,
                n=n,layer=layer,start=start,m=m,width=w,capacity=((n+64+1024+511)//512)*512,
                route="m5extended" if n==8192 else "m5attnl",seed=27+start+n,
                weights=list(ref["weights"]),input=ref["input"],ffn=ref["refs"][3],
                kv_words=2*(start+m)*8*128,output_words=(w+m)*5120,word_errors=0,guards=3)


def twice_median(times):
    check(len(times)>0 and len(times)%2==0,"Invalid group")
    t = sorted(times)
    midpoint = len(t)//2
    return t[midpoint-1]+t[midpoint]


def inspect(row,case):
    fields = expected(case)
    check(type(row) is dict and set(row)==set(fields)|{"attention","samples"} and
          encode({k:row[k] for k in fields})==encode(fields) and base["is_hash"](row["attention"]),
          "Wrong control, shape or output")
    samples = row["samples"]
    check(type(samples) is list and len(samples)==len(ORDER),"Missing trial")
    for entry,arm in zip(samples,ORDER):
        check(type(entry) is list and len(entry)==3 and all(type(i) is int for i in entry)
              and entry[0]==arm and 0<entry[1]<TIMEOUT*10**9 and 0<=entry[2]<=48<<30,
              "Timing, memory or stream mismatch")
    pairs = [samples[i:i+2] for i in range(2,len(samples),2)]
    def med(first=0):
        return [twice_median([ns for pair in pairs if not first or pair[0][0]==first
                              for a,ns,_ in pair if a==arm]) for arm in (1,2)]
    return dict(layer=case[0],n=case[1],j=case[2],work_ops=budget["ops"](case[1],case[2]),
                twice_median_ns=med(),one_first=med(1),two_first=med(2),
                pairs_won=sum(sorted(p)[1][1]<sorted(p)[0][1] for p in pairs),
                growth=[max(b for a,_,b in samples if a==arm) for arm in (1,2)],
                total_ns=sum(s[1] for s in samples),output_words=fields["output_words"],
                kv_words=fields["kv_words"])


def analyze(rows,n):
    selected = [r for r in rows if r["n"]==n]
    plan = BUDGET[str(n)]
    check(len(selected)==3*n//SHAPES[n]//2,"Coverage")
    def sums(key,group):
        return [sum(r[key][i] for r in group) for i in (0,1)]
    old,new = sums("twice_median_ns",selected)
    wins = sum(r["twice_median_ns"][1]<r["twice_median_ns"][0] for r in selected)
    per_layer = [sums("twice_median_ns",[r for r in selected if r["layer"]==l]) for l in budget["LAYERS"]]
    orders = [sums(k,selected) for k in ("one_first","two_first")]
    growth = [max(r["growth"][i] for r in selected) for i in (0,1)]
    layer_wins = sum(t<c for c,t in per_layer)
    span = plan["window_ns"]
    exclusive = plan["selected_exclusive_ns"]
    passed = (100*(old-new)*exclusive>=3*old*span and 3*wins>=2*len(selected) and layer_wins>=2
              and all(t<c for c,t in orders) and max(growth)<=plan["max_mlx_growth_bytes"])
    work = sum(r["work_ops"] for r in selected)
    return dict(cases=len(selected),pairs_won=sum(r["pairs_won"] for r in selected),pairs=8*len(selected),
                wins=wins,layer_wins=layer_wins,saved_pct=100*(old-new)/old,
                order_saved_pct=[100*(c-t)/c for c,t in orders],
                sum_median_ms=[t/2e6 for t in (old,new)],pair_useful_tops=[2*work/1000/t for t in (old,new)],
                exclusive_wait_saved_pct=100*(old-new)*exclusive/(old*span),
                threshold_pct=plan["min_paired_saving_pct"],peak_mlx_growth_bytes=growth,
                max_mlx_growth_bytes=plan["max_mlx_growth_bytes"],passed=passed)


def summarize(raw,clock,pin):
    check(type(clock) is dict and set(clock)=={"samples_sha256","registration","elapsed_ns","wall_ns",
          "start_power","end_power","swapouts"} and clock["samples_sha256"]==digest(raw)
          and clock["registration"]==pin and clock["start_power"]==clock["end_power"]=="AC Power"
          and type(clock["swapouts"]) is int and clock["swapouts"]==0
          and all(type(clock[k]) is int and 0<clock[k]<=TIMEOUT*10**9 for k in ("elapsed_ns","wall_ns"))
          and abs(clock["elapsed_ns"]-clock["wall_ns"])<500_000_000, "Unverified or interrupted run")
    lines = raw.splitlines()
    check(len(lines)==len(CASES)==30 and raw.endswith(b"\n"),"Need every case")
    data = [parse(line) for line in lines]
    rows = [inspect(row,case) for row,case in zip(data,CASES)]
    refs = {}
    for row in data:
        key = (row["n"],row["start"])
        check(refs.setdefault(key,row["attention"])==row["attention"],"Attention oracle drift")
    check(len(set(refs.values()))==len(refs)==10 and sum(r["total_ns"] for r in rows)<clock["elapsed_ns"],
          "Wrong seeded outputs or total time")
    result = {str(n):analyze(rows,n) for n in SHAPES}
    return dict(exact=True,eligible_for_release=False,power=clock["start_power"],swapouts=0,
                elapsed_s=clock["elapsed_ns"]/1e9,measured_pairs=len(rows)*8,
                checked_output_words=sum(r["output_words"] for r in rows)*len(ORDER),
                checked_dense_words=sum(r["kv_words"] for r in rows),
                lengths=result,advance=all(v["passed"] for v in result.values()),cases=rows,
                scope="Completed host times. Distinct MLX streams allow overlap without proving physical "
                      "concurrency. Memory increments exclude resident footprint. No request-level result.")


# Bind the frozen safeguards only within this module.
def bind(name,**bindings):
    f = base[name]
    return FunctionType(f.__code__,dict(f.__globals__,PROBE=PROBE,**bindings),f.__name__,f.__defaults__)


inputs = bind("inputs",generated=generated,layout=layout)
stage = bind("stage",generated=generated)
register = bind("register",inputs=inputs)
run = bind("run",inputs=inputs)
replay = bind("replay",layout=layout,summarize=summarize)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode",required=True)
    for name in ("stage","register","run","replay"):
        sub = modes.add_parser(name)
        if name!="replay":
            sub.add_argument("root",type=Path)
        if name!="stage":
            sub.add_argument("out",type=Path)
        if name in ("run","replay"):
            sub.add_argument("--pin",required=True)
        if name=="replay":
            sub.add_argument("--evidence")
    args = parser.parse_args()
    if args.mode=="stage":
        print(stage(args.root.resolve()))
    elif args.mode=="register":
        print(register(args.root.resolve(),args.out))
    else:
        if args.mode=="run":
            run(args.root.resolve(),args.out,args.pin)
        print(json.dumps(replay(args.out,args.pin,getattr(args,"evidence",None)),indent=2,allow_nan=False))
