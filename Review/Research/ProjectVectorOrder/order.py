"""Test five explicit vector accumulation orders against two published NAX digests."""
from array import array
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
HOT = "docs/prefill/project-cycle/evidence/hot-01/records/"
AC = "docs/prefill/project-cycle2/evidence/ac-02/"
RATES = "Research/ProjectArithmeticRates/report.json"
PINS = {
    "scripts/first_read/project_hot.mm":"10c1d41ab727d7875b47de08a75ca91c9252b78711414ebffa64641e0dfb0b16",
    "scripts/first_read/project_hot.metal":"b03ffee758afb66f8ec96226f54a6a4ff88e1e215ee9546e4e44e965c1a3f443",
    "scripts/first_read/project_hot_stage.py":"039779d64ce8d746cc48c3591125925ca38a9daa70796907d51b21da8f0d8b92",
    HOT+"plan.json":"597a29fd1c5bb1539d33f23aa376c83887c9c0559c2f3ecd897de91ec81f45a2",
    HOT+"trials.jsonl":"42f81032dd5bf0c02a4748e38061c09214ff152dec67caa94fcc354950c75ce8",
    AC+"verified.json":"5949a3f609fa9a44cdb68d84d50999c2856ae08508865abe5427e71c825ed246",
    AC+"summary.json":"5d8b8616897c9a68343413b28c5e03e93ba27d4d154927a8d54f979444a1bac5",
    RATES:"5ed046ab119e0e156fa9cb7f508f1a8eaa93a96c5b47bad2a828762d2eb8f146",
}
SHAPES = {"qk128":(32,128), "proj5120":(64,5120)}
WIDTHS = (1,2,4,8,16)
UINT = struct.Struct("<I")
F32 = struct.Struct("<f")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def pinned(name, root=ROOT):
    path = root/name
    require(path.is_file() and not path.is_symlink(), "Missing "+name)
    raw = path.read_bytes()
    require(sha256(raw).hexdigest()==PINS[name], "Changed "+name)
    return raw


def inputs():
    plan = json.loads(pinned(HOT+"plan.json"))
    for file in PINS:
        if file.startswith("scripts/"):
            require(plan["scripts"][Path(file).name]==sha256(pinned(file)).hexdigest(),"fixture source")
    trials = [json.loads(line) for line in pinned(HOT+"trials.jsonl").splitlines()]
    results = {}
    for name,(n,k) in SHAPES.items():
        spec, = [s for s in plan["settings"]["shapes"] if s["name"]==name]
        result, = [row for row in trials if row["name"]==name]
        require((spec["lhs"],spec["rhs"],spec["accumulator"],spec["m"],spec["n"],spec["k"]) ==
                ("bf16","bf16","fp32",16,n,k) and spec["transpose_rhs"] and
                result["source"]==plan["metal"] and result["device"]==plan["device"]=="Apple M5 Pro",
                "Wrong reference")
        results[name] = result
    return results


def panel(size, left, mixed):
    # Independent reproduction of project_hot.mm's unsigned 32-bit generator.
    out = []
    for i in range(size):
        v = (747796405*(i+1)+(13 if left else 971)) & 0xffffffff
        v = (((v>>16)^v)*2246822519) & 0xffffffff
        v ^= v >> 13
        if mixed:
            word = (v & 0x807f0000) | ((116 + v%15)<<23)
            out.append(F32.unpack(UINT.pack(word))[0])
        else:
            out.append((v%15-7)/8)
    return [out[i:i+32] for i in range(0,size,32)]


def host():
    require(array("f").itemsize==4 and sys.float_info.radix==2 and sys.float_info.mant_dig==53
            and sys.float_info.rounds==1, "Requires IEEE binary32/binary64 round to nearest")
    require(list(array("f",[1+2**-24,1+3*2**-24]))==[1,1+2**-22], "Requires ties to even")


def reduce32(products, repeats):
    """Each width groups adjacent terms *within* K16. Chain group sums in order."""
    register = array("f",[0.0])
    for width in WIDTHS:
        register[0] = 0.0
        for _ in range(repeats):
            for term in products:
                register[0] = register[0]+term
        yield UINT.unpack(F32.pack(register[0]))[0]
        if width<16:
            products = list(array("f",(a+b for a,b in zip(products[::2],products[1::2]))))


def simulate(n,k,mixed):
    host()
    require(k>0 and k%32==0 and k*49<2**24, "Fixture domain")
    a,b = panel(128*32,True,mixed),panel(8*n*32,False,mixed)
    outputs = {w:[] for w in WIDTHS}
    for i,row in enumerate(a):
        for j in range(n):
            products = [x*y for x,y in zip(row,b[i//16*n+j])]
            if mixed:
                values = reduce32(products,k//32)
            else:
                # Multiples of 1/64 with every possible partial sum strictly
                # below 2^24 units. All five orders have this same value.
                exact = UINT.unpack(F32.pack(sum(products)*(k//32)))[0]
                values = [exact]*5
            for w,word in zip(WIDTHS,values):
                outputs[w].append(word)
    return outputs


def bf16(word):
    require(0<=word<2**32 and (word&0x7f800000)!=0x7f800000, "Nonfinite word")
    return (word+0x7fff+((word>>16)&1))>>16


def difference(x,y,n,cast=False):
    require(len(x)==len(y)==128*n,"wrong output geometry")
    count = 0
    first = None
    for index,(a,b) in enumerate(zip(x,y)):
        if cast:
            a,b = bf16(a),bf16(b)
        if a!=b:
            count += 1
            if first is None:
                i,j = divmod(index,n)
                width = 4 if cast else 8
                first = dict(seed=i//16,row=i%16,column=j,
                             serial=f"{a:0{width}x}",candidate=f"{b:0{width}x}")
    return dict(different=count,first=first)


def digest(words):
    return sha256(struct.pack("<"+"I"*len(words),*words)).hexdigest()


def evaluate(name,record):
    n,k = SHAPES[name]
    check = simulate(n,k,False)[1]
    require(digest(check)==record["dyadic"], "Dyadic control failed")
    vectors = simulate(n,k,True)
    results = {}
    for w,words in vectors.items():
        value = digest(words)
        match = value==record["mixed"]
        results[str(w)] = dict(fp32_sha256=value, matches_nax_fp32_digest=match,
                               min_fp32_differences_vs_nax=0 if match else 1,
                               vs_simulated_serial=dict(fp32=difference(vectors[1],words,n),
                                                        bf16=difference(vectors[1],words,n,True)))
    return dict(m=16,n=n,k=k,panels=8,words=len(check),dyadic_sha256=digest(check),
                nax_mixed_fp32_sha256=record["mixed"],nax_difference_counts=None,
                nax_bf16_comparison=None,policies=results)


def budget():
    rates = json.loads(pinned(RATES))
    ac = json.loads(pinned(AC+"verified.json"))
    scenario = json.loads(pinned(AC+"summary.json"))["scenario"]
    require(ac["plan"]==scenario["ac_plan"]==rates["ac_plan"], "Unmatched AC controls")
    report = {}
    for size, row in rates["lengths"].items():
        ref = scenario["lengths"][size]
        require(ac["lengths"][size]["mean_s"]==row["ac_means_s"] and
                ref["current_s"]==row["ac_means_s"]["current"] and
                ref["original_s"]==row["ac_means_s"]["original"],"Unmatched clocks")
        m = int(size)-1
        work = {"proj5120":2*39*m*5120*(2*5120+2*1024+2*17408),
                "down17408":2*39*m*17408*5120,
                "qk_chain4096":39*40*128*m*(m+1),
                "pv_chain4096":39*40*128*m*(m+1)}
        require(work==row["useful_ops"],"Useful counts")
        current = ref["current_s"]
        data = dict(current_s=current, original_s=ref["original_s"])
        for scope in ("combined","projections"):
            ops = sum(v for k,v in work.items() if scope=="combined" or k in ("proj5120","down17408"))
            scenarios = {}
            for target in (30,60):
                goal = ref["original_s"]*(1-target/100)
                entries = []
                for i,share in enumerate(ref["assumed_shares"][scope]):
                    stage = current*share
                    available = goal-(current-stage)
                    require(0<available<stage, "Infeasible finite case")
                    baseline,required = ops/1e12/stage, ops/1e12/available
                    prior = ref["estimates"][str(target)][scope]["required_useful_tops"][i]
                    require(abs(required-prior)<1e-9, "Stage estimate")
                    entries.append(dict(attribution=("inclusive","exclusive")[i],
                                        effective_tops=round(baseline,5),required_tops=round(required,5),
                                        new_resource_tops=round(required-baseline,5),
                                        new_resource_work_pct=round(100*(1-baseline/required),5)))
                scenarios[str(target)] = dict(goal_s=round(goal,9),estimates=entries)
            data[scope] = dict(useful_ops=ops,targets=scenarios)
        report[size] = data
    return report


def replay():
    refs = inputs()
    rows = {name:evaluate(name,r) for name,r in refs.items()}
    matched = [w for w in WIDTHS if all(r["policies"][str(w)]["matches_nax_fp32_digest"]
                                         for r in rows.values())]
    return dict(schema=1,eligible_for_release=False,ordered_widths_matching_both=matched,
                decision="retire these five policies" if not matched else "requires further arithmetic checks",
                shapes=rows,ac_sensitivity=budget(),source_sha256=PINS,
                scope="Only digest mismatches versus archived NAX. Counts compare simulated vector policies. "
                      "Additional rates assume perfect overlap and unchanged primary throughput.")


if __name__=="__main__":
    print(json.dumps(replay(),indent=2,sort_keys=True,allow_nan=False))
