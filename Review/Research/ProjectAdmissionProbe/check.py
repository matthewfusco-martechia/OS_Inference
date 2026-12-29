"""Independent observation replay. No engine, tokenizer or device required."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WARM = HERE.parent/"ProjectLiveCheck/check_warm.py"
PIN = "39112c576a3025dea325015d400de665ce0ebf75e93d152d199924d7a4d14411"
if WARM.resolve() != WARM or sha256(WARM.read_bytes()).hexdigest() != PIN:
    raise ValueError("changed warm verifier")
W = runpy.run_path(str(WARM))
check, exact, keys, timeline = (W[k] for k in ("demand","exact","keys","timeline"))
CASES = (("alone",0), ("deadline",250), ("decode",8))
ROW, PAGE = 46080, 16384
MODULES = ("agent_a","agent_b","chat")
ORDER = {
    "alone":    ("a2","r2"),
    "agent_a":  ("a0","a2","r2","s0","r0","a1","r1"),
    "agent_b":  ("a0","r0","a1","a2","r2","s1","r1"),
    "before_b": ("a0","r0","a2","r2","a1","r1"),
    "after_b":  ("a0","r0","a1","r1","a2","r2"),
}


def sizes(v):
    check(type(v) is list and len(v) == 2 and
          all(type(x) is int and 0 < x < (1 << 34) for x in v), "invalid shard sizes")
    return v


def request(n, route, slot):
    """Split the frozen warm ledger into the physical inputs at this call."""
    cap = 6144 if n == 8192 else 30660
    _, ledger = W["I"]["ledger"](n,cap,route,slot)
    published = slot == 1 or (slot == 2 and route in ("before_b","agent_b","after_b"))
    prefix = ((cap + 511)//512)*512*ROW if published else 0
    private = ledger["held"] - prefix - ledger["paused"]
    check(private >= 0, "invalid private ledger")
    q = dict(work=(1,0,3)[slot], prompt=n if slot < 2 else (128 if n == 8192 else 160),
             output=64, shared=cap if slot < 2 else 0, candidate=cap if slot == 0 else 0,
             page=PAGE, prefix=prefix, private=private, flight=ledger["paused"],
             limit=2560 << 20, reserve=2560*ROW)
    k = {key:ledger[key] for key in ("held","candidate","chunk","tail","extra","peak","required")}
    return q, dict(k,accepted=True)


def verify(event, refs, run, marker, shard_bytes):
    """Validate the original event, the unextended warm marker and the ordered new readings."""
    check(type(marker) is dict, "missing receipt")
    warm = dict(marker)
    metrics = warm.pop("metrics",None)
    witness = W["verify"](event,refs,run,warm,"two")
    n, route = event["n"],event["route"]
    check(route in ORDER, "unrecognized service path")
    idx = CASES.index((event["mode"],event["value"]))
    exact(run,f"admission-{n}-{idx:02}","wrong command")
    keys(metrics,"schema page_bytes shard_bytes mapped_bytes samples")
    mapped = [(b+PAGE-1)//PAGE*PAGE for b in sizes(shard_bytes)]
    exact({k:v for k,v in metrics.items() if k != "samples"},
          dict(schema=1,page_bytes=PAGE,shard_bytes=shard_bytes,mapped_bytes=mapped), "mapping mismatch")
    readings = metrics["samples"]
    check(type(readings) is list and len(readings) == len(ORDER[route]), "missing or extra samples")
    baseline,final = warm["before"],warm["after"]
    last,peak = baseline["at_ns"],0  # MLX peak resets after the baseline snapshot.
    vals,needed = {},[]
    for code,s in zip(ORDER[route],readings,strict=True):
        key,slot = code[0],int(code[1])
        job = event[MODULES[slot]]
        keys(s,"slot kind start_ns end_ns active_bytes cache_bytes peak_bytes" +
             (" input decision" if key=="a" else ""))
        exact([s["kind"],s["slot"]],[dict(a="admit",r="return",s="resume")[key],slot],
              "reader boundary or caller differs")
        if key=="a":
            q,k = request(n,route,slot)
            exact([s["input"],s["decision"]],[q,k],"planner input or output changed")
            needed.append(k["required"])
            begin,end = job["begin_ns"],job["opened_ns" if slot<2 else "first_ns"]
        elif key=="r":
            begin,end = job["end_ns"],job["return_ns"]
        else:
            begin,end = event["chat"]["return_ns"],job["resume_ns"]
        timeline(begin,s["start_ns"],s["end_ns"],end)
        timeline(last,s["start_ns"],s["end_ns"],final["at_ns"])
        last = s["end_ns"]
        active,cache,current = (s[k+"_bytes"] for k in ("active","cache","peak"))
        check(all(type(x) is int and 0 <= x <= 51539607552 for x in (active,cache,current)) and
              0 < active <= current <= event["peak_mlx_bytes"] and peak <= current,
              "invalid or regressing MLX counters")
        peak = current
        vals[code] = s
    retained = (512 if idx==0 else 512 + 2*2560)*ROW
    delta = final["active_mlx_bytes"] - baseline["active_mlx_bytes"]
    delivered = route=="alone" if idx==0 else route=="agent_a" and witness["phase"]==(
        "prefill" if idx==1 else "decode")
    return dict(route_observed=delivered, samples=len(readings), mapped_span_bytes=sum(mapped),
                kv_required_max_bytes=max(needed), kv_private_final_bytes=retained,
                final_active_delta_bytes=delta, private_delta_equal=delta==retained,
                active_at_chat_minus_baseline_bytes=vals["a2"]["active_bytes"]-baseline["active_mlx_bytes"],
                cache_at_chat_bytes=vals["a2"]["cache_bytes"],
                flight_at_chat_bytes=vals["a2"]["input"]["flight"],
                peak_rise_across_chat_bytes=vals["r2"]["peak_bytes"]-vals["a2"]["peak_bytes"],
                observed_peak_bytes=peak, allocation_bound_bytes=None)


def linked(raw_files,pin,stamp):
    def load(name,required):
        raw = raw_files[name]
        check(sha256(raw).hexdigest()==required, "wrong file digest")
        return json.loads(raw,object_pairs_hook=W["unique"])

    files = ("00.json","01.json","02.json")
    check(set(raw_files)==set(files)|{"registry.json","verified.json","plan.json"},"wrong archive files")
    reg = load("registry.json",stamp)
    keys(reg,"schema pin files report_sha256")
    exact([reg["schema"],reg["pin"]],[1,pin],"registration link")
    check(set(reg["files"])==set(files),"missing or extra run")
    plan,report = load("plan.json",pin),load("verified.json",reg["report_sha256"])
    n = plan["n"]
    check(type(n) is int and n in (8192,32704) and report["pin"]==pin and
          len(report["runs"])==3 and report["summary"]["complete"] is True,"wrong panel")
    refs = W["references"](ROOT/"docs/prefill/project-cycle/evidence"/f"stop-{n}",n)
    exact(plan["controls"],refs,"unknown controls")
    cmds = [["interactive",f"admission-{n}-{i:02}",m,str(v)] for i,(m,v) in enumerate(CASES)]
    exact([plan[k] for k in ("study","profile","commands","arms","sources")],
          ["admission","observe",cmds,["two"]*3,
           "2b16198b4953cb44f818685a1acc854c3991b2653fe6d40224d509629acf8508"], "unregistered profile")
    out = []
    for i,name in enumerate(files):
        row = load(name,reg["files"][name])
        event, = row["events"]
        exact([row["index"],row["pin"],row["arm"],row["trace"]["command"],row["trace"]["binary_sha256"]],
              [i,pin,"two",cmds[i],plan["binary"]],"wrong launch")
        timeline(row["marker"]["after"]["at_ns"],row["ack_ns"],row["elapsed_ns"])
        fields = verify(event,refs,cmds[i][1],row["marker"],plan["additional"]["shard_bytes"])
        exact(fields,report["runs"][i]["observation"],"summary drift")
        out.append(fields)
    return out


def replay(root,pin,stamp):
    """Small sealed-receipt cross-check only. study.py is the authoritative full replay."""
    root = Path(root).absolute()
    raw = {}
    for path in root.iterdir():
        check(path.name in {"00.json","01.json","02.json","registry.json","verified.json","plan.json"}
              and path.resolve()==path and path.is_file() and path.stat().st_size < 16<<20,"unexpected input")
        raw[path.name] = path.read_bytes()
    return linked(raw,pin,stamp)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pin",required=True)
    parser.add_argument("--stamp",required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.root,args.pin,args.stamp),sort_keys=True))
