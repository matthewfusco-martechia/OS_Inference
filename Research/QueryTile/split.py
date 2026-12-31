"""Union of selected command windows, with and without overlap from outside the selection."""
from decimal import Decimal
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from tile import checked, need

GPU = "Review/scripts/first_read/project_gpu.swift"
AC = "Review/docs/prefill/project-cycle2/evidence/ac-02/verified.json"
CAPTURE = "Review/docs/prefill/project-cycle/evidence/tail-{}/"
PINS = {
    8192: ("94a1f7d35768ddee08c83377cba90f766b0349f494111dc455ad75db50e9e1bd",
           "cbe71362e78b5027d2900c8fb8f16ce2ac741eb7fce25b5cbacbfb11f78bbfcf"),
    32704: ("5e629ce1654be93910fb3d83c765219b0c37794183d2f038941eaa6eb0e2da22",
            "bf67af6f0b51126d654165b5af3e5135bde618fa340bb93788d71370941fadd0"),
}
STAGES = "input qkv cacheWrite expansion attention output post gateUp activation down".split()
GROUPS = dict(projections={1,5,7,9},gate_up={7},ffn={7,8,9},attention={4},joint={1,4,5,7,9})


def union(intervals):
    end = total = 0
    for a,b in sorted(intervals):
        need(type(a) is type(b) is int and 0<=a<b,"GPU interval")
        total += max(0,b-max(end,a))
        end = max(end,b)
    return total


def bounds(commands,selected):
    # Each command is (stage, start, end). Unassigned gaps never enter the numerator.
    all_ns = union((a,b) for _,a,b in commands)
    return (all_ns-union((a,b) for s,a,b in commands if s not in selected),
            union((a,b) for s,a,b in commands if s in selected))


def ns(seconds):
    v = seconds*10**9
    need(int(v)==v>0,"clock precision")
    return int(v)


def profile(n):
    root = CAPTURE.format(n)
    a,b = PINS[n]
    ref = json.loads(checked(root+"verified.json",a),parse_float=Decimal)
    trace = json.loads(checked(root+f"records/dictionary-gpu-{n}.metal.json",b))
    checked(GPU,"fba916f3bd081b74fee7632c85a6ee077afed57257908f3df9cba89c36d716ff")
    rows = trace["rows"]
    need(n==trace["n"]==ref["n"] and len(rows)==ref["commands"] and ref["power"]=="AC Power"
         and ref["matched_predictions"]==64 and trace["dispatch_sampling"] is False,"scope")
    width = 2048 if n==8192 else 2044
    expected = [(c,l,s,min(width,n-1-c*width)) for c in range(n//width) for l in range(39)
                for s in range(10) if not ((c==0 and s==3) or (n==32704 and s==8))]
    need([tuple(r[:4]) for r in rows]==expected,"command order")
    commands = [(r[2],r[7],r[8]) for r in rows]
    total = ns(ref["profile_s"])
    need(union((a,b) for _,a,b in commands)==ns(ref["gpu"]["covered_s"])<=total and
         sum(b-a for _,a,b in commands)==ns(ref["gpu"]["sum_s"]),"clock reconciliation")
    for i,name in enumerate(STAGES):
        runs = [b-a for s,a,b in commands if s==i]
        if runs:
            stage = ref["stages"][name]
            need(len(runs)==stage["count"] and sum(runs)==stage["gpu_ns"],"stage reconciliation")
    return dict(clean_ns=ns(ref["clean_s"]),profile_ns=total,
                exclusive_inclusive_ns={k:bounds(commands,s) for k,s in GROUPS.items()})


def report():
    ac = json.loads(checked(AC,"5949a3f609fa9a44cdb68d84d50999c2856ae08508865abe5427e71c825ed246"),
                    parse_float=Decimal)
    return {n:dict(ac02_mean_s={arm:str(t) for arm,t in ac["lengths"][str(n)]["mean_s"].items()},
                   separate_dictionary=profile(n)) for n in PINS}


if __name__=="__main__":
    print(json.dumps(report(),sort_keys=True))
