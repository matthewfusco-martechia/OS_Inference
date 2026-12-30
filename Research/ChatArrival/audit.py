"""Apply the earlier descriptive 32K thresholds unchanged to both published 8K panels."""
from hashlib import sha256
from pathlib import Path
import runpy,json
HOME=Path(__file__).resolve().parent
TOKENS=8192
PINS={
 "prompt":("8b290d0002c7c02a26420d6a25070c630c702e00e0d7111835848ff68dea516e","efbaa887ce05b5b7e4cead9978f9ad9ce8d17b964ecb59735835de50002bfa33"),
 "generation":("a295f2a548442597000d51632d6072c1dfad20583fbc3193e3390bd8f7510d6d","61557f7cbdef48e79f2493a10e185ec21d49a13fc20b89f1547d4e5d7aba4892")
}
def guard(condition):
    if not condition:raise ValueError("evidence mismatch")
def read(path,h):
    guard(path.resolve(strict=True)==path and path.is_file())
    b=path.read_bytes()
    guard(sha256(b).hexdigest()==h)
    return b
helper=HOME.parent/"ChatBudget/audit.py"
read(helper,"f6c4e5b682859eef6d3b076758d59837780c1e4e4b6d53da3af3392ad5e20c5b")
a=runpy.run_path(str(helper))

def panel(root,phase):
    d=root/("w-"+phase+"-8192-01")
    inventory,review=PINS[phase]
    pins=json.loads(read(d/"index.json",inventory))["files"]
    runs=json.loads(read(d/"verified.json",review))["runs"]
    guard(len(runs)==200)
    pairs=[]
    for i in range(100):
        pair=[]
        for role in range(2):
            idx=i*2+((i%2)^role)
            name=f"{idx:02}.json"
            raw=json.loads(read(d/"data"/name,pins[name]))
            e,=raw["events"]
            r=runs[idx]
            mode=("deadline" if phase=="prompt" else "decode") if role else "alone"
            guard(raw["index"]==idx and e["n"]==TOKENS and r["mode"]==mode and r["exact"]==1+2*role)
            t=a["times"](e,raw["marker"]["preload"],mode)
            guard(t["queue"]==r["queue_ns"] and t["intended"]["visible"]==r["intended_ns"]
                  and t["submitted"]["visible"]==r["submit_ns"])
            pair.append(t)
        pairs.append(pair)
    return pairs

def ceiling(pairs,threshold):
    """Maximum integer limit on the joint sender and pickup wait at fixed service."""
    guard(type(threshold) is int and threshold>0 and len(pairs)==100)
    waits=[]
    for _,item in pairs:
        scheduled=item["intended"]["visible"]
        submitted=item["submitted"]["visible"]
        queued=item["queue"]
        guard(all(type(t) is int for t in (scheduled,submitted,queued))
              and scheduled>=submitted>=queued>=0)
        waits.append((submitted-queued,scheduled-submitted+queued))
    def count(cap):
        return sum(work+min(hold,cap)>threshold for work,hold in waits)
    measured=count(max(h for _,h in waits))
    if measured<=5:
        return {"status":"already_within_limit"}
    if count(0)>5:
        return {"status":"unreachable"}
    # For every measured miss, threshold minus service is the last
    # safe delay. The sixth smallest such allowance determines p95.
    limit=sorted(threshold-work for work,hold in waits if work+hold>threshold)[5]
    guard(limit>=0 and count(limit)<=5<count(limit+1))
    return dict(status="diagnostic_only",cap_ns=limit,at_cap=count(limit),
                one_ns_above=count(limit+1),clipped=sum(h>limit for _,h in waits))

def analyze(pairs,phase):
    guard(len(pairs)==100)
    busy=[b for _,b in pairs]
    # The gap is entirely after visibility. Keep all waits measured from their actual origins.
    result={k:a["compare"](pairs,k) for k in a["CLOCKS"]}
    result["slow_by_order"]=[sum(x["gap"]>a["SLOW"] for x in busy[i::2]) for i in (0,1)]
    result["slow_idle"]=sum(x["gap"]>a["SLOW"] for x,_ in pairs)
    if phase=="prompt":
        result["ages"]=a["ages"](busy)
    for k in a["CLOCKS"]:
        for name in ("visible","stop"):
            base=result[k][name]
            gate=base["threshold_ns"]
            for what in ("queue","sender_and_queue"):
                vals=[b[k][name]-b["queue"]-(b[k]["visible"]-b["submitted"]["visible"] if what!="queue" else 0) for b in busy]
                base[what+"_removed"]={"p95_ns":a["rank"](vals),"misses":sum(v>gate for v in vals)}
    result["arrival_budget"]=ceiling(pairs,result["intended"]["visible"]["threshold_ns"])
    return result

if __name__=="__main__":
    root=HOME.parents[1]/"Review/docs/prefill/project-cycle2/evidence"
    print(json.dumps({k:analyze(panel(root,k),k) for k in PINS},sort_keys=True,separators=(",",":")))
