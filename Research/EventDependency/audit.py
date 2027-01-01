"""Replay the rejected first dependency and the plane commitments. No execution."""
from hashlib import sha256
from pathlib import Path
import json
import re
import runpy

D = Path(__file__).resolve().parent
PRIOR = runpy.run_path(str(D.parent / "PairedCounters/audit.py"))
S, P = PRIOR["S"], PRIOR["P"]
need, same, whole = S["need"], S["same"], S["whole"]
PIN = "26f57ec774f40f0c0ceafcfc5fda0205e1c1bc6b3434d0e5dcd6e3d207f721f0"
HOST = "2f91096de82960520d3be15419b4a31639b3551ab85968eee3c350ca5d70956f"
PRODUCT = "99c00fb6b28c9eb7f92e4a751e5408cf14a7591e4d6e8b232eabebff0469d24c"
ORDER = ["control","relay","relay","control"]


def evidence():
    earlier = PRIOR["audit"](*PRIOR["evidence"]())
    need(earlier["ordered_gap_ticks"] == 33_349_125 and earlier["adjacent_gap_ticks"] == -1_458
         and earlier["prior_accepted"] is False, "earlier counter probe")
    old, control = S["evidence"]()
    need(S["audit"](old,control)["first_intersection_ticks"] == 1_250, "previous rejection")
    return P["load"](D/"observed.json", PIN), control


def first_edge(points):
    need(type(points) is list and len(points)==2, "pair")
    a,b = points
    try:
        S["strict_edge"](a,b)
    except ValueError as ex:
        need(str(ex)=="dependency 0->1", "invalid interval")
        return b[0]-a[1]
    raise ValueError("no dependency rejection")


def reference(data, control):
    pages = data["reference"]
    need(type(pages) is list and len(pages)==86 and
         all(type(x) is str and re.fullmatch("[0-9a-f]{64}",x) for x in pages), "plane list")
    ledger = "".join(pages).encode("ascii")
    heads = [control["parameters"], control["outputs"]]
    need(len(ledger)==5504 and sha256(ledger).hexdigest()==heads[1] and
         sha256("".join(heads).encode("ascii")+ledger).hexdigest()==data["header"]==
         "2623870804cf04507328f34f3c3902168f69bd806cfb8075f6b4428bd0d4f639", "serial planes")
    outputs = data["windows"]
    need(type(outputs) is list and len(outputs)==4, "four windows")
    size = 0
    for i,w in enumerate(outputs):
        label = f"E198 {i} 30 30 12 12 ".encode()
        count = len(label)+len(ledger)+1
        need(same(w,dict(order=i, path=ORDER[i], commitments=heads, dispatches=68,
             ledger_sha=heads[1],side_bytes=count,waits_signals=[30,30,12,12])), "commitment or order")
        size += count
    need(size==22096 and same(data["wire_bytes"],33020)
         and same(data["returned_matches"],len(outputs)*len(pages)), "wire totals")
    return len(outputs)*len(pages)


def audit(d, control):
    need(same([d[k] for k in ("schema","power","device","order","chunks","layers","decision")],
              [1,"AC","M5 Pro 48 GiB",ORDER,[2048,2048],2,"reject_event_dependency"]), "scope")
    need(same(d["claims"],dict.fromkeys(["timing","promote","model","ordering_bug","quality",
         "acceptance_grant","final_sample","whole_request","arithmetic_pass","executed_concurrently"],False)), "claims")
    b = d["setup"]
    P["admission"](b)
    need(same([b["guards"],b["commands"],b["exits"],b["stable_ns"]],[9,1,[0,0,0],300030207709])
         and b["source"]==HOST and b["original"]==S["SOURCE"] and b["program"]==PRODUCT
         and b["libraries"]==list(control["libraries"])+[S["RELAY"]], "build")
    t = d["trial"]
    P["admission"](t["load_through_last_check"])
    need(same(t["stable_ns"],300035054000) and t["full_swap_coverage"] is False, "partial run")
    a, m = t["ages_ns"], t["samples"]
    need(len(a)==len(m)==12 and all(whole(x,1,19_999_999_999) for x in a)
         and all(0<y-x<=1_500_000_000 for x,y in zip([0]+a,a))
         and all(whole(x,1,(12<<30)-1) for x in m) and
         same(max(m),t["sampled_high"]) and max(m)==2707376528, "memory samples")
    need(t["events"]==["R","startup","G"]+["poll"]*11+["D"] and
         same(d["exits"],dict(child=2,supervisor=1,wrapper=1,diagnostic=0,
              acceptance=None,contained=True,snapshots=2)), "no release")
    matches = reference(t,control)
    gap = first_edge(t["relative_ticks"])
    need(same(t["relative_ticks"],[[0,422792],[421417,13963750]]) and
         t["first_edge"]==["pre_norm","q"] and same(t["gap_ticks"],gap) and gap==-1375 and
         t["reason"]==f"cut 0->1, limiting edge 0->1, signed ticks {gap}", "first rejection")
    return dict(decision=d["decision"],signed_ticks=gap,digest_matches=matches,
                timing=False,advance=False,partial_high=max(m))


if __name__=="__main__":
    print(json.dumps(audit(*evidence()),sort_keys=True))
