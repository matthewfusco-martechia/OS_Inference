"""Stock and one-shot pitch in one binary per length. No timing or dispatch qualification."""
from hashlib import sha256
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
STAGE = "a2643247d991a672a83d31d7d263d972d800da7e2292ef47512f5109dcb69cf6"
PARENT = "b94b2be873e89fd4c0e855db27679e0aaff5bc75be67b0ce9d2d56606f2ab584"
GEOMETRY = "11f0d9b7947094f731e638345d7992187d5a8fa40c55aef66aa8982249926882"


def load(p,pin):
    if p.resolve()!=p or sha256(p.read_bytes()).hexdigest()!=pin:
        raise ValueError("Frozen dependency changed")
    return runpy.run_path(str(p))


S = load(HERE/"stage.py",STAGE)
T = load(S["PARENT"]/"study.py",PARENT)
G = load(HERE/"geometry.py",GEOMETRY)
bind = S["bind"]
check,same,put,digest,enc = (T[k] for k in ("check","same","put","digest","enc"))
JOBS = [name for name in T["JOBS"] if "-current-" in name for _ in range(2)]
ARMS = [0,1,1,0]*2
FIELDS = T["FIELDS"] | set("tight_request tight_decision page_bytes aligned_planes prompt_offset active_offset".split())
side = bind(T["side"],S=S,FIELDS=FIELDS)
previous_validate = bind(T["validate"],side=side,FIELDS=FIELDS)


def limits(n,tight):
    return G["model"](n)["tight" if tight else "stock"]


def registration(build):
    plan = bind(T["registration"],S=S,STAGE=STAGE,JOBS=JOBS,HERE=HERE)(build)
    for j,arm in zip(plan["jobs"],ARMS):
        expected = limits(j["n"],0)
        check(j["arm"]=="current" and j["pitch"]==expected["pitch"] and
              j["allocated"]==expected["allocated"] and j["marker"],"wrong AC route")
        config = limits(j["n"],arm)
        j.update(tight=arm,pitch=config["pitch"],allocated=config["allocated"],stock_pitch=expected["pitch"])
    plan["code"].update(timed_study=PARENT,geometry=GEOMETRY)
    return dict(plan,study="fresh-g64-one-shot-capacity-v1",observer_parent=S["T"]["STAGE_PIN"],
                reservation_flag="OS_TIGHT_CACHE",arms=ARMS,protected_chat_bytes=G["CHAT"],
                planner_limit=G["CEILING"],adaptive_authority=False,allocation_bound_bytes=None)


def marker(pin,previous,i):
    return dict(pin=pin,previous=previous,index=i,archive=JOBS[i],tight=ARMS[i])


def validate(event,j,previous,end):
    a = event["state"]
    decision = a["tight_decision"]
    check((a["tight_request"],decision) in ((0,0),(1,1),(1,2),(2,2)),"decision")
    observed = limits(j["n"],decision==1)
    # A stock bypass gets checked at its actual pitch and then stops the pilot.
    actual = dict(j,pitch=observed["pitch"],allocated=observed["allocated"])
    row,end = previous_validate(event,actual,previous,end)
    check(a["aligned_planes"]==240 and a["page_bytes"]==G["PAGE"] and
          a["prompt_offset"]==j["n"] and a["active_offset"]==a["active_rows"]==observed["active_rows"] and
          a["active_bytes"]==observed["active"] and observed["kv_margin"]>=0,"capacity or cursor")
    if a["tight_request"]!=j["tight"] or decision!=j["tight"]:
        row["issues"].append("stock_bypass" if decision==2 else "unexpected_reservation")
    row.update(tight_request=a["tight_request"],tight_decision=decision,pitch=observed["pitch"],
               aligned_planes=a["aligned_planes"],active_offset=a["active_offset"],
               protected_chat_bytes=G["CHAT"],projected_kv_bytes=observed["projected_kv"],
               sampled_peak_bytes=event["process"]["sampled_peak_bytes"],
               lifetime_rss=event["peak_rss"],reported_footprint_peak=event["footprint"])
    return row,end


def review(root,pin,pending=False):
    plan,files,doc = bind(T["review"],registration=registration,validate=validate,marker=marker)(root,pin,pending)
    pairs = []
    for i in range(0,len(doc["rows"])-1,2):
        group = doc["rows"][i:i+2]
        if any(x["issues"] for x in group):
            continue
        stock,tight = sorted(group,key=lambda x:x["tight_decision"])
        x,y = plan["jobs"][i:i+2]
        check(x["binary"]==y["binary"] and x["archive"]==y["archive"] and
              stock["tight_decision"]==0 and tight["tight_decision"]==1 and
              stock["active_bytes"]==tight["active_bytes"] and
              stock["allocated_bytes"]-tight["allocated_bytes"]==45<<20,"unmatched controls")
        fields = ("sampled_peak_bytes","lifetime_rss","reported_footprint_peak")
        pairs.append(dict(archive=x["archive"],route=x["route"],first_tight=bool(x["tight"]),
                          matched_ids=64,aligned_planes_per_arm=240,active_bytes=stock["active_bytes"],
                          stock_pitch=stock["pitch"],tight_pitch=tight["pitch"],saved_capacity_bytes=45<<20,
                          stock_with_chat=stock["projected_kv_bytes"],tight_with_chat=tight["projected_kv_bytes"],
                          tight_minus_stock_observed={k:tight[k]-stock[k] for k in fields}))
    return plan,files,dict(doc,pairs=pairs,allocation_bound_bytes=None,persistent_use=False)


def capture(tmp,cli,model,j,previous,state,base):
    def measure(tmp,cli,env,base,j,previous,state):
        return T["measure"](tmp,cli,dict(env,OS_TIGHT_CACHE=str(j["tight"])),base,j,previous,state)
    return bind(T["capture"],side=side,measure=measure)(tmp,cli,model,j,previous,state,base)


launch = bind(T["launch"],S=S,review=review,validate=validate,marker=marker,capture=capture)
seal = bind(T["seal"],review=review)


def init(a):
    root = a.folder
    check(root.resolve()==root and root.is_absolute() and not root.exists(),"new absolute folder")
    base = T["guarded"](root.parent)
    plan = registration(S["inventory"](a.pbench,a.slot))
    model = Path(os.environ["OSCILLA_MODEL_DIR"]).resolve(strict=True)
    first = plan["jobs"][0]
    registry = T["reg"]
    same(registry["inspect"](model,a.slot/S["NAMES"][first["route"]]/"oscilla"),
         registry["registration"](first["binary"]),"model")
    tok = T["lib"]["work"]["tokenizer"](model/"tokenizer.json")
    for j in plan["jobs"]:
        T["stimulus"](tok,j)
    T["A"]["guard"](base,root.parent)
    root.mkdir(mode=0o700)
    put(root/"plan.json",plan)
    return digest(enc(plan))


if __name__=="__main__":
    os.umask(0o077)
    main = bind(T["main"],init=init,launch=launch,review=review,seal=seal,__doc__=__doc__)
    raise SystemExit(main())
