"""Read sealed public aggregates and command clocks. No dispatch, native code or device API."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]/"Review"
AC = "docs/prefill/project-cycle2/evidence/ac-02/verified.json"
SCHEDULE = "Research/ProjectRequestSchedule/report.json"
RATES = "Research/ProjectSpeedFrontier/report.json"
METER = "scripts/first_read/project_gpu.swift"
TAIL = "docs/prefill/project-cycle/evidence/tail-{0}/"
PROFILE = TAIL+"verified.json"
COMMANDS = TAIL+"records/dictionary-gpu-{0}.metal.json"
PINS = {
    AC:"5949a3f609fa9a44cdb68d84d50999c2856ae08508865abe5427e71c825ed246",
    SCHEDULE:"764d780dd45300679fbada517fa9b136ad1a3fc32d913dd1daf3c15ab48ee2f8",
    RATES:"d3ed469fffc496a395c49c94847762de12ad30cc238382724351cff5202f6834",
    METER:"fba916f3bd081b74fee7632c85a6ee077afed57257908f3df9cba89c36d716ff",
    PROFILE.format(8192):"94a1f7d35768ddee08c83377cba90f766b0349f494111dc455ad75db50e9e1bd",
    PROFILE.format(32704):"5e629ce1654be93910fb3d83c765219b0c37794183d2f038941eaa6eb0e2da22",
    COMMANDS.format(8192):"cbe71362e78b5027d2900c8fb8f16ce2ac741eb7fce25b5cbacbfb11f78bbfcf",
    COMMANDS.format(32704):"bf67af6f0b51126d654165b5af3e5135bde618fa340bb93788d71370941fadd0",
}
ROLES = {1:"qkv",4:"attention",5:"o",7:"gate_up",9:"down"}
GOALS = ("additional3","original30","original60")
WIDTH = {8192:2048,32704:2044}
NS = 10**9


def check(ok):
    if not ok:
        raise ValueError("invalid evidence or geometry")


def read(name,root):
    f = root/name
    check(f.is_file() and f.resolve()==f)
    data = f.read_bytes()
    check(sha256(data).hexdigest()==PINS[name])
    return json.loads(data,parse_float=F) if name!=METER else None


def partitions(rows):
    """One interval per active set. Retain chunk so chunk zero can never earn band credit."""
    edges = sorted((row[i],1 if i==7 else -1,j)
                   for j,row in enumerate(rows) for i in (7,8))
    active,elapsed,prior = set(),Counter(),0
    for at,delta,index in edges:
        check(type(at) is int and at>=prior)
        if at>prior and active:
            elapsed[frozenset((rows[i][0],rows[i][2]) for i in active)] += at-prior
        if delta>0:
            active.add(index)
        else:
            check(index in active)
            active.remove(index)
        prior = at
    check(not active)
    return elapsed


def fraction(part,ns,roles,histories=False):
    # First endpoint excludes overlaps with any untouched command. Second admits them.
    counts = [0,0]
    for group,dt in part.items():
        hits = [role in roles and (not histories or chunk>0) for chunk,role in group]
        counts[0] += dt*all(hits)
        counts[1] += dt*any(hits)
    check(0 <= counts[0] <= counts[1] <= ns)
    return tuple(F(v,ns) for v in counts)


def speed(share,cut):
    """Finite factor on the selected component, holding all remaining time fixed."""
    check(0<=share<=1 and 0<cut<1)
    return share/(share-cut) if share>cut else None


def mixed_needed(share,tax,cut=F(3,100)):
    check(0<share<=1 and 0<=tax and 0<cut<1)
    return 1-(1-cut/share)/(1+tax) if share>cut else None


def fmt(x):
    return None if x is None else round(float(x),6)


def analyze(root,n,ac,past,work):
    meta,trace = [read(key.format(n),root) for key in (PROFILE,COMMANDS)]
    check(trace["n"]==meta["n"]==n and meta["power"]=="AC Power" and
          meta["matched_predictions"]==64 and trace["dispatch_sampling"] is False)
    ns = meta["profile_s"]*NS
    w = WIDTH[n]
    rows = trace["rows"]
    wanted = {(c,l,s,min(w,n-1-c*w)) for c in range(n//w) for l in range(39)
              for s in range(10) if (c or s!=3) and (s!=8 or n==8192)}
    check(ns.denominator==1 and len(rows)==len(wanted)==meta["commands"] and
          {tuple(r[:4]) for r in rows}==wanted and all(r[7]<r[8] for r in rows))
    part = partitions(rows)
    check(sum(part.values())==meta["gpu"]["covered_s"]*NS)
    slots = ac["per_document_s"]
    keys = {f"{name}-{n}-{i}" for name in ("dictionary","logbook") for i in (1,2)}
    check(set(slots["original"])==set(slots["current"])==keys and ac["paired_wins"]==4)
    ratios = [slots["original"][k]/slots["current"][k] for k in sorted(keys)]
    o,t = [sum(slots[a].values())/4 for a in ("original","current")]
    check(min(ratios)>1 and abs(t-past["ac_current_s"])<F(1,NS)
          and abs(o-past["ac_original_s"])<F(1,NS) and meta["profile_s"]==past["profile_s"])
    def targets(ratio):
        return dict(zip(GOALS,(F(3,100),1-ratio*F(7,10),1-ratio*F(4,10))))
    goals,stress = targets(o/t),targets(min(ratios))
    singles = {name:fraction(part,ns,{k}) for k,name in ROLES.items()}
    check(all(hi*ns==work["measured"][name]["union_ns"] for name,(_,hi) in singles.items()))
    bulk = fraction(part,ns,set(ROLES))
    block = fraction(part,ns,set(range(4,10)),True)
    areas = dict(singles,all_five=bulk,all_attention_gate=fraction(part,ns,{4,7}),
                 history_attention_through_down=block)
    fixed = past["fixed_512"]
    hot = fixed["saved_pct_current"]["hot"]/100
    screen = goals["additional3"]
    probe = dict(required_mixed_saving_vs_full_pct=fmt(100*screen/block[0]),
        required_mixed_saving_vs_serial_pct={str(pct):fmt(100*mixed_needed(block[0],F(pct,100)))
                                             for pct in (0,1,3,5,10)},
        exposed_split_tax_pct_at_prior_hot=fmt((hot-screen)*100/block[1]),
        whole_pct_at_prior_hot_plus_3pct_tax=fmt(100*(hot-screen*block[1])),
        prior_independent_overlap_pct=fmt(fixed["saved_pct_current"]["independent_raw"]),
        prior_dual_pct=fmt(fixed["saved_pct_current"]["dual"]))
    view = dict(duration_s=fmt(t),original_s=fmt(o),fields=ac["correct_fields_per_panel"],
        profile_delta_pct=fmt((meta["profile_s"]/meta["clean_s"]-1)*100),count=len(rows),
        largest_command_class=max(singles,key=lambda k:singles[k][0]),
        targets={k:dict(cut_s=fmt(t*v),cut_pct=fmt(v*100),all_pairs_cut_pct=fmt(stress[k]*100),
                        uniform_all_pairs_x=fmt(speed(bulk[0],stress[k]))) for k,v in goals.items()},
        scopes={label:dict(exclusive_to_inclusive_pct=[fmt(100*x) for x in shares],
                    required_x={k:[fmt(speed(x,v)) for x in reversed(shares)] for k,v in goals.items()})
                    for label,shares in areas.items()},band_screen=probe)
    return view, {group:{k:speed(fraction(part,ns,group)[0],v) for k,v in goals.items()}
                  for i in range(1,6) for group in combinations(ROLES,i)}


def report(root=ROOT):
    read(METER,root)
    ac,front,sched = [read(k,root) for k in (AC,RATES,SCHEDULE)]
    check(ac["plan"]==front["ac_plan"]==sched["ac_plan"] and sched["dispatch"] is False and
          ac["timed_predictions"]==1024 and ac["cache_audits"]==4)
    detail,minimum = {},{}
    for n,s in zip(WIDTH,sched["rows"],strict=True):
        check(n==s["n"])
        detail[str(n)],minimum[n]=analyze(root,n,ac["lengths"][str(n)],s,front["lengths"][str(n)])
    # Same implementation on both lengths, no hand-picked route per prompt.
    frontier={}
    for k in GOALS:
        frontier[k]={}
        for i in range(1,6):
            choices=[]
            for group in combinations(ROLES,i):
                factors=[minimum[n][group][k] for n in WIDTH]
                if None not in factors:
                    choices.append((max(factors),group))
            best=min(choices) if choices else None
            frontier[k][str(i)]=None if not best else dict(common_x=fmt(best[0]),
                roles=[ROLES[j] for j in best[1]])
    return dict(controls=ac["plan"],source_pins=PINS,lengths=detail,
                minimum_common_x_by_role_count=frontier,mode="offline sensitivity",
                measured_candidate=False,dispatch=False,timing_claim=False)


if __name__=="__main__":
    # json.loads uses rational timing data throughout the calculations.
    print(json.dumps(report(),sort_keys=True,indent=2,allow_nan=False))
