"""Conditional service requirements for a projection owner and a causal attention owner."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]/"Review"
EV = "docs/prefill/project-cycle/evidence/"
AC = "docs/prefill/project-cycle2/evidence/ac-02/verified.json"
SME = AC.replace("ac-02", "parity-01")
HOT = "Research/ProjectArithmeticRates/report.json"
TRACE = EV + "tail-{0}/records/dictionary-gpu-{0}.metal.json"
TAIL = EV + "tail-{0}/verified.json"
PINS = {
    AC: "5949a3f609fa9a44cdb68d84d50999c2856ae08508865abe5427e71c825ed246",
    SME: "f034b56773f4088f1e0dd3850223684227f5df0c87cbc97ce06dbe5de57c4a80",
    HOT: "5ed046ab119e0e156fa9cb7f508f1a8eaa93a96c5b47bad2a828762d2eb8f146",
    TRACE.format(8192): "cbe71362e78b5027d2900c8fb8f16ce2ac741eb7fce25b5cbacbfb11f78bbfcf",
    TRACE.format(32704): "bf67af6f0b51126d654165b5af3e5135bde618fa340bb93788d71370941fadd0",
    TAIL.format(8192): "94a1f7d35768ddee08c83377cba90f766b0349f494111dc455ad75db50e9e1bd",
    TAIL.format(32704): "5e629ce1654be93910fb3d83c765219b0c37794183d2f038941eaa6eb0e2da22",
    "scripts/first_read/project_gpu.swift": "fba916f3bd081b74fee7632c85a6ee077afed57257908f3df9cba89c36d716ff",
    "scripts/first_read/m5_extended.py": "20943f91763d74136af960d4353b4395ba88c20fbf9966e62b05ea7cfd433926",
    "scripts/first_read/M5Unified.swift": "db61d7237935a8e00a9d7c1d24553ec88ea94ebda7e5186f9d71410d897fc0e0",
    "scripts/first_read/m5_unified_fused.py": "fb636036212f91db7e1a7718e512636fc4f86bef4061844b5490aaeef57709cd",
}
PLAN = "4807d7a5e5fdde634b44b98bc7e18cfc9f606ad1c7fdbfad8fe4fc6ac31ec440"
NS, L, D, KV, H = 10**9, 39, 5120, 1024, 17408
WIDTH = {8192:2048, 32704:2044}
ROLES = {"q":D*D, "k":D*KV, "v":D*KV, "o":D*D, "gate":D*H, "up":D*H, "down":D*H}
PRE = 2*D*(D+2*KV)
POST = 2*sum(ROLES.values()) - PRE
PROJ = {1,5,7,9}
STAGES = "input qkv cacheWrite expansion attention output post gateUp activation down".split()
HYPOTHETICAL = 64443  # ops/ns, twice the synthetic projection mix, rounded


def check(ok, why):
    if not ok:
        raise ValueError(why)


def inputs(root=ROOT):
    docs = {}
    for name, pin in PINS.items():
        f = root/name
        check(f.is_file() and f.resolve()==f, "input path")
        raw = f.read_bytes()
        check(sha256(raw).hexdigest()==pin, "input digest")
        if name.endswith(".json"):
            docs[name] = json.loads(raw, parse_float=F)
    return docs


def exact_ns(t):
    value = t*NS
    check(type(t) in (int,F) and value>0 and value==int(value), "seconds to nanoseconds")
    return int(value)


def sweep(rows):
    """Credit elapsed nanoseconds once. Keep overlapping auxiliaries in the remainder."""
    events, active, projection, attention = [], set(), 0, Counter()
    for k,r in enumerate(rows):
        a,b = r[7:9]
        check(type(a) is type(b) is int and 0<=a<b,"GPU timestamps")
        events.extend(((a,1,k),(b,-1,k)))
    start = union = 0
    for t,sign,k in sorted(events):
        if t>start and active:
            union += t-start
            if all(rows[i][2] in PROJ for i in active):
                projection += t-start
            elif len(active)==1:
                chunk,layer,s = rows[next(iter(active))][:3]
                if s==4:
                    attention[layer,chunk] += t-start
        start = t
        (active.add if sign==1 else active.remove)(k)
    return projection,attention,union


def measured(data,n):
    trace,profile = data[TRACE.format(n)],data[TAIL.format(n)]
    rows, w = trace["rows"], WIDTH[n]
    shape = [min(w,n-1-j*w) for j in range(n//w)]
    expected = [(j,l,s,m) for j,m in enumerate(shape) for l in range(L) for s in range(10)
                if not (s==3 and j==0 or s==8 and n==32704)]
    full_ns = exact_ns(profile["profile_s"])
    check(n==trace["n"]==profile["n"] and profile["power"]=="AC Power" and
          profile["matched_predictions"]==64 and trace["dispatch_sampling"] is False and
          trace["window_ns"]==exact_ns(profile["prompt_window_s"])<=full_ns and
          len(rows)==profile["commands"] and [tuple(r[:4]) for r in rows]==expected,"profile geometry")
    durations, counts = Counter(), Counter()
    for r in rows:
        durations[STAGES[r[2]]] += r[8]-r[7]
        counts[STAGES[r[2]]] += 1
    p, a, union = sweep(rows)
    check(0<p+sum(a.values())<=union==exact_ns(profile["gpu"]["covered_s"]) and
          sum(durations.values())==exact_ns(profile["gpu"]["sum_s"]) and
          durations=={k:v["gpu_ns"] for k,v in profile["stages"].items()} and
          counts=={k:v["count"] for k,v in profile["stages"].items()}, "command aggregation")
    return shape,full_ns,p,a,durations


def span(jobs):
    """Minimum duration under two serial owners, fixed attention order, one layer barrier."""
    q = ready = 0
    release = []
    for pre, attention, post in jobs:
        check(pre>0 and attention>=0 and post>0,"invalid service")
        q += pre
        ready = max(ready,q)+attention
        release.append((ready,post))
    check(release, "empty window")
    finish = q
    for t,post in release:
        finish = max(finish,t)+post
    return finish


def partition(length, segment, cap):
    """Same cuts for all layers. No layer or window may lose a chunk."""
    check(type(cap) is int and 1<=cap<=length, "capacity")
    best = [(0,())]
    for j in range(1,length+1):
        best.append(min((best[i][0]+segment[i,j], best[i][1]+(j-i,))
                        for i in range(max(0,j-cap),j)))
    return best[-1]


def best_plans(shape,a,profile,p,current4,original4):
    """Hindsight bound at one rate. Never treat fitted partitions as measurements."""
    n = len(shape)
    k = 20*profile
    r = HYPOTHETICAL
    table = {(i,end):sum(span((PRE*shape[j]*k,5*current4*a[l,j]*r,POST*shape[j]*k)
                             for j in range(i,end)) for l in range(L))
             for i in range(n) for end in range(i+1,n+1)}
    fixed = 5*current4*(profile-p-sum(a.values()))
    result = {}
    for cap in range(1,n+1):
        service,plan = partition(n,table,cap)
        margin = (original4*2*profile-fixed)*r-service
        result[cap] = dict(cuts=plan, ideal_margin_ms=round(margin/(k*r*10**6),4))
    return result


def solve(shape,a,profile,p,current4,original4,plan):
    """Clock scale is 20*profile times ns. Rate r is useful ops/ns (0.001 TOP/s)."""
    check(all(type(w) is int and w>0 for w in plan) and sum(plan)==len(shape),"partial window")
    check(0<p<profile and p+sum(a.values())<=profile, "double-counted command")
    scale = 20*profile
    goal = original4*2*profile     # 40% of original mean
    fixed = 5*current4*(profile-p-sum(a.values()))
    work = (PRE+POST)*L*sum(shape)
    windows = [[(PRE*shape[j]*scale,5*current4*a[layer,j],POST*shape[j]*scale)
                for j in range(sum(plan[:i]),sum(plan[:i+1]))] for layer in range(L) for i in range(len(plan))]
    # A handoff in each direction per chunk/layer. No copy is implicit in the base case.
    transfer = L*sum(shape)*2*(D+2*KV+D)
    stress = (2*transfer+199)//200 + 2*L*len(shape)*50_000
    def time2(r,half_units,extra):
        # Twice makespan numerator, denominator scale*r. Exact half/full coexistence scenarios.
        serial = work*scale + 5*current4*sum(a.values())*r
        ideal = sum(span((u,v*r,z) for u,v,z in lines) for lines in windows)
        return 2*(fixed+extra*scale)*r + (2-half_units)*serial + half_units*ideal
    def required(half_units,extra=0):
        if fixed+extra*scale+5*current4*sum(a.values())>=goal:
            return None
        low,high = 0,1000
        while time2(high,half_units,extra)>2*goal*high:
            high *= 2
        while high-low>1:
            mid = (low+high)//2
            if time2(mid,half_units,extra)<=2*goal*mid:
                high = mid
            else:
                low = mid
        return high/1000
    r = HYPOTHETICAL
    serial, ideal = time2(r,0,0),time2(r,2,0)
    return dict(plan=plan, ideal_tops_min=required(2), half_overlap_tops_min=required(1),
        stressed_ideal_tops_min=required(2,stress),stress_s=stress/NS,
        stressed_overlap_pct_at_64_443=round(100*(serial-2*(goal-stress*scale)*r)/(serial-ideal),3)
            if serial>ideal else None,
        ideal_s_at_64_443=round(ideal/(2*r*scale*NS),6),
        stressed_margin_ms_at_64_443=round((2*(goal-stress*scale)*r-ideal)/(2*r*scale*10**6),4),
        needed_overlap_pct_at_64_443=round(100*(serial-2*goal*r)/(serial-ideal),3)
            if serial>ideal else None,
        extra_hidden_QKV_context_bytes=2*(max(plan)-1)*max(shape)*(3*D+2*KV),handoff_payload_bytes=transfer)


def report(data,n):
    ac,hot = data[AC],data[HOT]
    check(PLAN==ac["plan"]==hot["ac_plan"] and ac["timed_predictions"]==1024 and
          ac["cache_audits"]==4 and hot["inputs"][AC.removeprefix("docs/prefill/")]==PINS[AC], "AC controls")
    check(data[SME]["disposition"]=="arithmetic_mismatch" and
          data[SME]["checked"][-1]["first"]["words_different"]==448,"unverified CPU premise")
    control = ac["lengths"][str(n)]
    def four(arm):
        times = control["per_document_s"][arm]
        check(set(times)=={f"{d}-{n}-{i}" for d in ("dictionary","logbook") for i in (1,2)},
              "missing control")
        ns = sum(map(exact_ns,times.values()))
        check(ns==control["mean_s"][arm]*4*NS,"AC clock unit")
        return ns
    original, current = four("original"),four("current")
    check(control["target60_s"]*10*NS==original,"wrong target denominator")
    shape, profile, p, a, durations = measured(data,n)
    ops = {k:2*L*(n-1)*v for k,v in ROLES.items()}
    pop = sum(ops.values())
    att = 2*D*L*(n-1)*n
    by_class = {"proj5120":pop-ops["down"],"down17408":ops["down"],
                "pv_chain4096":att//2,"qk_chain4096":att//2}
    check(by_class==hot["lengths"][str(n)]["useful_ops"],"shape mismatch")
    def cost(k):
        r = hot["fastest_by_class"][k]
        return by_class[k]*r["median_gpu_ns"]/r["ops_per_dispatch"]
    driver = F(pop,1000)/(cost("proj5120")+cost("down17408"))
    check(round(2000*driver)==HYPOTHETICAL,"hot-rate mix")
    reserve = F(current,4)*(1-F(p+sum(a.values()),profile))
    room = F(original,10)-reserve
    check(room>0,"no bulk budget")
    plans = [(w,)*(len(shape)//w) for w in (1,2,4,8,16) if w<=len(shape)]
    if n==32704:
        plans.extend([(2,7,7),(2,8,6)])
    return dict(ac_seconds=dict(original=original/(4*NS),current=current/(4*NS),goal=original/(10*NS)),
        ac_sample_peak_gib=round(float(control["peak_gib"]["current"]),6),
        useful_ops=ops,projection_ops=pop,causal_QK_PV_ops=att,
        profile_ns=profile,measured_gpu_ns=dict(durations),
        exclusive_ns=dict(projections=p,attention=sum(a.values())),
        scaled_s=dict(unchanged=round(float(reserve/NS),6),attention=round(current*sum(a.values())/(4*NS*profile),6),
                      projection=round(current*p/(4*NS*profile),6)),
        minimum_tops=dict(free_attention=round(float(pop/(1000*room)),3),
                          shared_serial=round(float((pop+att)/(1000*room)),3)),
        packed_bulk_bytes=L*sum(ROLES.values())*9//16,
        proxy_single_projection_tops=round(float(driver),6),
        hindsight_at_64_443=best_plans(shape,a,profile,p,current,original),
        scenarios=[solve(shape,a,profile,p,current,original,plan) for plan in plans])


if __name__ == "__main__":
    data = inputs()
    print(json.dumps(dict(scope="Modeled requirements only. No demonstrated independent owner.",
                          eligible=False,inputs=PINS,lengths={n:report(data,n) for n in WIDTH}),
                     sort_keys=True,indent=2,allow_nan=False))
