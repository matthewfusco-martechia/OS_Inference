"""Offline arithmetic and precedence bounds on G64 prepared first-ID latency."""
from argparse import ArgumentParser
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
AC = "Review/docs/prefill/project-cycle2/evidence/ac-02/verified.json"
PARITY = AC.replace("ac-02", "parity-01")
PROFILE = "Review/docs/prefill/project-cycle/evidence/tail-{}/verified.json"
REPORT = "Review/Research/Project{}/report.json"
ENDS = "Review/Research/ProjectCorrectLatency/README.md"
SRC = "Review/scripts/first_read/"
PINS = {
    AC: "5949a3f609fa9a44cdb68d84d50999c2856ae08508865abe5427e71c825ed246",
    PARITY: "f034b56773f4088f1e0dd3850223684227f5df0c87cbc97ce06dbe5de57c4a80",
    ENDS: "a10a56b3ac2b7792d5c333b8b9c26e4e8d7681d1cc8415d85bba8a5db3f18784",
    PROFILE.format(8192): "94a1f7d35768ddee08c83377cba90f766b0349f494111dc455ad75db50e9e1bd",
    PROFILE.format(32704): "5e629ce1654be93910fb3d83c765219b0c37794183d2f038941eaa6eb0e2da22",
    REPORT.format("Amdahl"): "13aef60c51546760862a0799d37a122f3b35dd634a3c148f03ddef60d74c0216",
    REPORT.format("HistoryBudget"): "d7f5093149b181e309c9c50adb43f3c7f9eebae382879bc619c28c9bced24f3e",
    REPORT.format("RequestSchedule"): "764d780dd45300679fbada517fa9b136ad1a3fc32d913dd1daf3c15ab48ee2f8",
    REPORT.format("ArithmeticRates"): "5ed046ab119e0e156fa9cb7f508f1a8eaa93a96c5b47bad2a828762d2eb8f146",
    SRC+"m5_extended.py": "20943f91763d74136af960d4353b4395ba88c20fbf9966e62b05ea7cfd433926",
    SRC+"M5Unified.swift": "db61d7237935a8e00a9d7c1d24553ec88ea94ebda7e5186f9d71410d897fc0e0",
    SRC+"M5AttentionNext.swift": "448110f13d96adc574afba2fd96dda55f20c9c44b70b91c17af007d4b78f29dd",
    SRC+"m5_more.py": "c882bd6e73be4984492e20762e4737605f93b33517a793317e43a086f3a2d04a",
    SRC+"m5_unified_fused.py": "fb636036212f91db7e1a7718e512636fc4f86bef4061844b5490aaeef57709cd",
    "Research/ReaderWave/Layer.swift.in": "0a44d84ce9e3f723e4831e97e6c277bda292dd53eebb15a51bce8781cc08efc6",
    "Research/MixedBands/Body.metal.in": "2449b7a0cc7a7a513fe19c5d6ffba7d4d6459bdc1bd844ad459b71ba5854e60d",
    "Research/MixedLongBands/Exchange.swift.in": "e1ed93184df02bcfca8a9bdbecc40022f7f2401eceee368cbee50a0ff3b3afaa",
}
WIDTH = {8192: 2048, 32704: 2044}
L, D, H, KV = 39, 5120, 17408, 1024
NS, TOP = 10**9, 10**12
# Per-row work. The long gate command includes SwiGLU but earns no extra ops.
POST = (2*D*D, 4*D*H, 2*D*H)
QKV = 2*D*(D+2*KV)
ROLES = ("output", "gateUp", "down")
PLAN = "4807d7a5e5fdde634b44b98bc7e18cfc9f606ad1c7fdbfad8fe4fc6ac31ec440"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(root):
    data = {}
    for name, expected in PINS.items():
        f = root / name
        require(f.resolve() == f and f.is_file(), "missing or redirected source")
        raw = f.read_bytes()
        require(sha256(raw).hexdigest() == expected, "input digest")
        if name.endswith(".json"):
            data[name] = json.loads(raw, parse_float=Q)
        if name == ENDS:
            data[name] = raw.decode()
    return data


def rows(n):
    require(type(n) is int and n in WIDTH, "fresh G64 profile")
    w = WIDTH[n]
    return (w,)*(n//w - 1) + (w-1,)


def seam_cost(old, new):
    """For each query, [0,start) uses rounded history and [start,q] live BF16."""
    def starts(parts):
        pos = 0
        for count in parts:
            require(type(count) is int and count > 0, "invalid chunk")
            for _ in range(count):
                yield pos
            pos += count
    require(type(old) in (list,tuple) and type(new) in (list,tuple) and old and new, "empty seams")
    promoted = demoted = 0
    for a, b in zip(starts(old), starts(new), strict=True):
        promoted += max(0, a-b)
        demoted += max(0, b-a)
    return promoted, demoted


def geometry(n):
    sizes = rows(n)
    m = n-1
    total = m*(m+1)//2
    prior = sum(sum(sizes[:j])*length for j, length in enumerate(sizes))
    shorter = tuple(x for length in sizes for x in (512,512,512,length-1536))
    merged = tuple(sum(sizes[i:i+2]) for i in range(0,len(sizes),2))
    # Count one causal pair before multiplying by 39 layers or 40 query heads.
    require(seam_cost(sizes, (m,)) == (prior, 0), "causal triangle")
    issued = sum(64*32*((sum(sizes[:j])+min(s,q+64)+31)//32)
                 for j,s in enumerate(sizes) for q in range(0,s,64))
    return dict(chunks=sizes, held=1, causal_pairs=total, history_pairs=prior,
                changed_at_512=seam_cost(sizes,shorter)[1],
                changed_merging_neighbors=seam_cost(sizes,merged)[0],
                changed_merging_all=prior, lost_windowed_pairs=prior,
                issued_64x32_slots=issued, projection_64_rows=sum((s+63)//64*64 for s in sizes))


def waves(n, window):
    """The later attention gets exactly 3,19,10 Q tiles beside earlier O,G,D.
    Never split a projection, shorten K, or include a transition across windows.
    """
    sizes = rows(n)
    require(type(window) is int and window in {1,2,4,len(sizes)}, "window")
    for j, m in enumerate(sizes):
        if j % window == 0:
            continue
        start = sum(sizes[:j])
        w = sizes[j-1]
        require(w == WIDTH[n] and m in (w,w-1), "predecessor")
        for r, (lo, end) in enumerate(((0,192), (192,1408), (1408,m))):
            pairs = (end-lo)*(2*start+lo+end+1)//2
            yield j, r, lo, end, L*4*D*pairs, L*w*POST[r]


def endpoint(table, n, data):
    """Only published rounded endpoints. No stop interpolation."""
    out = {}
    for line in table.splitlines():
        if not line.startswith(f"| {n:,} |"):
            continue
        _,arm,results,fields,first,text,forced,_ = map(str.strip,line.strip("|").split("|"))
        counts = tuple(map(int,results.split("/")))
        require(arm in ("original","current") and arm not in out and len(counts)==3 and
                min(counts)>=0 and sum(counts)==4 and
                fields == f"{2*data['correct_fields_per_panel']}/32" and
                abs(data["mean_s"][arm]-Q(first)) <= Q(1,2*10**6) and
                Q(first)<=Q(text)<Q(forced), "AC clocks")
        out[arm] = dict(first_id_s=data["mean_s"][arm],first_text_s_rounded=Q(text),
                        forced64_s_rounded=Q(forced),correct_wrong_capped=counts,
                        fields_repeated=fields)
    require(set(out)=={"original","current"}, "missing endpoint")
    return out


def service(data,n):
    """Project independent profile fractions once. Never sum overlapping clocks."""
    sizes = rows(n)
    ac, tb = data[AC], data[PROFILE.format(n)]
    ar, am, hi, sc = [data[REPORT.format(k)] for k in
                     ("ArithmeticRates", "Amdahl", "HistoryBudget", "RequestSchedule")]
    require(ac["plan"] == sc["ac_plan"] == ar["ac_plan"] == PLAN and
            ac["timed_predictions"]==1024 and ac["cache_audits"]==4 and
            sc["dispatch"] is False, "AC identity")
    a = ac["lengths"][str(n)]
    keys = {f"{d}-{n}-{i}" for d in ("dictionary","logbook") for i in (1,2)}
    for name in ("current","original"):
        timed = a["per_document_s"][name]
        require(set(timed)==keys and min(timed.values())>0 and
                abs(sum(timed.values())/4-a["mean_s"][name])<Q(1,NS), "complete paired means")
    measured = endpoint(data[ENDS],n,a)
    c,o = (measured[k]["first_id_s"] for k in ("current","original"))
    profile = am["lengths"][str(n)]["profile"]
    past = hi["lengths"][str(n)]
    g = geometry(n)
    sec = tb["profile_s"]
    require(n==tb["n"] and sec==profile["ac_profile_s"]==past["profile_s"] and
            tb["power"]=="AC Power" and tb["matched_predictions"]==64 and
            tb["public_counters"]["dispatch_sampling"] is False and
            tb["gpu"]["covered_s"]==profile["command_union_s"] and
            sum(v["gpu_ns"] for v in tb["stages"].values())==tb["gpu"]["sum_s"]*NS,
            "profile")
    require(all(v["count"]==L*(len(sizes)-(k=="expansion")) for k,v in tb["stages"].items())
            and ("activation" in tb["stages"])==(n==8192), "stage geometry")
    groups = profile["groups"]
    ph,pl = groups["projections"]["interval_s"]
    ah,al = groups["attention"]["interval_s"]
    bh,bl = groups["combined"]["interval_s"]
    require(0<pl<=ph and 0<al<=ah and pl+al<=bl<=bh<=ph+ah and
            bh<=tb["gpu"]["covered_s"]<=sec, "union partition")
    pwork = L*(n-1)*(sum(POST)+QKV)
    awork = L*4*D*g["causal_pairs"]
    require([groups[k]["useful_ops"] for k in ("projections","attention","combined")]==
            [pwork,awork,pwork+awork] and
            past["logical_counts"]["useful_history_pairs"]==g["history_pairs"]*40*L,
            "bulk work")
    roles = [tb["stages"][role]["gpu_ns"] for role in ROLES]
    hist = past["measured"]["attention"]
    require(hist["command_union_ns"]+past["measured"]["first_native"]["command_union_ns"]
            ==ah*NS and hist["commands"]==L*(len(sizes)-1), "history union")
    factor = c/sec
    # Subtract all QKV even if it overlaps another role. Upper and lower are
    # alternative aggregate prices, not independent tags for the same ns.
    lo = (Q(hist["command_exclusive_ns"],NS), pl-Q(tb["stages"]["qkv"]["gpu_ns"],NS))
    ha = Q(hist["command_union_ns"],NS)
    high = (ha, min(bh-ha, Q(sum(roles),NS)))
    require(all(0<x<=y for x,y in zip(lo,high)) and sum(lo)<=bl and sum(high)<=bh,
            "cross-role accounting")
    rates = {k:Q(row["ops_per_dispatch"],row["median_gpu_ns"]*1000)
             for k,row in ar["fastest_by_class"].items()}
    require(all(0<r<100 for r in rates.values()),"proxy rate")
    need = {"additional3":c*Q(3,100),"original30":c-o*Q(7,10),"original60":c-o*Q(4,10)}
    require(all(0<z<c for z in need.values()),"wrong baseline")
    scenario = next(v for v in sc["rows"] if v["n"]==n)
    require(scenario["profile_s"]==sec and scenario["mixed_windows"]==3*L*(len(sizes)-1)
            and scenario["ac_current_s"]==c and scenario["ac_original_s"]==o, "wrong band comparator")
    dual = am["lengths"][str(n)]["screens"]["streams"]
    require(dual["pairs"]==12*len(sizes) and 0<dual["measured_pair_tops"][1]<100, "prior operator")
    return dict(n=n,g=g,c=c,o=o,observed=measured,profile=tb,roles=roles,need=need,
                cases={"lower":tuple(t*factor for t in lo),"upper":tuple(t*factor for t in high)},
                joint=(bl*factor,bh*factor),pwork=pwork,awork=awork,rates=rates,
                current_peak=a["peak_gib"]["current"],hot=scenario["fixed_512"]["saved_pct_current"],
                streams=dual["saved_pct"],dual_tops=dual["measured_pair_tops"][1])


def required_rate(tasks, budget):
    """Solve sum(max(independent_floor, work/rate)) <= budget, exactly.
    Work in TOP. Return None when no finite speed can satisfy the deadline.
    """
    require(type(budget) in (int,Q) and tasks and
            all(type(x) in (int,Q) and x>0 for t in tasks for x in t), "partial wave")
    tasks = [(Q(f),Q(w)) for f,w in tasks]
    if sum(f for f,_ in tasks)>budget:
        return None
    work = sum(w for _,w in tasks)
    for floor,w in sorted(tasks,key=lambda p: p[1]/p[0]):
        if work/budget <= w/floor:
            return work/budget
        work -= w
        budget -= floor
    raise ValueError("unreachable deadline")


def price(z, window, case):
    """Price the same integer map on both aggregate allocations. No new measurements."""
    h,post = z["cases"][case]
    n,c,g,rates = z["n"],z["c"],z["g"],z["rates"]
    sizes = g["chunks"]
    all_hist = z["awork"]-2*L*D*sizes[0]*(sizes[0]+1)
    tasks = []
    selected = hot = Q(0)
    transferred = 0
    for j,r,lo,end,a,p in waves(n,window):
        attn = h*a/all_hist
        projection = post*Q(z["roles"][r],sum(z["roles"]))*Q(sizes[j-1],n-1)
        floor = max(attn,projection)
        selected += attn+projection
        tasks.append((floor,Q(a+p,TOP)))
        # Optimistic mixed service if one arithmetic engine streams both jobs.
        pa = Q(a,2*TOP)*(1/rates["qk_chain4096"]+1/rates["pv_chain4096"])
        pp = Q(p,TOP)/rates["down17408" if r==2 else "proj5120"]
        hot += max(floor,pa+pp)
        transferred += 2*D*2*(end-lo)*L  # joined attention read + write
    require(tasks and len(tasks)==3*(len(sizes)-len(sizes)//window) and
            0<selected<=h+post<c, "empty or overcounted window")
    floor = sum(x for x,_ in tasks)
    credit = selected-floor
    require(0<credit<=min(h,post), "overlap exceeds branch")
    setup = Q(transferred,200*10**9)+Q(len(tasks)*L*50,10**6)
    # A stress case only. No observed 200 GB/s or extra 50 us per mixed grid.
    fixed = c-selected
    work = sum(y for _,y in tasks)
    prior = sum(max(low,w/z["dual_tops"]) for low,w in tasks)
    def targets(cut):
        remaining = selected-cut
        return dict(required_block_cut_pct=100*cut/selected,
                    fraction_of_full_overlap_pct=100*cut/credit,
                    shared_rate_tops=required_rate(tasks,remaining),
                    shared_rate_after_stress_tops=required_rate(tasks,remaining-setup),
                    if_both_can_shrink_pooled_min_tops=work/remaining if remaining>0 else None)
    return dict(mixed_grids=L*len(tasks),selected_s=selected,selected_top=work,
                independent_saved_s=credit,independent_floor_s=c-credit,
                fixed_if_selected_free_s=fixed,hot_proxy_saved_s=selected-hot,
                hot_proxy_saving_pct=100*(selected-hot)/c,
                hot_margin_over_3pct_s=selected-hot-z["need"]["additional3"],
                prior_dual_rate_proxy_saving_pct=100*(selected-prior)/c,
                stress_join_bytes=transferred,stress_extra_s=setup,
                stressed_hot_proxy_saving_pct=100*(selected-hot-setup)/c,
                goals={k:targets(v) for k,v in z["need"].items()})


def analyze(z):
    n,g,c,o = z["n"],z["g"],z["c"],z["o"]
    tb,work = z["profile"],z["pwork"]+z["awork"]
    count = len(g["chunks"])
    f = c/tb["profile_s"]
    # Inclusive single-class maxima need no attribution of overlaps. Do not add.
    history = z["cases"]["upper"][0]
    expansion = Q(tb["stages"]["expansion"]["gpu_ns"],NS)*f
    ffn = Q(sum(tb["stages"].get(r,{}).get("gpu_ns",0) for r in
                 ("gateUp","activation","down")),NS)*f
    require(0<ffn<c and 0<history<c and 0<expansion<c,"single class")
    after = z["observed"]["current"]["forced64_s_rounded"]-c
    r=z["rates"]
    down=L*(n-1)*POST[-1]
    helper=(Q(z["pwork"]-down,TOP)/r["proj5120"]+Q(down,TOP)/r["down17408"]+
            Q(z["awork"],2*TOP)*(1/r["qk_chain4096"]+1/r["pv_chain4096"]))
    required = {}
    for key,cut in z["need"].items():
        delta = z["joint"][0]-cut
        require(delta>0 and c-cut>0, "invalid floor")
        required[key] = dict(target_first_id_s=c-cut,additional_cut_s=cut,
            if_generation_unchanged_forced64_s=c-cut+after,
            minimum_tops_free_other_work=Q(work,TOP)/(c-cut),
            pooled_tops_at_charged_remainder=Q(work,TOP)/delta,
            projection_tops_even_if_attention_free=Q(z["pwork"],TOP)/delta,
            both_service_multiplier=z["joint"][0]/delta,
            helper_service_cut_pct_charged=100*max(0,1-delta/helper),
            ffn_alone_min_multiplier=ffn/(ffn-cut) if ffn>cut else None)
    windows={}
    for w in sorted({2,4,count}):
        # Explicit additive payload stress, deliberately no alias/recycling credit.
        # Retain excess hidden states, pending context + another full context
        # for assembly and one current dense pair at the late boundary.
        extra = ((w-1)+2)*WIDTH[n]*D*2+(n-1)*KV*4
        windows[str(w)] = dict(extra_buffer_stress_bytes=extra,
             remaining_bytes_against_sample=int((12-z["current_peak"])*(1<<30))-extra,
             **{k:price(z,w,k) for k in z["cases"]})
    return dict(observed=dict(ac=z["observed"],sample_peak_gib=z["current_peak"],
                first_id_saving_pct=100*(1-c/o),clean_dictionary_s=tb["clean_s"],
                diagnostic_dictionary_s=tb["profile_s"],separate_dual_stream_saving_pct=z["streams"],
                separate_dual_stream_tops=z["dual_tops"],hot_helpers_tops=z["rates"]),
        logical=dict(**g,projection_ops=z["pwork"],attention_ops=z["awork"],
             attention_issued_padding_pct=100*(1-Q(g["causal_pairs"],g["issued_64x32_slots"])),
             projection_padding_pct=100*(1-Q(n-1,g["projection_64_rows"]))),
        conditional=dict(targets=required,reader_wave_prior_model_pct=z["hot"],
            single_resource_helper_s_free_remainder=helper,
            single_resource_helper_s_charged_remainder=helper+c-z["joint"][0],
            projections_and_attention_price_s=z["joint"],
            maxima_do_not_add=dict(hide_all_history_attention_s=history,
              delete_all_expansion_s=expansion,delete_all_ffn_including_activation_s=ffn,
              delete_everything_outside_matrix_command_union_s=c-z["joint"][1],
              remaining_shortfall_to_60_if_history_free_s=z["need"]["original60"]-history),
            windows=windows))


def render(value):
    if isinstance(value,Q):
        return round(float(value),9)
    if isinstance(value,dict):
        return {k:render(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [render(v) for v in value]
    return value


def report(root=ROOT):
    data = load(root)
    bad = data[PARITY]
    require(bad["disposition"]=="arithmetic_mismatch" and bad["reader_eligible"] is False
            and bad["checked"][-1]["name"]=="cancel_a"
            and bad["checked"][-1]["first"]["words_different"]==448,"CPU control identity")
    result={str(n):analyze(service(data,n)) for n in WIDTH}
    return render(dict(schema=1,plan=PLAN,sha256=PINS,observed_sme_mismatches=448,
        lengths=result,window_policy=4,decision="No 60% path from scheduling alone. Require real block evidence.",
        scope="G64 prepared zero-reuse. Conditional prices use separate diagnostic and AC sessions.",
        dispatch=False,measured_candidate=False,release=False))


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=ROOT)
    print(json.dumps(report(p.parse_args().repo.resolve(strict=True)),indent=2,
                     allow_nan=False,sort_keys=True))
