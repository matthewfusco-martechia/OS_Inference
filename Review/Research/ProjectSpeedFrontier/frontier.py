"""Offline M5 planning calculation. Reads only sealed public records."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[2]
DOCS = "docs/prefill/"
RATES = "Research/ProjectArithmeticRates/report.json"
CYCLE = DOCS + "project-cycle/evidence/"
SECOND = DOCS + "project-cycle2/evidence/"
AC = SECOND + "ac-02/verified.json"
BALANCE = DOCS + "balance/summary.json"
MIXED = SECOND + "mixed-01/verified.json"
DUAL = SECOND + "dual-01/verified.json"
ADJ = CYCLE + "adjacent-01/verified.json"
PACKED = DOCS + "m5-attention/m5attention/verified.json"
VECTOR = DOCS + "m5-attention/controls/vector/full.jsonl"
BANDS = DOCS + "scheduling/m5/32704/verified.json"
TRACE = CYCLE + "tail-{0}/records/dictionary-gpu-{0}.metal.json"
PROFILE = CYCLE + "tail-{0}/verified.json"
PINS = {
    AC: "5949a3f609fa9a44cdb68d84d50999c2856ae08508865abe5427e71c825ed246",
    RATES: "5ed046ab119e0e156fa9cb7f508f1a8eaa93a96c5b47bad2a828762d2eb8f146",
    TRACE.format(8192): "cbe71362e78b5027d2900c8fb8f16ce2ac741eb7fce25b5cbacbfb11f78bbfcf",
    TRACE.format(32704): "bf67af6f0b51126d654165b5af3e5135bde618fa340bb93788d71370941fadd0",
    PROFILE.format(8192): "94a1f7d35768ddee08c83377cba90f766b0349f494111dc455ad75db50e9e1bd",
    PROFILE.format(32704): "5e629ce1654be93910fb3d83c765219b0c37794183d2f038941eaa6eb0e2da22",
    BALANCE: "a77389469739b2e6d709f25f1025109681d13d6747df753773c960bf655a0a69",
    MIXED: "e7e12396ae270fd7847160b2a91eb98e613042182059ada16251531d430503ce",
    DUAL: "3310d49f356dc015f62136de8d2173bf7df9d20e7226816d2afe25337fe86e88",
    ADJ: "609b3f29de74dc033ef32a397a16c0a6c4b7b99bf44bbc112e02cd6f5cf71385",
    PACKED: "c57e832dc3cac8b4bc7d20c522c9896270b9e1a8989c54b61ebebf8e6c402de0",
    VECTOR: "4ed0346b88b1f49df50ea72c0bac929c74f4082c750d261dcc4c98b1c7c3b7d4",
    BANDS: "47a76f851220501d8e85eacd2c0a6ea1674d433474e46414adace2e7fb27ac77",
}
WIDTH = {8192: 2048, 32704: 2044}
NAMES = {1: "qkv", 4: "attention", 5: "o", 7: "gate_up", 9: "down"}
SPLITS = {1: 16, 4: 8, 5: 80, 7: 272, 9: 80}
SHAPES = {1: (5120, 7168), 5: (5120, 5120), 7: (5120, 34816), 9: (17408, 5120)}
AREAS = {"ffn": (7, 9), "projections": tuple(SHAPES), "attention": (4,), "joint": tuple(NAMES)}
T = 10**12


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(key, raw=None):
    if raw is None:
        path = ROOT / key
        check(path.is_file() and not path.is_symlink(), "missing ordinary record")
        raw = path.read_bytes()
    check(sha256(raw).hexdigest() == PINS[key], "changed record: " + key)
    return ([json.loads(line) for line in raw.splitlines()] if key.endswith(".jsonl")
            else json.loads(raw))


def spans(rows):
    """Partition device nanoseconds by active command set, including unselected stages."""
    events = defaultdict(list)
    for r in rows:
        a, b = r[7:9]
        check(type(a) is type(b) is int and 0 <= a < b, "bad GPU clock")
        events[a].append((r[2], 1))
        events[b].append((r[2], -1))
    active, out, last = Counter(), Counter(), 0
    for t, updates in sorted(events.items()):
        if active:
            out[tuple(sorted(active.elements()))] += t-last
        for stage, delta in updates:
            active[stage] += delta
            if not active[stage]:
                del active[stage]
        last = t
    return out


def assign(hist, area, exclusive):
    """Each admitted interval is paid for once, split equally if commands overlap."""
    credit = Counter()
    for active, ns in hist.items():
        selected = [i for i in active if i in area]
        if selected and (not exclusive or len(selected) == len(active)):
            for i in selected:
                credit[i] += F(ns, len(selected))
    return credit


def profile(n, trace, pair):
    w = WIDTH[n]
    check(trace["n"] == pair["n"] == n and pair["power"] == "AC Power"
          and pair["matched_predictions"] == 64 and not trace["dispatch_sampling"]
          and trace["traffic_counter_names"] == 0, "wrong profile")
    rows = trace["rows"]
    count, ops = Counter(), Counter()
    for j, layer, stage, m, *_ in rows:
        check(0 <= j < n//w and 0 <= layer < 39 and m == min(n-1-j*w, w), "bad shape")
        if stage in NAMES:
            count[j, layer, stage] += 1
            if stage == 4:
                ops[stage] += 4*40*128*(m*j*w + m*(m+1)//2)
            else:
                k, cols = SHAPES[stage]
                ops[stage] += 2*m*k*cols
    check(len(count) == 39*(n//w)*len(NAMES) and set(count.values()) == {1},
          "missing or duplicate stage")
    hist = spans(rows)
    check(sum(hist.values()) == round(pair["gpu"]["covered_s"]*10**9), "command union drift")
    measured = {}
    for i, role in NAMES.items():
        ns = assign(hist, (i,), False)[i]
        measured[role] = dict(useful_ops=ops[i], union_ns=int(ns),
                              useful_tops=round(ops[i]/(1000*int(ns)), 4))
    return hist, ops, measured


def prefix_bound(censuses, steps, outputs):
    """Optimistic fraction of scalar K16 column updates removable by identical prefixes.

    censuses maps checkpoint index (one-based K16) to the number of distinct
    decoded prefixes in one layer and same-input role. Empty means unmeasured.
    """
    check(type(steps) is int and type(outputs) is int and min(steps, outputs) > 0, "geometry")
    if not censuses:
        return None
    start, distinct, required = 1, 1, 0
    for i, count in sorted(censuses.items()):
        check(type(i) is type(count) is int and start <= i <= steps
              and distinct <= count <= outputs, "impossible prefix census")
        required += (i-start)*distinct
        start, distinct = i, count
    required += (steps+1-start)*distinct
    return 1-F(required, steps*outputs)


def split(cost, ops, blocks, rate, overhead):
    """Minimum exposed time in ps. One TOP/s = one operation per ps."""
    check(rate >= 0 and cost > 0 and ops > 0 and blocks > 0 and overhead >= 0, "split inputs")
    if rate == 0:
        return cost, 0
    # Two monotone lines cross once. The nearest integer on either side
    # suffices, plus the option of staying entirely on the incumbent.
    lo = int((blocks*cost*rate)//(cost*rate + ops))
    return min([(cost, 0)] + [
        (overhead + max(cost*F(blocks-k, blocks), F(ops*k, blocks)/rate), k)
        for k in (lo, lo+1) if 0 < k <= blocks])


def minimum(terms, allowance):
    """Search in 0.001 TOP/s units. Terms are (price_ps, ops, blocks, setup_ps)."""
    if allowance >= sum(c for c, _, _, _ in terms):
        return 0, [0]*len(terms)
    if allowance <= sum(min(c, h) for c, _, _, h in terms):
        return None
    def trial(milli):
        pairs = [split(c, o, b, F(milli, 1000), h) for c, o, b, h in terms]
        return sum(t for t, _ in pairs), [k for _, k in pairs]
    lo, hi = 0, 1000
    while trial(hi)[0] > allowance:
        hi *= 2
    while hi-lo > 1:
        mid = (lo+hi)//2
        if trial(mid)[0] <= allowance:
            hi = mid
        else:
            lo = mid
    return hi, trial(hi)[1]


def estimate(n, area, prices, ops, current, goal):
    # Every time parameter is in picoseconds. No new cost if a role stays unsplit.
    available = goal - current + sum(prices.values())
    if available <= 0:
        return None
    out = {"whole_replacement_tops": round(float(sum(ops[i] for i in area)/available), 4)}
    for us in (0, 50):
        launches = {1: 3, 4: 1, 5: 1, 7: 2 if n == 8192 else 1, 9: 1}
        terms = [(prices[i], ops[i], SPLITS[i], us*10**6*39*(n//WIDTH[n])*launches[i])
                 for i in area]
        optimum = minimum(terms, available)
        label = f"extra_{us}us"
        out[label] = None if optimum is None else optimum[0]/1000
        if us and optimum:
            choices = dict(zip(area, optimum[1]))
            out["strips_50us"] = [choices[i] for i in area]
            out["copy_mib_50us"] = round(sum(
                39*k*cols*9*choices.get(i, 0)//(16*SPLITS[i])
                for i, (k, cols) in SHAPES.items()) / 2**20, 3)
    return out


def fixed_ffn(n, prices, ops, current):
    """One common strip allocation at both lengths. No measured extra resource."""
    # Hold the longer case's 3% allocation fixed. Secondary runs gate and up
    # on the same 1,152 channels. Its down outputs need ALL 17,408 activations.
    slots = {7:18, 9:5}
    calls = {7:2 if n == 8192 else 1, 9:1}
    handoff = 50*10**6*39*(n//WIDTH[n])*sum(calls.values())
    share = {i:F(k,SPLITS[i]) for i,k in slots.items()}
    payload = 2*(n-1)*39*(5120 + calls[7]*1152 + 17408 + 320)
    savings = {}
    for penalty in (0, 2, 5):
        # Add service delay on the concurrent primary portion only.
        time = handoff + sum(max(prices[i]*(1-share[i])*F(100+penalty,100),
                                 ops[i]*share[i]/F(5,2)) for i in slots)
        savings[str(penalty)] = round(float(100*(sum(prices.values())-time)/current),4)
    return dict(gate_and_up_columns=1152, down_columns=320, hypothetical_extra_tops=2.5,
                handoff_ms=handoff/10**9, hypothetical_staged_io_bytes=payload,
                extra_packed_weight_bytes=int(sum(39*F(9,16)*SHAPES[i][0]*SHAPES[i][1]*s
                                                    for i,s in share.items())),
                saved_pct_by_primary_delay_pct=savings)


def analyze(n, ac, hot):
    key = str(n)
    pair = read(PROFILE.format(n))
    hist, ops, measured = profile(n, read(TRACE.format(n)), pair)
    record = ac["lengths"][key]
    clocks = record["per_document_s"]
    check(len(clocks["original"]) == 4 and clocks["original"].keys() == clocks["current"].keys(),
          "unmatched comparison")
    means = {arm: T*sum(F(str(s)) for s in rows.values())/4 for arm, rows in clocks.items()}
    check(all(abs(means[a]/T-record["mean_s"][a]) < 1e-9 for a in means), "AC means")
    current, original = means["current"], means["original"]
    goals = dict(current3=current*F(97,100), original30=original*F(7,10),
                 original60=original*F(4,10))
    expected = hot["lengths"][key]["useful_ops"]
    check(expected == dict(proj5120=ops[1]+ops[5]+ops[7], down17408=ops[9],
                           qk_chain4096=ops[4]//2, pv_chain4096=ops[4]//2), "wrong work")
    cost = sum(expected[role]*F(str(d["median_gpu_ns"]))*1000/d["ops_per_dispatch"]
               for role, d in hot["fastest_by_class"].items())
    check(abs(cost/T-hot["lengths"][key]["cumulative_s"])<1e-9, "proxy pricing")
    result = dict(measured=measured, profile_s=pair["profile_s"], gpu_union_ns=sum(hist.values()),
                  ac_s={k:float(t/T) for k,t in means.items()}, ac_peak_gib=record["peak_gib"],
                  ac_correct_fields=record["correct_fields_per_panel"],
                  goals_s={k:round(float(t/T),6) for k,t in goals.items()},
                  hot_only_s=round(float(cost/T),6), scenarios={})
    transfer = current/(F(str(pair["profile_s"]))*10**9)
    for label, exclusive in (("inclusive", False), ("exclusive", True)):
        scenarios = {}
        for area_name, group in AREAS.items():
            prices = {i:ns*transfer for i, ns in assign(hist, group, exclusive).items()}
            base = sum(prices.values())
            item = dict(assigned_s=round(float(base/T),6))
            for name, target in goals.items():
                item[name] = estimate(n,group,prices,ops,current,target)
            if area_name == "joint":
                item["hot_plus_remaining_s"] = round(float((current-base+cost)/T),6)
            if area_name == "ffn" and exclusive:
                result["common_ffn_sensitivity"] = fixed_ffn(n,prices,ops,current)
            if area_name == "projections":
                item["minimum_saved_share_pct"] = {
                    name:round(float(100*(current-target)/base),3) for name,target in goals.items()}
            scenarios[area_name] = item
        result["scenarios"][label] = scenarios
    return result


def precedents():
    balance = read(BALANCE)["diagnostics"]["totals"]
    mixed = read(MIXED)
    dual, adj, packed = (read(k)["lengths"] for k in (DUAL, ADJ, PACKED))
    bands = read(BANDS)["lengths"]["32704"]
    check(balance["cpu_split_exact"] == 0 and balance["gpu_split_exact"] == balance["cases"]
          and not mixed["arithmetic_exact"] and mixed["timing_commands_including_warmups"] == 0
          and bands["battery_only"], "different split or scheduling precedent")
    result = dict(split=balance, mixed_first_failure=mixed["checks"][0],
                  band_order_battery_saved_pct=bands["variants"]["attention"]["saved_pct"])
    vector = read(VECTOR)
    for n,w in WIDTH.items():
        key = str(n)
        rows = [r for r in vector if r["n"] == n]
        check([r["start"] for r in rows] == list(range(w,n,w)), "vector coverage")
        times = Counter()
        for r in rows:
            ts = r["trials"]
            check(r["m"] == min(n-r["start"]-1,w) and r["device"] == "Apple M5 Pro"
                  and [x["method"] for x in ts] == ["mlx" if i=="m" else "nax64" for i in "mnnmnmmn"]
                  and all(t["ns"] > 0 and t["bf16_diff_count"] == t["nonfinite_count"] == 0
                          for t in ts), "vector coverage")
            for method in ("mlx","nax64"):
                times[method] += median(t["ns"] for t in ts if t["method"] == method)
        check(packed[key]["fidelity"] and packed[key]["cache_match"]
              and not dual[key]["passed"], "changed controls")
        result[key] = dict(streams_saved_pct=dual[key]["saved_pct"],
                           packed_five_head_ttft_saved_pct=packed[key]["saved_pct"],
                           vector_five_head_host_saved_pct=100*(1-times["nax64"]/times["mlx"]),
                           adjacent_host_saved_pct=adj[key]["vs_resident"]["adjacent"]["saved_pct"])
    return result


def report():
    ac, hot = read(AC), read(RATES)
    check(ac["plan"] == hot["ac_plan"] and ac["cache_audits"] == 4
          and ac["timed_predictions"] == 1024, "AC-02 identity")
    return dict(schema=1, inputs=PINS, ac_plan=ac["plan"],
                lengths={str(n):analyze(n, ac, hot) for n in WIDTH},
                split_units={name:[SPLITS[i] for i in group] for name,group in AREAS.items()},
                split_order={name:[NAMES[i] for i in group] for name,group in AREAS.items()},
                recorded_precedents=precedents(), prefix_census=None,
                decision="No demonstrated exact independent resource. Do not schedule.",
                scope="Fresh M5 G64, charged shares from separate traces. All rates are useful TOP/s. "
                      "Split results are conditional requirements. No peak, parity or runtime authority.")


if __name__ == "__main__":
    print(json.dumps(report(),sort_keys=True,indent=2,allow_nan=False))
