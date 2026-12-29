"""CPU reference for an intra-chunk attention / gate-up tile dispatcher. No launch."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[2]
FRONTIER = "Research/ProjectSpeedFrontier/frontier.py"
HISTORY = "Research/ProjectHistoryBudget/report.json"
PINS = {
    FRONTIER: "dd1f61c99c833121f969244d42b307c785c0814a15384badce41a51520b66bc6",
    HISTORY: "d7f5093149b181e309c9c50adb43f3c7f9eebae382879bc619c28c9bced24f3e",
    "scripts/first_read/M5Packed.swift": "85d0dc3e2ede6df2421239e7fcfe6a344d18f8343366c844a121eb4d265c8367",
    "scripts/first_read/m5_more.py": "c882bd6e73be4984492e20762e4737605f93b33517a793317e43a086f3a2d04a",
    "scripts/first_read/M5UnifiedFusion.swift": "6b6a2b71847372e1de26ead9663ea51384586cc916ec928307e0a5d46de56b5b",
    "scripts/first_read/M5AttentionNext.swift": "448110f13d96adc574afba2fd96dda55f20c9c44b70b91c17af007d4b78f29dd",
    "scripts/first_read/m5_attention_next_source.py": "d39e20e8f7ad1adde849eb37eec3fc1988e74960a250a8a18a2c89d2523f7b74",
    "scripts/first_read/m5_core_stage.py": "c80f0f8d8273ef279dc43107b2d8bb859c4deefa0d7fe163c9bf66e695c989a6",
    "scripts/first_read/m5_extended.py": "20943f91763d74136af960d4353b4395ba88c20fbf9966e62b05ea7cfd433926",
    "scripts/first_read/project_gpu.swift": "fba916f3bd081b74fee7632c85a6ee077afed57257908f3df9cba89c36d716ff",
}
WIDTH = {8192: 2048, 32704: 2044}
# All M cuts in multiples of four 64-row threadgroups. Last valid row is masked.
CUTS = tuple(range(0, 33, 4))


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def checked(key, data=None):
    if data is None:
        path = ROOT / key
        check(path.is_file() and not path.is_symlink(), "missing source")
        data = path.read_bytes()
    check(sha256(data).hexdigest() == PINS[key], "source drift")
    return data


def shape(n, c):
    check(type(n) is int and n in WIDTH and type(c) is int and
          1 <= c < n//WIDTH[n], "historical chunk only")
    start = c*WIDTH[n]
    return start, min(WIDTH[n], n-1-start)


def bounds(a, b, d):
    check(all(type(x) is int and x in CUTS for x in (a, b, d))
          and a < b < d, "unordered or unaligned bands")


def panels(n, c):
    past, m = shape(n, c)
    # Keep original qL=m, kL=past+m and original group.x at every call.
    return tuple((past + min(q+64, m) + 31)//32 for q in range(0, m, 64))


def jobs(n, c, a, b, d):
    """Work for one interleaved dispatch of independent 128-thread groups.

    Tuple (role, original row tile, original head or column tile).
    Whole Q and K/V. Gate+up see only normalized rows in [64a,64b).
    """
    shape(n, c)
    bounds(a, b, d)
    na, ng = 40*(d-b), 544*(b-a)
    # The integer ratio uniformly intersperses work in the *submitted* grid.
    for i in range(na+ng):
        t = (i*na)//(na+ng)
        if (i+1)*na//(na+ng) != t:
            yield ("attention", b + t % (d-b), t//(d-b))
        else:
            role, offset = ("paired", i-t) if n == 32704 else (
                ("gate", i-t) if i-t < ng//2 else ("up", i-t-ng//2))
            cols = 544 if role == "paired" else 272
            y, x = divmod(offset, cols)
            ix = x + cols*(y & 3)
            yield role, a + (y & ~3) + (ix & 3), ix//4


def partitions():
    for mask in range(128):
        cuts = [0] + [x for i, x in enumerate(CUTS[1:-1]) if mask >> i & 1] + [32]
        yield tuple(zip(cuts, cuts[1:], cuts[2:]))


def amount(n, c, a, b, d):
    """Issued tile equivalents vs useful mathematical products, multiply+add=2."""
    bounds(a, b, d)
    past, m = shape(n, c)
    tiles = panels(n, c)
    lo, hi = b*64, min(d*64, m)
    visible = (hi-lo)*(past+lo)+(hi-lo)*(hi-lo+1)//2
    attn = 4*40*128
    gate = 4*5120*17408*64*(b-a)
    work = sum(tiles[b:d])
    return (work / sum(tiles), (b-a)/32, attn*work*64*32, gate, attn*visible)


FIXED = ((0, 8, 16), (8, 16, 24), (16, 24, 32))


def order(n, c):
    """One chunk / full layer after one unchanged QKV, append and expansion.

    Each tuple ends in a completion dependency, not a host synchronization.
    Row indices in 64-row tiles. Edges are previous gate/up and next attention.
    """
    shape(n, c)
    yield "attention", (0, 8)
    for a, b, d in FIXED:
        yield "o_add_norm", (a, b)
        yield "mixed", (a, b, d)
        yield "finish", (a, b)
    yield "o_add_norm", (24, 32)
    yield "gate_up", (24, 32)
    yield "finish", (24, 32)
    yield "join", (0, 32)


def stage_costs(rows):
    """Raw and exclusive per-command seconds. Reject overlap between priced jobs."""
    command = {}
    events = []
    for i, row in enumerate(rows):
        key, (a, b) = tuple(row[:3]), row[7:9]
        if key[0] and key[2] in (4, 7):
            check(key not in command, "duplicate command")
            command[key] = (b-a)/1e9
        events.extend(((a, 1, i), (b, -1, i)))
    active, prev, cover = set(), 0, Counter()
    for time, sign, i in sorted(events):
        if prev < time and active:
            selected = [tuple(rows[j][:3]) for j in active if tuple(rows[j][:3]) in command]
            check(len(selected) <= 1, "overlapping selected commands")
            if selected and len(active) == 1:
                cover[selected[0]] += time-prev
        active.add(i) if sign > 0 else active.remove(i)
        prev = time
    return {key: (v, cover[key]/1e9) for key, v in command.items()}


def price(n, c, edge, costs, rates, measured):
    """Single overlap opportunity at each layer. Duration estimates, never hardware."""
    fa, fg, att, gate, useful = amount(n, c, *edge)
    hot = ((att/2)*(1/rates["qk_chain4096"] + 1/rates["pv_chain4096"]) +
           gate/rates["proj5120"])/1e12
    dual = (useful+gate)/(measured*1e12)
    out = Counter()
    for l in range(39):
        a, ax = costs[c,l,4]
        g, gx = costs[c,l,7]
        raw = a*fa + g*fg
        exclusive = ax*fa + gx*fg
        f = exclusive / raw
        branch_floor = max(a*fa, g*fg)
        out["raw"] += raw
        out["exclusive"] += exclusive
        out["issued_tops"] += (att+gate)/1e12
        out["useful_tops"] += (useful+gate)/1e12
        for key, bound in (("independent", 0), ("hot", hot), ("dual", dual)):
            saved = raw - max(branch_floor, bound)
            # Discount credit when another command was active. Charge losses in full.
            out[key] += saved * f if saved > 0 else saved
        out["independent_raw"] += raw - branch_floor
        out["hot_raw"] += raw - max(branch_floor, hot)
    out["hot_100us"] = out["hot"] - 39*100e-6
    return out


def analyze(n, r, ac, rates, dual):
    trace = r["read"](r["TRACE"].format(n))
    meta = r["read"](r["PROFILE"].format(n))
    r["profile"](n, trace, meta)
    times = stage_costs(trace["rows"])
    duration = meta["profile_s"]
    sample = ac["lengths"][str(n)]
    current = sample["mean_s"]["current"]
    original = sample["mean_s"]["original"]
    prev = dual["lengths"][str(n)]
    check(prev["passed"] is False and sample["paired_wins"] == 4, "wrong study")
    cases = n//WIDTH[n]-1
    check(len(times) == cases*39*2, "command inventory")
    basis = prev["pair_useful_tops"][1]
    keys = ("independent_raw", "independent", "dual", "hot_raw", "hot", "hot_100us")
    choices = list(partitions())
    total, best, band_count = Counter(), Counter(), Counter()
    for c in range(1, cases+1):
        table = {edge:price(n, c, edge, times, rates, basis)
                 for edge in combinations(CUTS, 3)}
        for edge in FIXED:
            total.update(table[edge])
        for key in keys:
            # Give the retrospective oracle free choice, including unchanged.
            saving, neg_pairs = max((sum(table[e][key] for e in variant),
                                      -len(variant)) for variant in choices)
            best[key] += saving
            band_count[key] -= neg_pairs
    operations = total["issued_tops"]
    useful = total["useful_tops"]
    windows = len(FIXED)*39*cases
    budget = total["raw"] - duration*.03
    # Counterfactual one extra cold refill per additional band for O and MLP.
    cold = windows*(5120*5120+3*5120*17408)*9//16
    margin = total["hot"]-.03*duration
    check(budget > windows*100e-6 and len(choices) == 128 and FIXED in choices, "budget")
    percent = lambda t: round(100*t/duration, 4)
    peak_bytes = max(2*5120*m+4096*(past+m)
                     for past,m in [shape(n,c) for c in range(1,cases+1)])
    return dict(
        n=n, ac_current_s=current, ac_original_s=original,
        correct_fields_per_panel=sample["correct_fields_per_panel"],
        observed_sample_gib=sample["peak_gib"]["current"], profile_s=duration,
        needed_pct_current_for_original={str(k):percent(duration*(1-(1-k/100)*original/current))
                                         for k in (30,60)},
        current_3pct_seconds=round(.03*current,6),
        q_and_dense_live_peak_bytes=peak_bytes, mixed_windows=windows,
        prior_dual_useful_tops=round(basis,4),
        prior_dual_saved_pct=round(prev["saved_pct"],4),
        fixed_512=dict(paired_raw_s=round(total["raw"],6),
                        paired_exclusive_s=round(total["exclusive"],6),
                        issued_trillion_ops=round(operations,6), useful_trillion_ops=round(useful,6),
                        min_issued_tops_raw=round(operations/budget,4),
                        min_useful_tops_raw=round(useful/budget,4),
                        min_pair_reduction_pct_raw=round(3*duration/total["raw"],4),
                        min_useful_tops_raw_100us=round(useful/(budget-windows*100e-6),4),
                        margin_hot_us_per_window=round(margin*1e6/windows,3),
                        cold_refill_scenario_bytes=cold,
                        cold_refill_gbs_using_whole_margin=round(cold/margin/1e9,2) if margin>0 else None,
                        saved_pct_current={key:percent(total[key]) for key in keys}),
        partitions_per_chunk=len(choices),
        oracle_windows_per_run={key:band_count[key]*39 for key in keys},
        oracle_saved_pct_current={key:percent(best[key]) for key in keys})


def report():
    for path in PINS:
        checked(path)
    r = runpy.run_path(str(ROOT/FRONTIER))
    ac, hot, dual = (r["read"](r[k]) for k in ("AC", "RATES", "DUAL"))
    check(ac["plan"] == hot["ac_plan"] and ac["cache_audits"] == 4 and
          ac["timed_predictions"] == 1024 and dual["exact"] is True and
          dual["advance"] is False and r["WIDTH"] == WIDTH, "bad control")
    sources = json.loads(checked(HISTORY))["sources"]
    check(sources["M5AttentionNext.swift"] == PINS["scripts/first_read/M5AttentionNext.swift"],
          "mismatched operator")
    rates = {k:v["useful_tops"] for k,v in hot["fastest_by_class"].items()}
    return dict(schema=1, dispatch=False, ac_plan=ac["plan"], sources=sources,
                rows=[analyze(n, r, ac, rates, dual) for n in WIDTH])


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
