"""Offline pricing for the M5 G64 FFN. Published measurements only."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median
import json
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HELPER = HERE.parent / "ProjectSpeedFrontier/frontier.py"
HELPER_PIN = "dd1f61c99c833121f969244d42b307c785c0814a15384badce41a51520b66bc6"
BASE = ROOT / "docs/prefill/project-cycle2/evidence"
PINS = {
    "rolling-01": ("ca71d13cd00e4e59e64b93e49155a36893e9ac92e9394a6ce4271803d5edd101",
                   "b3baa3cfa6cefad0199402ceaacc3d24526ed70cb132e595396031e243985086"),
    "operand-01": ("ae97c412b1d91ef9709b54f38fc511dfd559d7061f4a5ae54c99d6a994b572da",
                   "9ababd7942ff27b36cd668e6b4fb6e915fc1a232bebf02aaf067440ad49fe6ae"),
    "locality-01": ("9c987f6618ebc0ecc1a34a4a6e52701ef5b71bcc94f6a629578fd46d2ea6732e",
                    "abef82ffe66ded9fa91afc13f668ac87a68fe4594f9ff69588cd56c7d7db224a"),
}
HALF = "9ccb2359465cc2024272de9a2baf17f6b142377b5715e95d44e9df25528e0d6b"
WORD = "f512ecc2e0ee26dc30c831092e20b343f94c8e3e912f235839dcf564b62b1eeb"
K, N = 5120, 17408
WIDTHS = {8192: 2048, 32704: 2044}
ORDERS = {"pooled": range(2,10), "AB": (2,3,8,9), "BA": (4,5,6,7)}
TARGET = 0.03


def check(test, why):
    if not test:
        raise ValueError(why)


def pinned(path, digest):
    raw = path.read_bytes()
    check(not path.is_symlink() and sha256(raw).hexdigest() == digest, "source identity")
    return raw


def load():
    pinned(HELPER, HELPER_PIN)
    f = runpy.run_path(str(HELPER))
    studies, anchors = {}, None
    for label, (raw_pin, score_pin) in PINS.items():
        score = json.loads(pinned(BASE / label / "verified.json", score_pin))
        check(score["power"] == "AC Power" and score["real_checkpoint"]
              and score["synthetic_activations"] and score["all_exact"]
              and not score["reader_test_authorized"], "wrong panel")
        lines = pinned(BASE / label / "data/records/samples.jsonl", raw_pin).splitlines()
        rows = [r for r in map(json.loads, lines) if "times" in r]
        reference = {(r["layer"],r["m"]): [r[k] for k in ("input","weights","refs","seed")] for r in rows}
        check(len(rows) == 12 and set(reference) == {(l,m) for l in (0,19,38)
              for m in (2048,2047,2044,2043)} and (anchors is None or anchors == reference),
              "unmatched checkpoint inputs")
        for r in rows:
            trial = r["times"]["ffn"]
            check(r["errors"] == 0 and r["fp32_products"] == 7
                  and r["checked_bf16"] == (120 if r["m"]>=2047 else 80)
                  and [a for a,_,_ in trial] == [0,1,0,1,1,0,1,0,0,1]
                  and all(ns>0 and peak>0 for _,ns,peak in trial), "FFN order or parity")
        studies[label] = rows, score["lengths"]
        anchors = reference
    half = json.loads(pinned(BASE / "half-01/verified.json", HALF))
    check(half["arithmetic_exact"] and half["synthetic_only"] and half["complete"], "half screen")
    return f, studies, {r["shape"]:r["hot"]["tops"][0] for r in half["results"][:2]}


def bundles(studies, n, need):
    """Logical TOP/s averaged over three layers, including the activation in the time."""
    w = WIDTHS[n]
    ops = 6*(n-1)*K*N
    result = {}
    for order, indices in ORDERS.items():
        arms = {}
        for name, (records, scores) in studies.items():
            samples = {}
            for r in records:
                if r["m"] in (w,w-1):
                    trial = [r["times"]["ffn"][i] for i in indices]
                    samples[r["layer"],r["m"]] = [median(t for a,t,_ in trial if a == arm)
                                                   for arm in (0,1)]
            arms[name] = samples

        def layer_ns(cases, arm):
            return sum((n//w-1 if m==w else 1)*v[arm] for (layer,m),v in cases.items())/3

        # Optimistic selection among three *stock* medians at each identical layer and m.
        best = {k:[min(sample[k][0] for sample in arms.values())] for k in samples}
        result[order] = {}
        key = {"pooled":"saved_pct","AB":"ab_saved_pct","BA":"ba_saved_pct"}[order]
        for label, sample in arms.items():
            a, b = (layer_ns(sample,i) for i in (0,1))
            observed = 100*(1-b/a)
            sealed = studies[label][1][str(n)]["ffn_only"]
            check(abs(observed-sealed[key]) < 1e-9, "order replay")
            if order == "pooled":
                check(a==sealed["control_ns"] and b==sealed["candidate_ns"], "weighted replay")
            result[order][label] = dict(stock_layer_ms=round(a/1e6,4),
                stock_tops=round(ops/(1000*a),4), required_tops=round(ops/(1000*a*(1-need)),4),
                max_layer_ms=round(a*(1-need)/1e6,4), tested_saved_pct=round(observed,4),
                stock_mosaic_saved_pct=round(100*(1-layer_ns(best,0)/a),4))
    return result


def exclusive(rows):
    """Nanoseconds in which a single measured command was active."""
    events = defaultdict(list)
    for i, row in enumerate(rows):
        a,b = row[7:9]
        check(type(a) is type(b) is int and 0<=a<b, "GPU interval")
        events[a].append(i)
        events[b].append(i)
    active, last, paid = set(), 0, [0]*len(rows)
    for t, updated in sorted(events.items()):
        if len(active) == 1:
            paid[next(iter(active))] += t-last
        active.symmetric_difference_update(updated)
        last = t
    return paid


def profile(f, studies, ac, n):
    pair = f["read"](f["PROFILE"].format(n))
    trace = f["read"](f["TRACE"].format(n))
    hist, ops, rates = f["profile"](n,trace,pair)
    rows = trace["rows"]
    ns = round(pair["profile_s"]*1e9)
    solo = exclusive(rows)
    stage = {s:sum(t for r,t in zip(rows,solo) if r[2]==s) for s in (4,7,8,9)}
    check(all(stage[s] == hist[(s,)] for s in stage) and bool(stage[8]) == (n==8192),
          "command accounting")
    charged = stage[7]+stage[9]
    block = charged+stage[8]
    # Long history applies only after the first chunk. No separate conversion credit.
    att = sum(t for r,t in zip(rows,solo) if r[2]==4 and (n==8192 or r[0]>0))
    demand = TARGET*ns
    measurements = ac["lengths"][str(n)]
    mean = {k:round(sum(v.values())/4,11) for k,v in measurements["per_document_s"].items()}
    check(all(abs(mean[k]-a)<1e-9 for k,a in measurements["mean_s"].items()), "AC mean")
    money = mean["current"]
    proj = [(r, r[8]-r[7], t) for r,t in zip(rows,solo) if r[2] in (7,9)]
    check(len(proj) == 78*(n//WIDTHS[n]) and
          sum(t for _,t,_ in proj) == sum(f["assign"](hist,(7,9),False).values()), "overlap")
    commands = {}
    for s in (7,9):
        items = [(r,t) for r,t,_ in proj if r[2] == s]
        name = f["NAMES"][s]
        rates_obs = [2*r[3]*K*N*(2 if s==7 else 1)/(1000*t) for r,t in items]
        commands[name] = dict(count=len(items), fastest_ms=min(t for r,t in items)/1e6,
            observed_max_tops=round(max(rates_obs),4), aggregate_tops=rates[name]["useful_tops"])
    envelope = {}
    for dims,tag in [((2,),"role"),((2,3),"role_m"),((2,3,1),"role_m_layer")]:
        best, saved, discount = {}, 0, 0
        for r,t,_ in proj:
            key = tuple(r[i] for i in dims)
            best[key] = min(best.get(key,t),t)
        for r,t,owned in proj:
            delta = t-best[tuple(r[i] for i in dims)]
            saved += delta
            discount += delta*owned/t
        envelope[tag] = dict(all_credit_pct=round(100*saved/ns,5),
            solo_pro_rata_pct=round(100*discount/ns,5),
            residual_attention_pct=round(100*max(demand-discount,0)/att,5))
    def pct(part):
        return round(100*part,5)
    word = json.loads(pinned(BASE / "word-01/verified.json", WORD))
    stats = word["lengths"][str(n)]["stats"]["all"]
    check(word["real_checkpoint"] and word["all_exact"] and stats["no_extra_peak_mlx"]
          and not stats["clears_threshold"] and stats["both_orders_faster"], "word precedent")
    partner = {}
    for tag in ORDERS:
        record = stats if tag=="pooled" else stats["by_order"][tag]
        gain = record["saved_pct"]/100
        partner[tag] = dict(prior_block_saved_pct=pct(gain),
                            required_attention_pct=pct(max(0,demand-gain*block)/att))
    return dict(ac_mean_s=mean, ac_current_three_pct_s=round(money*TARGET,6),
        trace_s=ns/1e9, trace_exclusive_ns={str(k):v for k,v in stage.items()},
        history_or_short_attn_exclusive_ns=att,
        observed_command=commands, fastest_replay=envelope,
        required_gate_down_pct=pct(demand/charged), required_with_activation_pct=pct(demand/block),
        required_attention_pct_after_gate_down={str(p):pct(max(0,demand-p/100*charged)/att)
                                                for p in (0,2,4)},
        joint_equal_pct=pct(demand/(charged+att)),
        joint_four_pct_projected_wait_saved_pct=pct(.04*(charged+att)/ns),
        word_sensitivity=partner, prior_word_all_tops=stats["useful_candidate_tops"],
        suffix_panels_including_partial=39*(n//WIDTHS[n])*32*(N//64*2+K//64),
        quarter_suffix_required_pct={k:{"free":pct(4*demand/t), "one_pct_tax":pct(4*(demand/t+.01))}
            for k,t in (("down",stage[9]),("gate_down",charged))},
        real_weight_ffn=bundles(studies,n,demand/block))


def report():
    f, studies, hot = load()
    ac = f["read"](f["AC"])
    check(ac["cache_audits"]==4 and ac["timed_predictions"]==1024, "AC identity")
    return dict(AC=ac["plan"], half_synthetic_bf16_hot_tops=hot,
                lengths={str(n):profile(f,studies,ac,n) for n in WIDTHS},
                arithmetic_rejection=runpy.run_path(str(HERE/"suffix.py"))["report"](),
                interpretation="Measured commands and real-weight controls, conditional repricing. "
                               "No peak, runtime eligibility or speed claim.", launch=False)


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
