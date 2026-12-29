"""Offline one-sided coverage test for exact P × V work elision. No dispatch."""
from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
import json
import math
from pathlib import Path
from struct import pack, unpack

ROOT = Path(__file__).resolve().parents[2]
AC = "docs/prefill/project-cycle2/evidence/ac-02/verified.json"
BASE = "docs/prefill/project-cycle/evidence/tail-{0}/"
PAIR = BASE + "verified.json"
GPU = BASE + "records/dictionary-gpu-{0}.metal.json"
RATES = "Research/ProjectArithmeticRates/report.json"
HISTORY = "Research/ProjectHistoryBudget/report.json"
GEN = "scripts/first_read/m5_attention_next_source.py"
CORE = "scripts/first_read/m5_core_stage.py"
CLOCK = "scripts/first_read/project_gpu.swift"
PINS = {
    AC: "5949a3f609fa9a44cdb68d84d50999c2856ae08508865abe5427e71c825ed246",
    PAIR.format(8192): "94a1f7d35768ddee08c83377cba90f766b0349f494111dc455ad75db50e9e1bd",
    PAIR.format(32704): "5e629ce1654be93910fb3d83c765219b0c37794183d2f038941eaa6eb0e2da22",
    GPU.format(8192): "cbe71362e78b5027d2900c8fb8f16ce2ac741eb7fce25b5cbacbfb11f78bbfcf",
    GPU.format(32704): "bf67af6f0b51126d654165b5af3e5135bde618fa340bb93788d71370941fadd0",
    RATES: "5ed046ab119e0e156fa9cb7f508f1a8eaa93a96c5b47bad2a828762d2eb8f146",
    HISTORY: "d7f5093149b181e309c9c50adb43f3c7f9eebae382879bc619c28c9bced24f3e",
    GEN: "d39e20e8f7ad1adde849eb37eec3fc1988e74960a250a8a18a2c89d2523f7b74",
    CORE: "c80f0f8d8273ef279dc43107b2d8bb859c4deefa0d7fe163c9bf66e695c989a6",
    CLOCK: "fba916f3bd081b74fee7632c85a6ee077afed57257908f3df9cba89c36d716ff",
}
SOURCE = "7f15d58f1b7c5bd3102eec0241b3c75833956e56d8e2787415ee6851f2a2e040"
WIDTH = {8192: 2048, 32704: 2044}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def load():
    data = {}
    for k, pin in PINS.items():
        path = ROOT / k
        check(path.is_file() and not path.is_symlink(), "missing " + k)
        raw = path.read_bytes()
        check(sha256(raw).hexdigest() == pin, "input changed " + k)
        data[k] = json.loads(raw) if k.endswith(".json") else raw.decode()
    check(data[HISTORY]["sources"]["M5AttentionNextSource.swift"] == SOURCE
          and "min(kb_lim, min(kb_min_causal, NK_aligned))" in data[CORE]
          and "BQ = 64, BK = 32, BD = 128, BV = 128, WM = 4" in data[GEN]
          and "Stile.template row_bin_op<ExpSubOp>" in data[GEN]
          and "otile_t::NAXFrag_t::mma" in data[GEN]
          and "cacheWrite, expansion, attention, output" in data[CLOCK], "stage mismatch")
    ac = data[AC]
    check(ac["plan"] == data[RATES]["ac_plan"] and ac["cache_audits"] == 4
          and ac["timed_predictions"] == 1024, "wrong AC control")
    return data


def shape(n, chunk):
    """Count 16-query × 16-key score fragments, all 40 heads in one layer."""
    check(type(n) is int and n in WIDTH and type(chunk) is int and
          0 <= chunk < n // WIDTH[n], "shape")
    w = WIDTH[n]
    start = w * chunk
    m = min(w, n - 1 - start)
    total = masked = eligible = 0
    for q in range(0, m, 64):
        # kb_lim includes all K32 slabs needed by any one of the four groups.
        limit = (start + min(q + 64, m) + 31) // 32
        total += 8 * limit
        for g in range(4):
            last = start + min(q + 16 * (g + 1), m)  # exclusive
            check(start + q + g * 16 < last, "empty subgroup")
            masked += 2 * limit - (last + 15) // 16
        visible = (start + q) // 32
        # No query tails, length/diagonal edges, mixed old/live slab or slab zero.
        seam = int(start % 32 != 0 and start // 32 < visible)
        if q + 64 <= m:
            eligible += 8 * max(0, visible - 1 - seam)
    valid = m * start + m * (m + 1) // 2
    check(0 <= masked + eligible <= total and valid <= (total-masked)*256, "mask")
    return m, total*40, masked*40, eligible*40, valid*40


def union(rows):
    total = end = 0
    for a,b in sorted((r[7], r[8]) for r in rows):
        check(0 <= a < b, "bad interval")
        total += max(0, b - max(a,end))
        end = max(end,b)
    return total


def minimum(items, gap):
    """Fewest eligible fragments by spending the most expensive first."""
    count = 0
    for price, cap in sorted(items, reverse=True):
        check(price > 0 and cap >= 0, "price")
        if price * cap >= gap:
            return count + max(0, math.ceil(gap / price))
        count += cap
        gap -= price * cap
    return None


def upper(items, hits):
    """Most favorable savings if at most hits candidate fragments could skip."""
    check(type(hits) is int and 0 <= hits <= sum(q for _,q in items), "witness count")
    credit = 0
    for price, cap in sorted(items, reverse=True):
        credit += min(cap, hits) * price
        hits -= min(cap, hits)
    return credit


def budget(d, n, hits=None):
    check(type(n) is int and n in WIDTH, "unknown length")
    ac = d[AC]["lengths"][str(n)]
    base = d[RATES]["lengths"][str(n)]
    check(ac["mean_s"] == base["ac_means_s"], "mismatched controls")
    orig, now = [F(str(ac["mean_s"][k])) for k in ("original", "current")]
    check(all(math.isclose(float(orig*x), ac["target"+k+"_s"], abs_tol=1e-10, rel_tol=0)
              for k,x in [("30",F(7,10)), ("60",F(4,10))]), "denominator")
    pair, trace = d[PAIR.format(n)], d[GPU.format(n)]
    rows = trace["rows"]
    layout = [shape(n,c) for c in range(n // WIDTH[n])]
    check(pair["power"] == "AC Power" and trace["n"] == pair["n"] == n
          and pair["matched_predictions"] == 64 and union(rows) == round(pair["gpu"]["covered_s"]*1e9)
          and [tuple(r[:4]) for r in rows if r[2]==4] ==
          [(c,l,4,a[0]) for c,a in enumerate(layout) for l in range(39)], "profile")
    def wanted(r):
        return r[2] == 4 and (n == 8192 or r[0] > 0)
    selected = [r for r in rows if wanted(r)]
    full = union(selected)
    excl = union(rows) - union(r for r in rows if not wanted(r))
    check(full == sum(r[8]-r[7] for r in selected), "overlapping attention commands")
    scale = now / F(str(pair["profile_s"])) / 10**9
    all_frag, masked, candidates, valid = [sum(layout[r[0]][k] for r in selected)
                                           for k in range(1,5)]
    prior = d[HISTORY]["lengths"][str(n)]
    if n == 32704:
        resident = prior["resident_only"]
        check(resident["score_slots"] == all_frag*256 and
              resident["invalid_slots"] == all_frag*256-valid, "resident schedule")
    # Credit by attributed duration per padded PV fragment in each command.
    price = [(scale*(r[8]-r[7])/layout[r[0]][1], layout[r[0]]) for r in selected]
    ceiling = [(p,s[3]) for p,s in price]
    half = [(p/2,cap) for p,cap in ceiling]
    half_max = upper(half,candidates)
    helper = d[RATES]["fastest_by_class"]["pv_chain4096"]["useful_tops"]
    gaps = {"three_from_current": now*F(3,100), "thirty_from_original": now-orig*F(7,10),
            "sixty_from_original": now-orig*F(4,10)}
    goals = {}
    for k,gap in gaps.items():
        need = minimum(half,gap)
        goals[k] = dict(gap_s=float(gap), minimum_if_all_stage_credit=minimum(ceiling,gap),
                        minimum_if_half_credit=need,
                        half_credit_best_pct=100*need/candidates if need is not None else None,
                        half_credit_uniform_pct=float(100*gap/half_max),
                        half_plus_one_pct_check_minimum=minimum(half,gap+scale*full/100))
    return dict(route=prior["route"], geometry_is_proxy=n==8192, commands=len(selected),
                original_s=float(orig), current_s=float(now), profile_s=pair["profile_s"],
                selected_profile_s=[excl/1e9,full/1e9],
                transferred_selected_s=[float(excl*scale),float(full*scale)],
                fragments=all_frag, masked_only=masked, eligible=candidates,
                invalid_slots=all_frag*256-valid, eligible_logical_v_bytes=candidates*16*128*2,
                eligible_scalar_words=candidates*256, eligible_pv_mma=candidates*4,
                one_count_per_subgroup_bytes=len(selected)*32*40*4*4,
                masked_only_half_credit_s=float(sum(p*s[2]/2 for p,s in price)),
                eligible_half_credit_s=float(half_max),
                eligible_hot_proxy_s=candidates*2*16*16*128/1e12/helper, goals=goals,
                supplied_upper_count=hits,
                supplied_best_half_credit_s=None if hits is None else float(upper(half,hits)))


def safe_words(p, v, acc):
    """Sufficient IEEE condition for omitting one K16 × 32-column PV call."""
    for words, bits, count in ((p,32,256), (v,16,512), (acc,32,512)):
        check(len(words) == count and all(type(x) is int and 0 <= x < 1 << bits for x in words),
              "word layout")
    return (all((x & 0x7fffffff) == 0 for x in p)
            and all((x & 0x7f80) != 0x7f80 for x in v)
            and all(x == 0 or 0 < ((x >> 23) & 255) < 255 for x in acc))


def witness():
    # Online denominator is 1 before this slab. A half with 16 weights 2^-64
    # and one V=1 per row leaves it unchanged but contributes a normal BF16.
    def f32(x):
        return unpack(">f",pack(">f",x))[0]
    p = f32(2.**-64)
    denom = f32(1+16*p)
    check(denom == 1 and p > 0, "small weight")
    def bfword(x):
        bits = pack(">f",x)
        check(bits[2:] == bytes(2), "not exactly BF16")
        return bits[:2].hex()
    return dict(denominator=denom, ordered_bf16=bfword(p/denom), dropped_bf16=bfword(0.),
                zero_added=bfword(f32(-0.+0.)), zero_omitted=bfword(-0.))


def report():
    d = load()
    return dict(ac_plan=d[AC]["plan"], source=SOURCE, measured_coverage=False,
                schedule_trial=False, witness=witness(),
                lengths={n:budget(d,n) for n in WIDTH})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--upper", nargs=2, type=int, metavar=("LENGTH","COUNT"),
                        help="hypothetical upper count, no eligibility or performance claim")
    a = parser.parse_args()
    data = budget(load(),*a.upper) if a.upper else report()
    print(json.dumps(data,sort_keys=True,indent=2,allow_nan=False))
