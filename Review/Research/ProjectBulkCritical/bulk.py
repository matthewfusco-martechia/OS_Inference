"""Frozen CPU-only veto of a single narrow dot per ordered BF16 K16 update."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
from math import ceil, gcd
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[2]
D = "docs/prefill/project-cycle2/evidence/"
SOURCE = {
    "Research/ProjectSpeedFrontier/frontier.py": "dd1f61c99c833121f969244d42b307c785c0814a15384badce41a51520b66bc6",
    "Research/ProjectK16Cases/cases.py": "f88559e84cef1ba8790e9472f51541b33539d154ebfb5f07f06dadace44a58cc",
    "Research/ProjectDeviceMatrixPlan/proof.py": "cbe83ac79f4691dc19490e7c29a4b3990ec0c74072766b127201c6defd7eb67e",
    "Research/ProjectExactCodes/proof.py": "2253bdd574ae982b18d51d8d33e3e782d2b866e65d5b7396614410cbe3a7e908",
    "Research/ProjectTightCache/geometry.py": "11f0d9b7947094f731e638345d7992187d5a8fa40c55aef66aa8982249926882",
    "scripts/first_read/m5_packed_source.py": "3381f0f7e463b82d38720dd39361f0c1b005edfd62d9d017cbc2efb2ab9da04d",
    "scripts/first_read/m5_unified_fusion_source.py": "113f546aac742acd5fad7705e7412cc144dff7d9124a24c7ee62f6c042de173f",
    D+"matrix-plan-01/verified.json": "75ef8f0497aea271caafb69bfe9e0d7e99c02742931dadbe97a6cb03f994b383",
    D+"half-01/verified.json": "9ccb2359465cc2024272de9a2baf17f6b142377b5715e95d44e9df25528e0d6b",
    D+"point-01/verified.json": "478ed6d8b3a39df77d50ba3cca184c60b0b7daf806f539f0d012c7a7f351291a",
}
PANEL = struct.Struct("<768H")
OPS = 2*16*32*16  # source work units, not physical instruction counts


def require(ok, why):
    if not ok:
        raise ValueError(why)


def frozen(key, data=None):
    if data is None:
        p = ROOT/key
        require(p.is_file() and not p.is_symlink(), "missing frozen source")
        data = p.read_bytes()
    require(sha256(data).hexdigest() == SOURCE[key], "source digest")
    if key.endswith(".json"):
        return json.loads(data)
    if key.startswith("Research/"):
        scope = dict(__file__=str(ROOT/key), __name__="pinned")
        exec(compile(data, key, "exec"), scope)
        return scope


def signature(m, limit):
    """Remove precisely all prime factors representable in a narrow significand."""
    require(type(m) is int and m >= 0 and limit in (15, 127), "magnitude")
    if not m:
        return 0
    for d in range(2, limit+1):
        while m % d == 0:
            m //= d
    return m


SIG = {b: [signature(m, b) for m in range(256)] for b in (15, 127)}


def unpack(words):
    """Ignore signs conservatively. All magnitudes share a power-of-two unit."""
    require(len(words) == 768 and all(type(x) is int and 0 <= x <= 65535 for x in words),
            "K16 words")
    fields = [((x >> 7) & 255, x & 127) for x in words]
    require(max(e for e, m in fields) < 255, "nonfinite BF16")
    unit = min((max(1, e) for e, m in fields if e or m), default=1)
    mant = [m+128 if e else m for e, m in fields]
    mag = [m << (max(1, e)-unit) if m else 0 for m, (e, _) in zip(mant, fields)]
    return mant, mag


def rows(flat):
    return [flat[i:i+16] for i in range(0, len(flat), 16)]


def support_cap(a):
    """Necessary maximum nonzero K coordinates of ANY counterpart column.

    With dense A, two live K coordinates need proportional residual-prime
    signatures across the 16 rows, regardless of B and the output scales.
    """
    require(len(a) == 16 and all(len(row) == 16 for row in a), "A geometry")
    if any(0 in r for r in a):
        return None
    groups = Counter()
    for col in zip(*a):
        d = gcd(*col)
        groups[tuple(x//d for x in col)] += 1
    return max(groups.values())


def exceptions(tags):
    """Each positive tag is one product stripped of all primes <= limit."""
    counts = Counter(t for t in tags if t)
    return sum(counts.values()) - max(counts.values(), default=0)


def too_wide(mags):
    """Even arbitrary per-term signs cannot fix an overly wide common grid."""
    d = gcd(*mags)
    return bool(d and max(mags) > 255*255*d)


def mixed(prods, width):
    """Charge a whole K strip iff it is mixed even with its own arbitrary scale."""
    require(len(prods) == 16 and width in (4, 8), "correction extent")
    return width*sum(len(set(prods[i:i+width])-{0}) > 1 for i in range(0,16,width))


def census(data, expected):
    require(type(data) is bytes and 0 < len(data) == expected*PANEL.size, "panel count")
    total = expected*512
    result = dict(panels=expected, output_updates=total, products=total*16)
    decoded = [unpack(words) for words in PANEL.iter_unpack(data)]
    for b, label in ((15, "fp8"), (127, "s8"), (None, "u8_common_grid")):
        bad = veto = extra = 0
        caps = Counter()
        k4 = k8 = 0
        for mant, mag in decoded:
            mat = rows([SIG[b][m] for m in mant] if b else mag)
            if b:
                cap = support_cap(mat[:16])
                caps[str(cap) if cap else "unknown"] += 1
            before = bad
            for a in mat[:16]:
                for w in mat[16:]:
                    prods = [x*y for x, y in zip(a, w)]
                    if b:
                        count = exceptions(prods)
                        bad += count > 0
                        extra += count
                        if b == 127:
                            k4 += mixed(prods,4)
                            k8 += mixed(prods,8)
                    else:
                        bad += too_wide(prods)
            veto += bad > before
        entry = dict(vetoed_panels=veto, vetoed_updates=bad,
                     unrefuted_update_pct_max=round(100*(total-bad)/total, 5))
        if b:
            entry.update(min_exception_terms=extra,
                         min_exception_physical_pct=round(100*extra/(total*16), 5),
                         any_rhs_max_support_histogram=dict(caps))
        if b == 127:
            entry["mixed_physical_terms_min"] = {"k4":k4,"k8":k8,"k16":16*bad}
        result[label] = entry
    return result


def price_alternatives(groups, delta, factor=None, overhead=0):
    """Charge once per command. Free cherry-picking of expensive K64 blocks.

    Each pair is (assigned seconds, count of complete 64^3 blocks).
    A None factor gives zero execution time on replaced blocks.
    """
    require(groups and all(type(cost) in (int, F) and cost >= 0 and type(count) is int and count > 0
                           for cost, count in groups) and delta > 0 and overhead >= 0
            and (factor is None or type(factor) is int and factor > 1), "sensitivity inputs")
    avoid = F(1) if factor is None else 1-F(1, factor)
    needed = F(delta+overhead)/avoid
    total = sum(cost for cost, _ in groups)
    volume = sum(count for _, count in groups)
    require(total > 0, "no billed time")
    out = dict(time_coverage_pct=round(float(100*needed/total), 5),
               reachable=needed <= total, best_blocks_min=None, best_physical_pct_min=None)
    if needed <= total:
        left, blocks = needed, 0
        for cost, count in sorted(groups, key=lambda pair:F(*pair), reverse=True):
            if left <= cost:
                blocks += ceil(left*count/cost)
                break
            left -= cost
            blocks += count
        out.update(best_blocks_min=blocks, best_physical_pct_min=round(100*blocks/volume, 5))
    return out


def projection_charges(r, trace, pair, n, current):
    """Split intervals among concurrent selected commands, veto outside overlap."""
    hist, ops, _ = r["profile"](n, trace, pair)
    rows_ = trace["rows"]
    shapes = r["SHAPES"]
    roles = set(shapes)
    exposed = sum(r["assign"](hist, roles, True).values())
    ids = {i for i, row in enumerate(rows_) if row[2] in roles}
    active = r["spans"]([row[:2]+[i]+row[3:] for i, row in enumerate(rows_)])
    costs = r["assign"](active, ids, True)
    require(sum(costs.values()) == exposed, "overlap accounting")
    scale = current/(F(str(pair["profile_s"]))*10**9)
    groups = []
    for i in sorted(ids):
        row = rows_[i]
        k, cols = shapes[row[2]]
        require(k%64 == cols%64 == 0 and 1984 < row[3] <= 2048, "K64 geometry")
        groups.append((scale*costs[i], 32*(k//64)*(cols//64)))
    return groups, sum(ops[i] for i in shapes)


def drill(current, delta30, cost, synthetic):
    """Sensitivity only. Weight proxy K16 panels by their projection work."""
    six = 7168+5120+34816
    weights = {"projection":six,"down":17408}
    out = {}
    for key in ("k4","k8","k16"):
        slow = sum(w*F(synthetic[role]["s8"]["mixed_physical_terms_min"][key],
                       synthetic[role]["products"]) for role,w in weights.items())/sum(weights.values())
        out[key] = dict(optimistic_narrow_share_pct=round(float(100*(1-slow)),5),
                        x2_uniform_credit_projection_cut_pct=round(float(50*(1-slow)),5),
                        x2_uniform_cut_s=round(float(cost*(1-slow)/2),6),
                        x2_uniform_current_cut_pct=round(float(50*cost*(1-slow)/current),5),
                        x2_uniform_meets_30_if_proxy_transfers=cost*(1-slow)/2 >= delta30)
    return out


def budget(r, loaded, n, ac, parent, half, synthetic):
    require(n in (8192, 32704), "length")
    tag = str(n)
    record = ac["lengths"][tag]
    arms = record["per_document_s"]
    require(set(arms) == {"original", "current"} and len(arms["current"]) == 4 and
            arms["current"].keys() == arms["original"].keys(), "AC rows")
    original, current = [sum(F(str(v)) for v in arms[a].values())/4 for a in ("original","current")]
    trace = r["read"](r["TRACE"].format(n))
    pair = r["read"](r["PROFILE"].format(n))
    groups, useful = projection_charges(r, trace, pair, n, current)
    cost = sum(v for v, _ in groups)
    vol = loaded["ProjectDeviceMatrixPlan"]["volume"](n)
    blocks = sum(t for _, t in groups)
    require(blocks == vol["issued_panels"] and useful == vol["useful_ops"]
            and OPS*32*blocks == vol["nominal_padded_ops"], "volume cross-check")
    measured = parent["lengths"][tag]
    require(abs(measured["conditional_sensitivity"]["exclusive"]["projection_s"]-cost) < 1e-7
            and not measured["screen_pass"], "parent disagreement")
    h = half["sensitivity"][tag]
    gates = {}
    for name, wait in (("current3", current*97/100), ("original30", original*7/10),
                       ("original60", original*4/10)):
        d = current-wait
        gates[name] = dict(target_s=round(float(wait), 6), remove_s=round(float(d), 6),
                           all_projection_factor=round(float(cost/(cost-d)), 5),
                           all_projection_padded_tops=round(float(OPS*blocks*32/(cost-d)/10**12),4),
                           **{key:price_alternatives(groups,d,factor,tax*cost)
                              for key,factor,tax in [("free",None,0), ("x2",2,0), ("x4",4,0),
                                                     ("x2_cost_1pct",2,F(1,100))]})
    weights = 39*sum(k*cols for k, cols in r["SHAPES"].values())
    cache = loaded["ProjectTightCache"]["model"](n)["stock"]
    return dict(original_s=float(original),current_s=float(current),profile_s=pair["profile_s"],
                projection_s=round(float(cost),6), projected_charge_pct=round(float(100*cost/current),4),
                proxy_commands=len(groups), padded_k16_calls=blocks*32,
                padded_ops=OPS*blocks*32, useful_ops=useful, gates=gates,
                signed_proxy_sensitivity=drill(current, current-original*7/10, cost, synthetic),
                logical_bytes=dict(affine4_bulk=weights*9//16, one_byte_bulk_alone=weights,
                                   active_cache=cache["active"],stock_cache_reserve=cache["allocated"],
                                   byte_bulk_plus_active_excess_vs_12g=weights+cache["active"]-(12<<30)),
                earlier_measurements=dict(k64_bundle_saved_pct=measured["measured_bundles"]["saved_pct"],
                                          k64_bundle_useful_tops=measured["useful_bundle_tops"],
                                          half_hot_tops=h["hot"]["weighted_tops"],
                                          half_charged_tops=h["charged"]["weighted_tops"]))


def report():
    files = {k:frozen(k) for k in SOURCE}
    loaded = {k.split("/")[1]:v for k,v in files.items() if k.startswith("Research/")}
    r, fixture = loaded["ProjectSpeedFrontier"], loaded["ProjectK16Cases"]
    ac = r["read"](r["AC"])
    parent, half, point = [files[D+n+"/verified.json"] for n in ("matrix-plan-01","half-01","point-01")]
    require(ac["plan"] == parent["ac_plan"] and ac["timed_predictions"] == 1024 and
            ac["cache_audits"] == 4 and parent["complete"] and not parent["reader_test_authorized"]
            and half["complete"] and half["arithmetic_exact"] and not half["promotion"]
            and point["complete"] and not point["consider_real_packed_screen"], "control pins")
    _, _, levels = loaded["ProjectExactCodes"]["levels"](128,15)
    require(levels[0] == 1 and levels[1] == 239/256 and signature(239,127)==239, "affine levels")
    data = dict(fixture["cases"]())
    synthetic = {key:census(data[key], count)
                 for key,count in (("projection",320), ("down",1088), ("qk",8))}
    paths = [r["AC"]]+[r[k].format(n) for n in (8192,32704) for k in ("TRACE","PROFILE")]
    return dict(schema=1, decision="retain original BF16 K16 path", live_eligible=False,
                evidence=dict(SOURCE,**{key:r["PINS"][key] for key in paths}),
                fixture_pin=fixture["PIN"], ac_plan=ac["plan"],
                point_control_candidate_tops=point["orders"]["pooled"]["weighted_tops"],
                synthetic=synthetic,
                modeled={str(n):budget(r,loaded,n,ac,parent,half,synthetic) for n in (8192,32704)},
                scope="Synthetic representation vetoes. No coverage inference on checkpoint, "
                      "hardware rate, live fit, or release authorization.")


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
