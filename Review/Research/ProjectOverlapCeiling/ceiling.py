"""Price a two-chunk issue schedule, using only public command timestamps."""
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "Research/ProjectSpeedFrontier/frontier.py"
MATRIX = {1, 4, 5, 7, 9}
WIDTH = {8192: 2048, 32704: 2044}
THRESHOLD_PCT = 3


def check(ok, what):
    if not ok:
        raise ValueError(what)


def sources():
    check(not HELPER.is_symlink() and sha256(HELPER.read_bytes()).hexdigest()
          == "dd1f61c99c833121f969244d42b307c785c0814a15384badce41a51520b66bc6", "reader drift")
    return runpy.run_path(str(HELPER))


def parse(n, rows):
    """One ordered command chain per (chunk, layer). Keep the final singleton separate."""
    w = WIDTH[n]
    out = {}
    seq = iter(rows)
    for j in range(n // w):
        m = min(w, n - 1 - j*w)
        for layer in range(39):
            chain = {}
            last = 0
            for s in range(10):
                if (s == 3 and j == 0) or (s == 8 and n == 32704):
                    continue
                row = next(seq, None)
                check(type(row) is list and len(row) == 13 and all(type(x) is int for x in row)
                      and row[:4] == [j, layer, s, m], "stage/shape/order")
                check(last <= row[7] < row[8], "bad chain clock")
                last = row[8]
                if s == 3:
                    check(row[4] == 4096*(j*w + m), "bad expansion")
                chain[s] = row[8] - row[7]
            out[j, layer] = chain
    check(next(seq, None) is None, "extra command")
    return out


def dominates(x, y):
    return all(i <= j for i, j in zip(x, y))


def optimum(a, b):
    """Exact minimum for two nonpreemptive chains, two serial lanes and A4 -> B2.

    Labels store finish A, finish B, matrix-free, auxiliary-free, finish A4.
    Enumerate topological orders. A coordinatewise earlier label at equal
    progress can replay any suffix of a later label no later on either lane.
    """
    chains = (list(a.items()), list(b.items()))
    check(4 in a and 2 in b and all(type(d) is int and d > 0 for c in chains for s, d in c),
          "dependency inputs")
    states = {(0, 0): {(0, 0, 0, 0, 0): ()}}
    for _ in range(len(a) + len(b)):
        new = defaultdict(dict)
        for (i, j), labels in states.items():
            for branch, pos in enumerate((i, j)):
                if pos == len(chains[branch]):
                    continue
                s, d = chains[branch][pos]
                lane = 2 if s in MATRIX else 3
                key = (i + 1, j) if branch == 0 else (i, j + 1)
                for old, path in labels.items():
                    dependency = branch == 1 and s == 2
                    if dependency and old[4] == 0:
                        continue
                    start = max(old[branch], old[lane], old[4] if dependency else 0)
                    t = list(old)
                    t[branch] = t[lane] = start + d
                    if branch == 0 and s == 4:
                        t[4] = start + d
                    t = tuple(t)
                    group = new[key]
                    if any(dominates(k, t) for k in group):
                        continue
                    for k in list(group):
                        if dominates(t, k):
                            del group[k]
                    group[t] = path + ((branch, s, start, start+d),)
        states = new
    end, path = min(states[len(a), len(b)].items(), key=lambda e: max(e[0]))
    return max(end), path


def verify(a, b, path):
    """Verify the chosen witness independently of the optimizer."""
    edges = {}
    for branch, s, lo, hi in path:
        check((branch, s) not in edges and branch in (0, 1) and 0 <= lo < hi, "event")
        edges[branch, s] = lo, hi
    check(len(edges) == len(a) + len(b), "count")
    for branch, chain in enumerate((a, b)):
        ready = 0
        for s, d in chain.items():
            lo, hi = edges.get((branch, s), (-1, -1))
            check(ready <= lo and hi-lo == d, "transaction order")
            ready = hi
    check(edges[0, 4][1] <= edges[1, 2][0], "cache crossover")
    for lane in (True, False):
        work = sorted(t for (_, s), t in edges.items() if (s in MATRIX) == lane)
        check(all(h <= l for (_, h), (l, _) in zip(work, work[1:])), "lane overlap")
    return max(t[1] for t in edges.values())


def fixed(a, b):
    """One trace-informed order, no input-specific duration oracle at runtime."""
    order = "a0 a1 b0 a2 b1 a3 a4 a5 b2 b3 a6 b4 b5 a7 b6 a8 b7 a9 b8 b9"
    ends = [0]*4
    cache_safe = 0
    path = []
    for tag in order.split():
        branch, s = int(tag[0] == "b"), int(tag[1])
        chain = (a, b)[branch]
        if s not in chain:
            continue
        lane = 2 if s in MATRIX else 3
        start = max(ends[branch], ends[lane], cache_safe if tag == "b2" else 0)
        ends[branch] = ends[lane] = start + chain[s]
        if tag == "a4":
            cache_safe = ends[lane]
        path.append((branch, s, start, ends[lane]))
    return path


def bytes_at(n, j, s):
    """Boundary payload (before, after, carried through, auxiliary transfer).

    Counts semantic arrays in a direct separate-buffer realization. No physical
    allocation inference. Excludes persistent state from liveness and weights
    from traffic. At layer entry use a joined hidden tensor.
    """
    w = WIDTH[n]
    m = min(w, n - 1 - j*w)
    x, kv, z = 10240*m, 4096*m, 34816*m
    dense = 4096*(j*w + m)
    projected = z * (2 if n == 8192 else 1)
    exposed = 2*x + kv
    return {
        0: (x, 2*x, x, 2*x),
        1: (2*x, exposed, x, 0),
        2: (exposed, exposed, x, kv + 1152*m),
        3: (exposed, 2*x+dense, 2*x, 1152*j*w + kv + dense),
        4: (2*x+dense, 2*x, x, 0),
        5: (2*x, 2*x, x, 0),
        6: (2*x, 2*x, 0, 2*x),
        7: (2*x, x+projected, x, 0),
        8: (x+projected, x+z, x, 3*z),
        9: (x+z, 2*x, x, 0),
    }[s]


def payload(n, j, path):
    """One witness, eagerly releasing dead inputs. Ties release before acquire."""
    events = []
    traffic = 0
    for branch, stage, start, end in path:
        before, after, carry, moved = bytes_at(n, j+branch, stage)
        events.extend(((start, after-carry), (end, carry-before)))
        traffic += moved
    current = peak = sum(bytes_at(n, c, 0)[0] for c in (j, j+1))
    for _, delta in sorted(events):
        current += delta
        peak = max(current, peak)
    check(current == sum(bytes_at(n, c, 9)[1] for c in (j, j+1)), "unbalanced payload")
    return traffic, peak


def ledger(hist):
    """Attribute each interval once. Matrix-matrix overlap is lost on serialization."""
    union = sum(hist.values())
    exclusive = sum(t for active, t in hist.items() if MATRIX.isdisjoint(active))
    matrix = sum(t * sum(i in MATRIX for i in active) for active, t in hist.items())
    serial = sum(t * len(active) for active, t in hist.items())
    return union, exclusive, matrix, serial


def analyze(f, n):
    trace = f["read"](f["TRACE"].format(n))
    profile = f["read"](f["PROFILE"].format(n))
    ac = f["read"](f["AC"])["lengths"][str(n)]
    dual = f["read"](f["DUAL"])["lengths"][str(n)]
    hist, _, _ = f["profile"](n, trace, profile)
    union, exclusive, matrix, serial = ledger(hist)
    cells = parse(n, trace["rows"])
    check(sum(sum(c.values()) for c in cells.values()) == serial, "lost command")
    initial_aux = sum(r[8]-r[7] for r in trace["rows"] if r[1] == 0 and r[2] not in MATRIX)
    # Keep all matrix commands and the entire first layer fixed in the observed timeline.
    fixed_union = sum(f["spans"]([r for r in trace["rows"] if r[1] == 0 or r[2] in MATRIX]).values())
    paired = frozen_order = moved = live = alone = first_gap = 0
    for j in range(0, n // WIDTH[n], 2):
        for layer in range(39):
            a, b = cells[j, layer], cells[j+1, layer]
            ns, events = optimum(a, b)
            check(ns == verify(a, b, events), "wrong finish")
            sequence = fixed(a, b)
            fixed_ns = verify(a, b, sequence)
            check(fixed_ns >= ns, "fixed policy beats the optimum")
            frozen_order += fixed_ns
            if layer == 0:
                first_gap += fixed_ns - ns
            traffic, peak = payload(n, j, sequence)
            moved += traffic
            paired += ns
            live = max(live, peak)
            for branch, s, *_ in events:
                u, v, carry, _ = bytes_at(n, j+branch, s)
                alone = max(alone, u+v-carry)
    total = round(profile["profile_s"] * 1e9)
    check(0 < matrix <= paired <= serial and union <= total, "impossible interval totals")
    current = ac["mean_s"]["current"]
    original = ac["mean_s"]["original"]
    fraction = (union-paired)/total
    scenarios = {}
    for pct in (0, 1, 3):
        # Stretch occupied schedule uniformly, including the auxiliary lane.
        scenarios[str(pct)] = round(100*(union-paired*(1+pct/100))/total, 5)
    return dict(
        observation=dict(profile_ns=total, clean_same_study_s=profile["clean_s"],
                         ac02_current_s=current, ac02_original_s=original,
                         ac02_current_sampled_peak_gib=ac["peak_gib"]["current"],
                         separate_dual01_isolated_saved_pct=dual["saved_pct"]),
        commands_ns=dict(sum=serial, union=union, uncovered=total-union,
                         already_overlapping=serial-union, matrix_sum=matrix,
                         matrix_overlap=matrix-(union-exclusive), aux_sum=serial-matrix,
                         exclusively_auxiliary=exclusive, layer0_aux_sum=initial_aux,
                         exclusively_auxiliary_outside_layer0=union-fixed_union),
        paired_model=dict(layer_pairs=len(cells)//2, min_ns=paired,
                          concurrent_ns=serial-paired, net_ns=union-paired,
                          fixed_order_ns=frozen_order,
                          fixed_order_saved_pct=round(100*(union-frozen_order)/total,5),
                          fixed_order_excess_in_layer0_ns=first_gap,
                          free_aux_with_matrix_union_fixed_pct=round(100*exclusive/total,5),
                          free_aux_with_serial_matrix_pct=round(100*(union-matrix)/total,5),
                          saved_pct_by_schedule_slowdown_pct=scenarios,
                          required_ns_at_3pct=(THRESHOLD_PCT*total+99)//100,
                          margin_ns_at_3pct=union-paired-(THRESHOLD_PCT*total+99)//100,
                          passes_3pct=100*(union-paired)>=THRESHOLD_PCT*total,
                          ac02_s_if_fraction_transfers=round(current*(1-fraction),6),
                          vs_original_saved_pct_if_transferred=round(100*(1-current*(1-fraction)/original),5)),
        payload_model=dict(aux_logical_bytes=moved, logical_GB_per_aux_second=round(moved/(serial-matrix),3),
                           one_chunk_live_bytes=alone, fixed_two_chunk_live_bytes=live))


def report():
    f = sources()
    rows = {str(n): analyze(f, n) for n in WIDTH}
    return dict(schema=1, assumption="fixed command durations, fixed uncovered time, paired layer joins",
                lengths=rows, joint_3pct=all(r["paired_model"]["passes_3pct"] for r in rows.values()),
                grants_launch=False)


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2))
