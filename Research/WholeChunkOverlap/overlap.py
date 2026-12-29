"""Cost a fixed, whole-chunk CPU/GPU handoff. Offline only, no dispatch path."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
A = runpy.run_path(str(HERE / "arithmetic.py"))
require = A["require"]
FRONTIER = "Research/ProjectSpeedFrontier/frontier.py"
SOURCE = "dd1f61c99c833121f969244d42b307c785c0814a15384badce41a51520b66bc6"
PRIOR = "Research/ProjectHeterogeneous/report.json"
PRIOR_SHA = "04695fbca8bcf2a7d0ee956fa2a145b495a1c6fa367ed4ec6a882201d21160a7"
WINDOWS = {8192: (4,), 32704: (3, 3, 3, 3, 2, 2)}
WIDTH = {8192: 2048, 32704: 2044}
JOINT = (1, 4, 5, 7, 9)
FFN = (7, 9)
HIDDEN, INTERMEDIATE, LAYERS = 5120, 17408, 39
TOP = 10**12


def r(x):
    return round(x, 6)


def windows(n):
    require(type(n) is int and n in WIDTH, "unsupported prompt")
    start = 0
    for length in WINDOWS[n]:
        yield range(start, start+length)
        start += length
    require(start*WIDTH[n] == n, "incomplete window schedule")


def rows(n, chunk):
    return min(WIDTH[n], n-1-chunk*WIDTH[n])


def events(n):
    """GPU publishes KV in order. The CPU has no cache ownership."""
    for group in windows(n):
        for layer in range(LAYERS+1):
            for j in group:
                yield ("publish", layer, j, rows(n, j))
                if layer < LAYERS:
                    yield ("start_cpu" if j == group.start else "finish_gpu", layer, j, rows(n, j))
            if layer < LAYERS:
                yield ("join", layer, group.start, rows(n, group.start))
    yield ("singleton", LAYERS+1, n-1, 1)


def validate(n, sequence):
    offset = [0]*(LAYERS+1)
    level = [0]*(n//WIDTH[n])
    pending = None
    expected = iter(sequence)
    count = 0
    for kind, layer, chunk, m in events(n):
        actual = next(expected, None)
        require(actual == (kind, layer, chunk, m)
                and all(type(i) is int for i in actual[1:]), "missing or reordered dependency")
        if kind == "singleton":
            require(pending is None and set(offset) == {n-1} and set(level) == {40}, "premature final row")
        elif kind == "publish":
            require(level[chunk] == layer and offset[layer] == WIDTH[n]*chunk, "causal seam")
            offset[layer] += m
            if layer == LAYERS:
                level[chunk] += 1
        elif kind == "start_cpu":
            require(pending is None, "second CPU owner")
            pending = (layer, chunk)
        elif kind == "finish_gpu":
            require(pending and pending[0] == layer and chunk > pending[1], "wrong GPU window")
            level[chunk] += 1
        else:
            require(pending == (layer, chunk), "unjoined worker")
            pending = None
            count += 1
            level[chunk] += 1
    require(not any(True for _ in expected) and count == LAYERS*len(WINDOWS[n]), "unexpected work")
    return count


def exclusive(n, trace):
    """Credit only time with one active bulk command. All overlaps stay fixed."""
    changes = defaultdict(list)
    stages = set()
    for j, layer, stage, m, _, _, _, start, end, *_ in trace["rows"]:
        key = (j, layer, stage)
        require(all(type(i) is int for i in (*key, m, start, end)) and 0 <= start < end
                and 0 <= j < n//WIDTH[n] and 0 <= layer < LAYERS and 0 <= stage <= 9
                and m == rows(n, j) and key not in stages, "changed command or pitch")
        stages.add(key)
        changes[start].append((key, True))
        changes[end].append((key, False))
    want = {(j, layer, s) for j in range(n//WIDTH[n]) for layer in range(LAYERS)
            for s in range(10) if (s != 3 or j) and (s != 8 or n == 8192)}
    require(stages == want, "partial command trace")
    out, active, last = Counter(), set(), 0
    for t, edits in sorted(changes.items()):
        if len(active) == 1:
            key, = active
            if key[2] in JOINT:
                out[key] += t-last
        for key, entering in edits:
            (active.add if entering else active.remove)(key)
        last = t
    # A fully overlapped command still ran. It receives zero exclusive credit.
    require(not active, "unclosed interval")
    for key in stages:
        if key[2] in JOINT:
            out.setdefault(key, 0)
    return out


@dataclass(frozen=True)
class Lane:
    # Seconds for lead chunk pre-FFN, later GPU chunks and replaced lead FFN.
    pre: float
    later: float
    removed: float
    tops_work: float


def lanes(n, ns, scale):
    for group in windows(n):
        j = group.start
        for layer in range(LAYERS):
            def seconds(chunks, roles):
                return scale*sum(ns[c, layer, s] for c in chunks for s in roles)
            yield Lane(seconds([j], (1, 4, 5)), seconds(group[1:], JOINT),
                       seconds([j], FFN), 6*rows(n, j)*HIDDEN*INTERMEDIATE/TOP)


@dataclass(frozen=True)
class Cost:
    fixed: float
    calls: tuple
    gpu_slow: float = 0
    overlap: float = 1
    join: float = 0
    setup: float = 0

    def __post_init__(self):
        require(self.fixed >= 0 and self.calls and self.gpu_slow >= 0 and 0 <= self.overlap <= 1
                and self.join >= 0 and self.setup >= 0 and
                all(min(c.pre, c.later, c.removed) >= 0 and c.tops_work > 0
                    for c in self.calls), "cost inputs")

    def elapsed(self, rate):
        """Seconds. None means zero service time, never an estimate of actual speed."""
        require(rate is None or rate > 0, "worker rate")
        total = self.fixed + self.setup
        for call in self.calls:
            worker = 0 if rate is None else call.tops_work/rate
            gpu = call.later*(1+self.gpu_slow)
            total += (call.pre*(1+self.gpu_slow) + self.join
                      + gpu + worker - self.overlap*min(gpu, worker))
        return total

    def floor_rate(self, target):
        """Smallest feasible useful TOP/s at 0.001 resolution, or no finite solution."""
        if self.elapsed(None) > target:
            return None
        lo, hi = 0, 1000
        while self.elapsed(hi/1000) > target:
            hi *= 2
            if hi > 10**12:
                return None
        while hi-lo > 1:
            mid = (lo+hi)//2
            if self.elapsed(mid/1000) <= target:
                hi = mid
            else:
                lo = mid
        return hi/1000

    def scenario(self, goal30, goal60):
        minimum = self.floor_rate(goal30)
        return dict(instant_worker_s=r(self.elapsed(None)), min_tops_30=minimum,
                    max_uniform_worker_ms_30=r(1000*self.calls[0].tops_work/minimum) if minimum else None,
                    min_tops_60=self.floor_rate(goal60), at_10_tops_s=r(self.elapsed(10)),
                    at_15_tops_s=r(self.elapsed(15)))

    def needed_overlap(self, rate, goal):
        """Fraction of the shorter concurrent leg that must disappear from the sum."""
        sequential = replace(self, overlap=0).elapsed(rate)
        concurrent = replace(self, overlap=1).elapsed(rate)
        require(sequential > concurrent, "no eligible simultaneous work")
        return max(0., (sequential-goal)/(sequential-concurrent))


def joint(current, target, projection, attention, ops):
    """Different proposal: complete projections AND causal attention must speed up."""
    fixed = current-projection-attention
    budget = target-fixed
    require(min(fixed, projection, attention, budget) > 0, "joint budget")
    p = sum(ops[s] for s in JOINT if s != 4)/TOP
    a = ops[4]/TOP
    uniform = (projection+attention)/budget
    remaining = budget-projection/2.25
    def factor(t, left):
        return r(t/left) if left > 0 else None
    return dict(fixed_s=r(fixed), projection_s=r(projection), attention_s=r(attention),
                projection_ops_trillion=r(p), attention_ops_trillion=r(a),
                projected_s_at_double_both=r(fixed+(projection+attention)/2),
                factor_both=r(uniform), projection_only_factor=factor(projection, budget-attention),
                attention_only_factor=factor(attention, budget-projection),
                if_projection_2_25x=dict(projection_tops=r(p*2.25/projection),
                                        attention_factor=factor(attention, remaining),
                                        attention_tops=factor(a, remaining)))


def grouped(n, prices, ops, current, target, prior):
    """Cross-check the 5/8 whole-output alternative against the published aggregate.

    Even a perfect balanced helper cannot beat a 2x ceiling at 4/8. The helper
    owns all K terms for its outputs, including unpartitioned history per head.
    """
    fixed = current-sum(prices.values())
    joins = LAYERS*(n//WIDTH[n])*len(JOINT)
    fee = 50e-6*joins
    half = fixed+fee+sum(prices.values())/2
    require(half > target, "balanced split no longer excluded")
    roles = tuple(Lane(0, prices[i]*3/8, 0, ops[i]/TOP*5/8) for i in JOINT)
    rate = Cost(fixed, roles, setup=fee).floor_rate(target)
    source = prior["lengths"][str(n)]
    old = source["targets"]["original60"]["aliased"]
    require([r(prices[i]) for i in JOINT] == source["charged_s"] and
            [r(ops[i]/TOP) for i in JOINT] == source["trillion_ops"] and
            old["groups"] == 5 and old["minimum_tops"] == rate and
            old["join_ms"] == r(1000*fee), "different joint split")
    return dict(joins=joins, total_join_ms=r(1000*fee), even_split_floor_s=r(half),
                five_eighths_min_uniform_helper_tops=rate)


def analyze(F, ac, n):
    data = ac["lengths"][str(n)]
    clocks = data["per_document_s"]
    cases = {f"{name}-{n}-{i}" for name in ("dictionary", "logbook") for i in (1, 2)}
    require(set(clocks) == {"original", "current"} and all(
        set(t) == cases and min(t.values()) > 0 and abs(sum(t.values())/4-data["mean_s"][k]) < 1e-9
        for k, t in clocks.items()), "unmatched AC slots")
    original, current = (sum(clocks[k].values())/4 for k in ("original", "current"))
    t30, t60 = original*.7, original*.4
    require(abs(t30-data["target30_s"]) < 1e-9 and abs(t60-data["target60_s"]) < 1e-9,
            "changed goals")
    prof = F["read"](F["PROFILE"].format(n))
    trace = F["read"](F["TRACE"].format(n))
    hist, ops, _ = F["profile"](n, trace, prof)
    ns = exclusive(n, trace)
    require(all(sum(v for k,v in ns.items() if k[2] == s) == hist[(s,)] for s in JOINT),
            "overlap accounting")
    require(ops[7]+ops[9] == 6*(n-1)*LAYERS*HIDDEN*INTERMEDIATE and
            ops[4] == 4*40*128*LAYERS*n*(n-1)//2 and
            sum(ops[i] for i in (1,5,7,9)) == 2*LAYERS*(n-1)*5120*64512, "work mismatch")
    scale = current/prof["profile_s"]/1e9
    work = tuple(lanes(n, ns, scale))
    joins = validate(n, events(n))
    require(len(work) == joins and abs(sum(c.pre+c.later+c.removed for c in work)
                                     - scale*sum(ns.values())) < 1e-9, "exposure accounting")
    fixed = current-scale*sum(ns.values())
    model = Cost(fixed, work)
    # Alternate sensitivity, not extra speed credit. Every conservative fee is explicit.
    transfer = WIDTH[n]*HIDDEN*2*2  # one BF16 input and one output
    scenarios = {
        "perfect": model,
        "slow2_join50us": Cost(fixed, work, .02, 1, .00005),
        "slow2_join50us_overlap75": Cost(fixed, work, .02, .75, .00005),
        "copy200GBs_slow2_join50us_overlap75": Cost(fixed, work, .02, .75, .00005+2*transfer/200e9),
    }
    stressed = scenarios["slow2_join50us"]
    floor = model.elapsed(None)
    require(abs(floor-current+sum(c.removed for c in work))<1e-9, "credit outside lead FFN")
    all_ffn = sum(v for k,v in ns.items() if k[2] in FFN)*scale
    generous = sum(F["assign"](hist, FFN, False).values())*scale
    prices = F["assign"](hist, JOINT, True)
    attention = float(prices[4])*scale
    projection = float(sum(prices.values()))*scale-attention
    prior = json.loads(A["checked"](PRIOR, PRIOR_SHA).read_bytes())
    require(prior["ac"] == ac["plan"] and prior["dispatch_allowed"] is False, "different prior study")
    split = grouped(n, {k: float(x)*scale for k,x in prices.items()},ops,current,t60,prior)
    return dict(
        measured=dict(ac_original_s=r(original), ac_current_s=r(current),
                      correct_fields_of_16=data["correct_fields_per_panel"],
                      peak_sample_gib=r(data["peak_gib"]["current"]), instrumented_s=prof["profile_s"],
                      instrumented_vs_clean_pct=r(prof["instrumented_delta_pct"]), commands=len(trace["rows"]),
                      fully_overlapped_selected_commands=sum(v == 0 for v in ns.values())),
        schedule=dict(windows=WINDOWS[n], chunks=n//WIDTH[n], width=WIDTH[n],
                      final_bulk_rows=WIDTH[n]-1, joins=joins, cpu_trillion_ops_per_call=r(work[0].tops_work),
                      peak_extra_window_hidden_bytes=(max(WINDOWS[n])-1)*transfer//2,
                      input_output_bytes_per_join=transfer, total_input_output_bytes=joins*transfer,
                      silu_table_bytes=131072, duplicate_39_ffn_weight_bytes=39*3*5120*17408*9//16),
        projected=dict(target30_s=r(t30), target60_s=r(t60),
                       still_needed_s=[r(current-t30), r(current-t60)], fixed_s=r(fixed),
                       all_exclusive_ffn_s=r(all_ffn), moved_ffn_s=r(current-floor),
                       optimistic_all_ffn_free_s=r(current-generous),
                       instant_worker_misses60_s=r(floor-t60),
                       slow2_join50us_at15_required_overlap_pct_30=r(100*stressed.needed_overlap(15,t30)),
                       slow2_join50us_at15_remaining_setup_ms_30=r(1000*(t30-stressed.elapsed(15))),
                       additional_gpu_slowdown_ceiling_pct_30=r(100*(t30-floor)/(floor-fixed)),
                       all_slots_instant_s={k:r(clocks["current"][k]*floor/current) for k in sorted(cases)},
                       scenarios={k:v.scenario(t30,t60) for k,v in scenarios.items()},
                       joint_60=joint(current,t60,projection,attention,ops), grouped_60=split))


def report(proof=None):
    parity = A["parity"](A["trial"](), proof)
    F = runpy.run_path(str(A["checked"](FRONTIER, SOURCE)))
    inputs = {**A["SOURCES"], FRONTIER: SOURCE, PRIOR: PRIOR_SHA}
    for name in [F["AC"], *(F[key].format(n) for n in WINDOWS for key in ("TRACE", "PROFILE"))]:
        inputs[name] = F["PINS"][name]
        A["checked"](name, inputs[name])
    ac = F["read"](F["AC"])
    require(ac["cache_audits"] == 4 and ac["timed_predictions"] == 1024 and
            set(ac["lengths"]) == {"8192", "32704"}, "incomplete AC evidence")
    return dict(schema=1, evidence=inputs, model="whole_chunk_ffn", authority="offline_only",
                reader_eligible=False, launch=False, timing_credit=False, release=False,
                parity=parity, synthetic_checks=A["witness"](),
                lengths={str(n):analyze(F,ac,n) for n in WINDOWS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parity", nargs=3, metavar=("RECORDS", "PLAN_SHA", "EVIDENCE_SHA"))
    try:
        result = report(parser.parse_args().parity)
    except (OSError, TypeError, KeyError, ValueError, RuntimeError):
        parser.exit(1, "Unverified source or evidence. Hold the existing route.\n")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
