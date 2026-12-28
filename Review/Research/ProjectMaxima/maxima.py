"""CPU-only proof and timing sensitivity for one 32-key row maximum."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import struct


ROOT = Path(__file__).resolve().parents[2]
BUDGET = "Research/ProjectAttentionBudget/report.json"
HISTORY = "Research/ProjectHistoryBudget/report.json"
PLAN = "docs/prefill/metal-core/holdout/plan.json"
TRACE = "docs/prefill/project-cycle/evidence/tail-32704/records/dictionary-gpu-32704.metal.json"
SOURCE = "7f15d58f1b7c5bd3102eec0241b3c75833956e56d8e2787415ee6851f2a2e040"
PINS = {
    BUDGET: "4fc8fa1ac651faafb2c5abbcde1ee3626e71e80530241186263f2a80a2401b27",
    HISTORY: "d7f5093149b181e309c9c50adb43f3c7f9eebae382879bc619c28c9bced24f3e",
    PLAN: "0c31c576c31e2136f26ed516258a10a08a49a8d3bf1666d71d8f348e61187b82",
    TRACE: "bf67af6f0b51126d654165b5af3e5135bde618fa340bb93788d71370941fadd0",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, digest):
    check(path.is_file() and not path.is_symlink(), "Expected regular input")
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == digest, "Changed study input")
    return raw


def word(value):
    return struct.unpack(">I", struct.pack(">f", value))[0]


def normal(bits):
    return 0 < ((bits >> 23) & 255) < 255


def admit(group):
    # Six words per lane: two local extrema and prior state for each row.
    check(len(group) == 32 and all(len(x) == 6 for x in group), "Incomplete SIMD group")
    return all(normal(x) for lane in group for x in lane)


def tree(a):
    # Model one four-lane replica with a left-biased tie. Two pairwise
    # maxima with XOR distance 1, then the two pairs with distance 8.
    return max(max(a[0], a[1]), max(a[2], a[3]))


def original(a, b, prior):
    return max(max(prior, tree(a)), tree(b))


def merged(a, b, prior):
    return max(prior, tree([max(x, y) for x, y in zip(a, b)]))


def lane(lid, row):
    # One lane owns four contiguous scores for each of two rows in each
    # 16-column fragment. Row replicas toggle lane bits 0 and 3.
    return ((lid & 16) // 4 + (lid & 6) // 2 + 8*row,
            4*(lid & 1) + (lid & 8))


def proof():
    owners = set()
    for lid, r in product(range(32), range(2)):
        i, j = lane(lid, r)
        check({lane(lid ^ x, r) for x in (0, 1, 8, 9)}
              == {(i, c) for c in (0, 4, 8, 12)}, "Wrong shuffle partners")
        owners.update((i, j+k) for k in range(4))
    check(owners == set(product(range(16), repeat=2)), "Missing score coordinates")
    # Each enumeration is from the viewpoint of the receiving lane.
    count = 0
    for values in product((-1., .25, 1.), repeat=9):
        args = (values[:4], values[4:8], values[8])
        check(word(original(*args)) == word(merged(*args)), "Normal maximum changed")
        count += 1
    rejected = 0
    group = [[word(1.)]*6 for _ in range(32)]
    for bits, lid, pos in product((0, 0x80000000, 1, 0x80000001, 0x7f800000,
                                   0xff800000, 0x7fc00001), range(32), range(6)):
        group[lid][pos] = bits
        check(not admit(group), "Exceptional word escaped group fallback")
        group[lid][pos] = word(1.)
        rejected += 1
    check(admit(group), "Normal group rejected")
    example = ((-1., -0., -1., -1.), (+0., -1., -1., -1.), -1.)
    witness = [f"{word(fn(*example)):08x}" for fn in (original, merged)]
    check(witness == ["80000000", "00000000"], "Lost signed-zero witness")
    return dict(normal_grid_cases=count, rejected_group_cases=rejected,
                left_tie_words_original_and_unguarded=witness)


def counts(history):
    complete = visible = visits = 0
    for start in range(2044, 32703, 2044):
        m = min(2044, 32703-start)
        for q in range(0, m, 64):
            # Four independent 16-row groups use the same visibility cutoff.
            slabs = (start+q)//32
            visible += 39*40*slabs
            visits += 39*40*((start+min(q+64, m)+31)//32)
            complete += 39*40*slabs*min(4, (m-q)//16)
    check(visible == history["unmasked_visits"] and visits == history["tile_visits"]
          and visits-visible == history["edge_loop_visits"], "Different causal schedule")
    # Two rows per lane. Max4 within each fragment stays unchanged.
    return dict(full_slab_threadgroup_visits=visible, edge_threadgroup_visits=visits-visible,
                eligible_simd_visits_before_guard=complete,
                padded_simd_visits_excluded=4*visible-complete,
                max_lane_shuffles_removed=complete*32*2*(4-2),
                max_lane_maxima_removed=complete*32*2*(12-10),
                exponent_fields_to_test=complete*32*6, group_votes=complete)


def union(intervals):
    end = total = 0
    for a, b in sorted(intervals):
        check(0 <= a < b, "Invalid interval")
        total += max(0, b-max(a, end))
        end = max(b, end)
    return total


def clocks(trace, budget):
    check(trace["n"] == 32704 and not trace["dispatch_sampling"]
          and trace["traffic_counter_names"] == 0 and trace["max_pending"] == 6,
          "Different instrumentation")
    rows = trace["rows"]
    att = [r for r in rows if r[0] > 0 and r[2] == 4]
    other = [r for r in rows if r[0] == 0 or r[2] != 4]
    check(len(att) == budget["resident_calls"] == 585, "Wrong call count")
    def gpu(seq):
        return union(r[7:9] for r in seq)
    inc = gpu(att)
    exc = gpu(rows)-gpu(other)
    check(inc == sum(r[8]-r[7] for r in att) and budget["resident_command_s"]
          == dict(inclusive=inc/1e9, exclusive=exc/1e9), "Wrong command union")
    # Check actual intersections rather than inferring dispatch concurrency.
    peers = [r for r in other if r[1:3] == [0, 0]]
    rest = [r for r in other if r[1:3] != [0, 0]]
    overlap = [(a[0], a[1], b[0], min(a[8], b[8])-max(a[7], b[7]))
               for a in att for b in peers if min(a[8], b[8]) > max(a[7], b[7])]
    check([r[:3] for r in overlap] == [(i, 38, i+1) for i in range(1, 15)]
          and sum(r[3] for r in overlap) == inc-exc
          and gpu(rest+att) == gpu(rest)+inc,
          "Unexpected next-chunk input overlap")
    return dict(inclusive_ns=inc, exclusive_ns=exc, next_chunk_input_overlap_ns=inc-exc,
                overlap_count=len(overlap), submission_ns=sum(r[6]-r[5] for r in att),
                host_open_including_throttle_ns=sum(r[12] for r in att))


def thresholds(budget):
    # Optimistic additive cost model: removing half of the shuffles and
    # one sixth of the maxima saves at most half of row-max time.
    result = {}
    for which, case in budget["transferred_scenarios"].items():
        span = case["resident_s"]
        combined = budget["combined_with_converter_s"][which]
        resident = budget["resident_command_s"][which]
        check(abs(span-budget["ac_current_s"]*resident/budget["dictionary_profile_s"]) < 1e-9,
              "Different timing scenario")
        result[which] = dict(
            required_row_max_share_pct_for_ten_pct_operator=20*combined/resident,
            required_row_max_share_pct_for_three_pct_prompt=6*budget["ac_current_s"]/span,
            required_row_max_share_pct_for_thirty_pct_goal=200*case["goals"]["30"]["gap_s"]/span,
            helper_gap_pct_of_resident=100*case["helper_gap_s"]/span,
            zero_resident_floor_s=case["deleting_resident_floor_s"],
            goal_sixty_s=case["goals"]["60"]["goal_s"])
    return result


def report(source=None):
    data = {k: json.loads(checked(ROOT/k, pin)) for k, pin in PINS.items()}
    key = "M5AttentionNextSource.swift"
    check(data[PLAN]["hashes"]["sourcem5attnl/"+key] == data[HISTORY]["sources"][key] == SOURCE,
          "Different resident header")
    if source is not None:
        checked(source, SOURCE)
    return dict(schema=1, source_sha256=SOURCE, optional_header_checked=source is not None,
                inputs=PINS, arithmetic=proof(),
                logical_counts=counts(data[HISTORY]["lengths"]["32704"]["resident_only"]),
                timing=clocks(data[TRACE], data[BUDGET]), conditional=thresholds(data[BUDGET]),
                decision="No dispatch. Row-maximum time, guard coverage and net savings unmeasured.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Optional local resident Swift header digest check")
    print(json.dumps(report(parser.parse_args().source), indent=2, sort_keys=True, allow_nan=False))
