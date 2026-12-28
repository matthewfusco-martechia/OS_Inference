"""Offline 32K attention decision. Only tracked source and aggregate or timing records."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import struct

ROOT = Path(__file__).resolve().parents[2]
E = "docs/prefill/project-cycle/evidence/"
AC = "docs/prefill/project-cycle2/evidence/ac-02/verified.json"
TRACE = E + "tail-32704/records/dictionary-gpu-32704.metal.json"
A = "Research/ProjectAmdahl/budget.py"
H = "Research/ProjectHistoryBudget/history.py"
HISTORY = "Research/ProjectHistoryBudget/report.json"
NEXT = "scripts/first_read/m5_attention_next_source.py"
CORE = "scripts/first_read/m5_core_stage.py"
HOT = "scripts/first_read/project_hot_stage.py"
PINS = {
    A: "6f67855c932ba3dd8cebee8a4149247ab92f8e0197d4645ddb2a2bc361e08e91",
    H: "423cdfd7ac110dfb28dad0571679a3fbecbbff6416be94e915572312131093a3",
    HISTORY: "d7f5093149b181e309c9c50adb43f3c7f9eebae382879bc619c28c9bced24f3e",
    AC: "5949a3f609fa9a44cdb68d84d50999c2856ae08508865abe5427e71c825ed246",
    TRACE: "bf67af6f0b51126d654165b5af3e5135bde618fa340bb93788d71370941fadd0",
    E+"tail-32704/verified.json": "5e629ce1654be93910fb3d83c765219b0c37794183d2f038941eaa6eb0e2da22",
    E+"throughput.json": "81060b684190094622ab6e6cddbc1cb534ff553e106eba85efbb58df54738ef0",
    E+"hot-01/verified.json": "1efd90a5b70fbf4821dd2fd8c187a0259d9180820619f04e4bebddef1a2ae448",
    E+"adjacent-01/verified.json": "609b3f29de74dc033ef32a397a16c0a6c4b7b99bf44bbc112e02cd6f5cf71385",
    NEXT: "d39e20e8f7ad1adde849eb37eec3fc1988e74960a250a8a18a2c89d2523f7b74",
    CORE: "c80f0f8d8273ef279dc43107b2d8bb859c4deefa0d7fe163c9bf66e695c989a6",
    HOT: "039779d64ce8d746cc48c3591125925ca38a9daa70796907d51b21da8f0d8b92",
}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def load():
    data = {}
    for k, pin in PINS.items():
        path = ROOT / k
        check(not path.is_symlink(), "symlinked dependency")
        raw = path.read_bytes()
        check(sha256(raw).hexdigest() == pin, "prior evidence changed " + k)
        data[k] = json.loads(raw) if k.endswith(".json") else raw.decode()
    check(data[HISTORY]["sources"]["M5AttentionNextSource.swift"] in data[HOT]
          and "Otile.template row_bin_op<MulOp>(factor)" in data[NEXT]
          and "min(kb_lim, min(kb_min_causal, NK_aligned))" in data[CORE],
          "changed attention control")
    return data


def split_example():
    """IEEE binary32 source arithmetic with exact power-of-two BF16 operands."""
    def f32(x):
        return struct.unpack(">f", struct.pack(">f", x))[0]
    def fold(blocks):
        y = 0.
        for x in blocks:
            y = f32(y + x)
        return y
    # In chunk 1 the fourth query is at absolute index 2047. QK=0 gives
    # 64 complete slabs with unit weights. One nonzero V per named slab.
    values = [0.] * 64
    values[0], values[1], values[32], values[33] = 1., 2.**-25, -1., 2.**-25
    one = fold(values)
    split = f32(fold(values[:32]) + fold(values[32:]))
    def word(num):
        raw = struct.pack(">f", num / 2048)
        check(raw[2:] == bytes(2), "expected a directly representable BF16")
        return raw[:2].hex()
    return dict(ordered_bf16=word(one), split_bf16=word(split))


def possible():
    # Restrict to fully real 64-row queries, unmasked 32-key slabs, after
    # the initial slab. Each 16-row group would decide independently.
    slabs, iid = 0, 0.
    for j in range(1, 16):
        start, m = j*2044, min(2044, 32703-j*2044)
        for q in range(0, m-63, 64):
            visible = (start+q)//32
            slabs += visible-1
            # Sensitivity only. Ties, correlated scores and the actual
            # rounded factor distribution are unobserved.
            iid += sum(((b-1)/b)**16 for b in range(2, visible+1))
    weight = 39 * 40 * 64 * 128
    return slabs*weight, iid*weight


def scenario(current, goals, share, combined_share, ops, projection_rate, helper_s, iid_fraction):
    selected = current*share
    fixed = current-selected
    gap = selected-helper_s
    check(0 < gap < selected, "review proxy comparison")
    targets = {}
    for pct, target in goals.items():
        budget = target-fixed
        targets[pct] = dict(goal_s=target, gap_s=current-target, allowed_resident_s=budget,
                            required_multiplier=selected/budget if budget>0 else None,
                            required_useful_tops=ops/1e12/budget if budget>0 else None)
    return dict(resident_s=selected, deleting_resident_floor_s=fixed, goals=targets,
                at_projection_rate_s=fixed+ops/1e12/projection_rate,
                at_hot_helper_rate_s=fixed+helper_s, helper_gap_s=gap,
                helper_gap_pct_of_prompt=100*gap/current,
                gap_needed_for_three_pct_prompt=100*.03*current/gap,
                rescale_cost_pct_for_ten_pct_combined=100*.10*combined_share/(share*iid_fraction))


def report():
    data = load()
    a, h = runpy.run_path(str(ROOT/A)), runpy.run_path(str(ROOT/H))
    ac = data[AC]
    check(ac["plan"] == a["AC_PLAN"] and ac["cache_audits"] == 4 and ac["timed_predictions"] == 1024,
          "wrong AC registration or incomplete block")
    arm = ac["lengths"]["32704"]
    original, current = (arm["mean_s"][k] for k in ("original", "current"))
    goals = {k: arm["target"+k+"_s"] for k in ("30", "60")}
    check(goals == {"30": .7*original, "60": .4*original}, "wrong denominator")
    prof = a["profile"](data, 32704)
    projection = prof["groups"]["projections"]["measured_useful_tops"]
    trace, union = data[TRACE]["rows"], a["union"]
    counts, tiles = h["volume"](32704)
    prior = data[HISTORY]["lengths"]["32704"]
    check(prior["route"] == "m5attnl" and prior["logical_counts"] == counts
          and prior["resident_only"] == tiles, "different schedule")
    rates = []
    for j in range(1,16):
        shape = h["tiles"](*h["geometry"](32704,j))
        ops = (shape["score_slots"]-shape["invalid_slots"])*512*39
        ns = union([r for r in trace if r[0] == j and r[2] == 4])
        rates.append(ops/ns/1e3)
    def time(stages):
        selected = [r for r in trace if r[0] and r[2] in stages]
        other = [r for r in trace if not r[0] or r[2] not in stages]
        return {"exclusive": (union(trace)-union(other))/1e9, "inclusive": union(selected)/1e9}
    t, combined = time({4}), time({3,4})
    hot = data[E+"hot-01/verified.json"]["by_shape"]
    helper = {kind: hot[kind+"_chain4096"]["helper"]["useful_tops"] for kind in ("qk", "pv")}
    helper_s = sum(tiles["padded_qk_pv_ops"]/(2*rate*1e12) for rate in helper.values())
    ops, profile = counts["useful_qk_pv_ops"], prof["ac_profile_s"]
    possible_muls, iid_muls = possible()
    scaled = tiles["scaled_output_elements"]
    check(0 < iid_muls < possible_muls < scaled, "bad eligibility model")
    cases = {k:scenario(current, goals, t[k]/profile, combined[k]/profile, ops, projection,
                        helper_s, iid_muls/scaled) for k in t}
    adj = data[E+"adjacent-01/verified.json"]
    check(adj["exact"] and not adj["advance_to_first_reads"], "changed prior decision")
    return dict(ac_original_s=original, ac_current_s=current, dictionary_profile_s=profile,
                first_chunk_excluded=True, resident_calls=counts["nonempty_history_calls"],
                resident_command_s=t, combined_with_converter_s=combined,
                projection_useful_tops=projection, resident_useful_tops=ops/1e12/t["inclusive"],
                useful_tops_range_by_chunk=[min(rates),max(rates)], ops=ops,
                padded_ops=tiles["padded_qk_pv_ops"], row_updates=tiles["row_softmax_updates"],
                scaled_elements=scaled, max_bypass_muls=possible_muls, iid_bypass_pct=100*iid_muls/scaled,
                hot_chain_tops=helper, helper_only_s=helper_s, transferred_scenarios=cases,
                split_example=split_example(), prior_adjacent_saving_pct=
                    adj["lengths"]["32704"]["vs_resident"]["adjacent"]["saved_pct"],
                scope="Stage shares transferred from one older profile. No separate softmax time, "
                      "factor statistics, bandwidth counters or hardware ceiling were observed.",
                decision="No queue request. Preserve the ordered resident path.")


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
