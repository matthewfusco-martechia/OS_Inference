"""Offline, position-exact accounting for M5 historical prompt attention."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import median

HERE = Path(__file__).resolve().parent
SHA = "c53bf5cb748dbcc7c4436747e74145ff1de4653587af2c165d6f28924ca7a59c"
BUDGET = "Research/ProjectBlockBudget/budget.py"
EV = "docs/prefill/project-cycle/evidence/"
SRC = "scripts/first_read/"
WIDTH = {8192:2048, 32704:2044}
Q, KV, D, BQ, BK, L = 40, 8, 128, 64, 32, 39
DENSE = 2*KV*D*2
PACKED = 2*KV*(D//2 + D//64*4)
PAIR_BYTES = 2*BK*D*2
S = 10**9


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(repo):
    raw = (HERE/"inputs.json").read_bytes()
    check(sha256(raw).hexdigest() == SHA, "input list")
    data = {}
    for name, pin in json.loads(raw).items():
        blob = (repo/name).read_bytes()
        check(sha256(blob).hexdigest() == pin, "changed input "+name)
        if name.endswith(".json"):
            data[name] = json.loads(blob)
        elif name.endswith(".jsonl"):
            data[name] = [json.loads(s) for s in blob.splitlines()]
        else:
            data[name] = blob
    return runpy.run_path(str(repo/BUDGET)), data


def source_ids(data):
    tag = "sourcem5attnl/"
    pins = data["docs/prefill/metal-core/holdout/plan.json"]["hashes"]
    bridge = data[SRC+"M5AttentionNext.swift"]
    ident = {f:pins[tag+f] for f in ("M5AttentionNext.swift","M5AttentionNextSource.swift")}
    auth = data[EV+"lookahead-01/records/plan.json"]["stage"]
    panel = data[EV+"panels/records/plan.json"]
    check(auth["parent"] == "m5attnl" and auth["parent_inputs"] == ident
          and auth["source"] == data[EV+"lookahead-01/verified.json"]["source"]
          and panel["builds"]["current"]["binary"] == pins["m5attnl/oscilla"]
          and panel["probe_sha256"] == data[EV+"panels/verified.json"]["microprobe"]["sha256"],
          "wrong prior controls")
    for value in ident.values():
        check(value.encode() in data["Research/ProjectLookahead/sources.py"] and
              value.encode() in data[SRC+"project_panel_stage.py"], "different resident parent")
    check(sha256(bridge).hexdigest() == ident["M5AttentionNext.swift"]
          and b"threads = 64" in bridge and b"src >> 3" in bridge
          and b"row < past" in bridge and b"threadGroup: (32, 4, 1)" in bridge,
          "unexpected converter")
    src = data[SRC+"m5_attention_next_source.py"]
    check(b"BQ = 64, BK = 32, BD = 128, BV = 128, WM = 4" in src
          and b"int(tid.y) / 5" in src and b"qPanel.load_rows(" in src
          and b"steel_attention_nax" in data[SRC+"m5_attention_source.py"]
          and b"min(kb_lim, min(kb_min_causal, NK_aligned))" in data[SRC+"m5_core_stage.py"],
          "unexpected history math")
    check(b"dense[.ellipsis, start ..< offset, 0...] = current" in
          data["Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift"], "short precision")
    ident["short_reader"] = "9163acb2bc7e8436d65c73c7c74300dd36fe7a626c32bc92a6f53fb799efb142"
    check(ident["short_reader"].encode() in data[SRC+"m5_core_stage.py"], "short source")
    return dict(ident, long_reader=pins[tag+"PromptReader.swift"])


def geometry(n, chunk):
    w = WIDTH[n]
    check(type(chunk) is int and 1 <= chunk < n//w, "requires nonempty history")
    start = chunk*w
    return start, min(w,n-1-start)


def tiles(start, m):
    """Only m5attnl uses this explicit resident loop. Count per layer, all heads."""
    check((start,m) in [geometry(32704,i) for i in range(1,16)], "resident shape")
    end = start+m
    pairs = visits = visible = real_k = 0
    limits = []
    for q in range(0,m,BQ):
        # q_max is the padded end of the 64-row tile, clipped in units of BK.
        limit = min((start+q+BQ+31)//BK, (end+31)//BK)
        limits.append(limit)
        visible += min(limit,(start+q)//BK,end//BK)
        visits += limit
        real_k += min(end,limit*BK)  # load_rows masks the final key slab
        valid = min(BQ,m-q)
        pairs += valid*(start+q)+valid*(valid+1)//2
    check(len(limits) == 32 and pairs == start*m + m*(m+1)//2, "causal triangle")
    tiles = Q*visits
    aligned = Q*len(limits)*(start//BK)
    seam = Q*len(limits) if start%BK else 0
    check(aligned <= visible*Q <= tiles and aligned+seam <= tiles, "bad seam")
    # Four independent SIMD groups each read K and V. Padded key rows have
    # zero-filled inputs and still contribute to the matrix shape count.
    per_key = 4*2*D*2
    old_load = Q*len(limits)*start*per_key
    live_load = Q*real_k*per_key - old_load
    return dict(groups=Q*len(limits), tile_visits=tiles,
                complete_history_visits=aligned, mixed_seam_visits=seam,
                unmasked_visits=Q*visible, edge_loop_visits=tiles-Q*visible,
                historical_kv_load_bytes=old_load, current_kv_load_bytes=live_load,
                q_load_bytes=m*Q*D*2, output_bytes=m*Q*D*2,
                score_slots=tiles*BQ*BK, invalid_slots=tiles*BQ*BK-Q*pairs,
                padded_qk_pv_ops=tiles*BQ*BK*4*D, simd_mma_calls=tiles*4*(8+8),
                row_softmax_updates=tiles*BQ, scaled_output_elements=tiles*BQ*D,
                paired_suffix_idle_visits=Q*sum(b-a for a,b in zip(limits[::2],limits[1::2])))


def volume(n):
    """Separate the converter input from the dense tensors consumed by SDPA."""
    w = WIDTH[n]
    charged, resident = Counter(), Counter()
    for c in range(1,n//w):
        start, m = geometry(n,c)
        end = start + m
        # Stock 8K dequantizes the active view before replacing current rows.
        # Resident 32K bypasses the compressed current rows in the converter.
        decoded = end if n == 8192 else start
        charged.update(dict(nonempty_history_calls=L, past_rows=L*start, current_rows=L*m,
            packed_history_payload_bytes=L*start*PACKED,
            packed_current_payload_decoded_then_overwritten_bytes=L*(decoded-start)*PACKED,
            decoded_elements=L*decoded*KV*D*2, affine_mul_add_ops=L*decoded*KV*D*4,
            current_bf16_source_bytes=L*m*DENSE, dense_pair_bytes=L*end*DENSE,
            useful_history_pairs=L*Q*m*start, useful_current_pairs=L*Q*m*(m+1)//2,
            useful_qk_pv_ops=L*Q*(m*start+m*(m+1)//2)*4*D))
        if n == 32704:
            resident.update({k:v*L for k,v in tiles(start,m).items()})
    charged["distinct_previous_rows"] = L*(n-w)
    charged["repeated_previous_rows"] = charged["past_rows"] - charged["distinct_previous_rows"]
    charged["max_pair_bytes"] = (n-1)*DENSE
    charged["first_chunk_native_ops"] = L*Q*w*(w+1)//2*4*D
    check(charged["first_chunk_native_ops"] + charged["useful_qk_pv_ops"] ==
          L*Q*(n-1)*n//2*4*D, "wrong total causal count")
    if resident:
        # One 16-channel segment per lane for each of K and V. A metadata
        # pair is referenced four times within the 64-channel affine group.
        charged["packed_history_lane_bytes"] = charged["past_rows"]*2*KV*(D//2+D//16*4)
        check(resident["historical_kv_load_bytes"] == charged["past_rows"]*DENSE*32*5*4,
              "query and head fanout")
    return dict(charged), dict(resident) if resident else None


def clocks(n, metal, budget, counts):
    # Keep the complete timeline for subtraction. Recode chunk zero outside
    # the candidate set, preserving timestamps for intersections with it.
    _, spans = budget["account"](n,metal)
    rows = [r[:2]+[10 if r[0] == 0 and r[2] == 4 else r[2]]+r[3:] for r in metal["rows"]]
    for r in rows:
        chunk, _, step, m, size = r[:5]
        if step == 3:
            check(chunk > 0 and size == DENSE*(chunk*WIDTH[n]+m), "wrong dense extent")
        if step in (4,10):
            check(size == m*Q*D*2, "wrong attended output")
    check(sum(r[4] for r in rows if r[2] == 3) == counts["dense_pair_bytes"],
          "wrong conversion charge")
    costs = {key:budget["clocks"](rows, ids) for key,ids in
             (("first_native",{10}),("conversion",{3}),("attention",{4}),("combined",{3,4}))}
    check(costs["first_native"]["commands"] == L and
          costs["conversion"]["commands"] == costs["attention"]["commands"] ==
          counts["nonempty_history_calls"], "timed shapes")
    costs["all_command_union_ns"] = spans["all"]["command_union_ns"]
    return costs


def prior(data):
    results = {}
    for method,folder,leaf in (("lookahead","lookahead-01","samples"),("panels","panels","panelprobe")):
        path = EV+folder+"/"
        report = data[path+"verified.json"]
        summary = (report["lengths"]["32704"] if method == "lookahead"
                   else report["microprobe"]["long_shapes"])
        samples = data[path+"records/"+leaf+".jsonl"]
        check(report["power"] == "AC Power" and len(samples) == 18, "prior screen")
        sums, wins, shapes = Counter(), 0, set()
        for row in samples:
            trials = row["trials"]
            shape = row["n"],row["start"],row["m"]
            check(shape not in shapes and row["methods"] == ["resident",method]
                  and not any(row["warmup_bf16_diff_count"].values())
                  and not any(row["warmup_nonfinite_count"].values()), "bad warmup or shape")
            shapes.add(shape)
            order = [row["methods"][int(i)] for i in "0110100110010110"]
            check([t["method"] for t in trials] == order and
                  all(t["bf16_diff_count"] == t["nonfinite_count"] == 0 and t["ns"] > 0
                      for t in trials), "wrong order or result")
            if row["n"] == 32704:
                for key in ("resident",method):
                    sums[key] += median(t["ns"] for t in trials if t["method"] == key)
                for a,b in zip(trials[::2],trials[1::2]):
                    wins += (a["ns"] < b["ns"]) if a["method"] == method else (b["ns"] < a["ns"])
        check(shapes == {(n,*geometry(n,c)) for n,w in WIDTH.items() for c in range(1,n//w)},
              "not all 18 shapes")
        saved = 100*(1-sums[method]/sums["resident"])
        ref = summary["vs_resident"][method]
        check(abs(saved-ref["saved_pct"]) < 1e-9 and wins == ref["faster_rounds"], "prior timings")
        results[method] = dict(long_shapes=15, paired_wins=wins, timed_pairs=120,
                               saved_pct=saved, sum_median_host_ns=dict(sums))
    panels = data[EV+"panels/verified.json"]["candidate_vs_current"]
    check(not panels["eligible"] and panels["cache_match"] and panels["matched_predictions"] == 128
          and not data[EV+"lookahead-01/verified.json"]["advance_to_first_reads"], "prior gates")
    results["panel_engine"] = dict(saved_pct=panels["saved_pct"], faster_on=panels["faster_on"],
                                   saved_s={k:v["saved_s"] for k,v in panels["pairs"].items()})
    return results


def paired_tiles(resident, timing, summary, data):
    # Two 64-row query tiles for one query head. Only share complete history
    # slabs. All four SIMD groups in each tile read the same key/value rows.
    pair_count = resident["complete_history_visits"]//2
    staging = pair_count*PAIR_BYTES
    replaced = 8*staging
    total = resident["historical_kv_load_bytes"]+resident["current_kv_load_bytes"]
    check(replaced <= resident["historical_kv_load_bytes"], "unsafe history extent")
    profile, clean = summary["profile_s"], summary["clean_s"]
    inclusive = timing["attention"]["command_union_ns"]/S
    exclusive = timing["attention"]["command_exclusive_ns"]/S
    hot = data[EV+"hot-01/verified.json"]
    check(hot["power"] == "AC Power" and "synthetic operands" in hot["scope"], "proxy")
    estimates = {}
    for name in ("qk","pv"):
        rate = hot["by_shape"][name+"_chain4096"]["helper"]["useful_tops"]
        estimates[name+"_proxy_s"] = resident["padded_qk_pv_ops"] / (2*rate*1e12)
    floor = sum(estimates.values())
    # One conservative scenario assigns overlap to unrelated tasks. The
    # favorable case treats every covered attention interval as replaceable.
    for label,seconds in (("exclusive",exclusive),("inclusive",inclusive)):
        gap = seconds-floor
        check(gap > 0, "review proxy gap")
        key = "command_exclusive_ns" if label == "exclusive" else "command_union_ns"
        estimates[label] = dict(
            idealized_saving_pct=100*gap/profile,
            idealized_clean_s=clean*(1-gap/profile),
            attention_cut_for_3pct_prompt=100*.03*profile/seconds,
            proxy_gap_fraction_needed_for_3pct=.03*profile/gap,
            combined_cut_for_3pct_prompt=100*.03*profile*S/timing["combined"][key])
    goals = {}
    for k,f in (("30pct",.7),("60pct",.4)):
        target = summary["prior_goal_s"]*(f/.4)
        budget = inclusive-profile*(1-target/clean)
        goals[k] = dict(target_s=target, required_attention_speedup=inclusive/budget if budget>0 else None)
    return dict(
        affected_groups_of_eight=resident["groups"]//2, cooperative_copies=pair_count,
        scratch_per_group_bytes=PAIR_BYTES, device_bytes_before=total,
        device_bytes_after=total-replaced+staging, device_bytes_saved=replaced-staging,
        added_scratch_store_bytes=staging, added_scratch_load_bytes=replaced,
        explicit_scratch_barriers=2*pair_count, inactive_half_group_steps=resident["paired_suffix_idle_visits"],
        arithmetic_and_conversion_unchanged=True, scenarios=estimates, historical_goals=goals,
        isolated_gate_sum_median_cut_pct=10, prompt_gate_each_document_pct=3)


def length(n, data, budget):
    tag, summary, metal = budget["trace"](n,data)
    counts, resident = volume(n)
    timing = clocks(n,metal,budget,counts)
    clean, profile = summary["clean_s"], summary["profile_s"]
    history_s = timing["combined"]["command_union_ns"]/S
    return dict(route=tag, clean_s=clean, profile_s=profile, measured=timing,
                logical_counts=counts, resident_only=resident,
                qk_pv_useful_tops=counts["useful_qk_pv_ops"]/1e3/timing["attention"]["command_union_ns"],
                zero_conversion_prompt_saving_pct=100*timing["conversion"]["command_union_ns"]/S/profile,
                zero_history_and_attention_floor_s=clean*(1-history_s/profile),
                proposed_pair=paired_tiles(resident,timing,summary,data) if resident else None)


def report(repo):
    budget, data = load(Path(repo))
    return dict(schema=1, inputs_sha256=SHA, sources=source_ids(data), prior=prior(data),
        decision="One isolated 32K dense K/V broadcast screen is defensible. No engine or 8K change.",
        coverage="One AC M5 clean/profile pair per length. Costs span 39 layers, chunks after the first, "
                 "including live BF16 rows. First native attention is reported separately.",
        volume="Source-level counts. Packed history is expanded per layer and chunk. The explicit "
               "32K kernel reads the resulting dense BF16. Cache hits and physical traffic are unknown.",
        clocks="GPU command and host submission clocks have independent origins. Queue throttle may "
               "wait on a different stage. Prior isolated timings use synchronized host wall time.",
        bounds="Scale profiled command unions by clean/profile. The two history floors remove entire "
               "command sets. Repeated-operand helpers exclude actual online softmax and data movement. "
               "Scenarios are conditional, with no guarantee or hardware peak estimate.",
        lengths={str(n):length(n,data,budget) for n in WIDTH})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--repo", type=Path, default=HERE.parents[1])
    print(json.dumps(report(cli.parse_args().repo), indent=2, sort_keys=True, allow_nan=False))
