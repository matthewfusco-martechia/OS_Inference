"""Replay M5 first-read FFN costs. No MLX, hardware, weights or private files."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
INPUTS = "76587f9c65037e020b114e19a5c17eb0d8428ab4253e88de09ca3d3dcaf61aae"
SRC = "scripts/first_read/"
EV = "docs/prefill/project-cycle/evidence/"
SMALL = "docs/prefill/m5-packed/m5extended/plan.json"
LARGE = "docs/prefill/metal-core/holdout/plan.json"
H, F, TILE, LAYERS = 5120, 17408, 64, 39
FFN = {7, 8, 9}
S = 10**9


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(raw):
    return sha256(raw).hexdigest()


def inputs(repo):
    raw = (HERE/"inputs.json").read_bytes()
    check(digest(raw) == INPUTS, "changed input index")
    records = {}
    for name, pin in json.loads(raw).items():
        data = (repo/name).read_bytes()
        check(digest(data) == pin, "changed evidence or source " + name)
        records[name] = json.loads(data) if name.endswith(".json") else data
    return records


def sources(repo, data):
    small, large = data[SMALL]["hashes"], data[LARGE]["hashes"]
    # This pinned pure text transform extends the gate/up wrapper to down.
    transform = runpy.run_path(str(repo/SRC/"m5_more.py"))["kernel"]
    wrapper = transform(data[SRC+"M5Packed.swift"].decode())
    packed = small["M5PackedSource.swift"]
    check(digest(wrapper.encode()) == small["M5Packed.swift"] == large["sourcem5attnl/M5Packed.swift"]
          and packed == large["sourcem5attnl/M5PackedSource.swift"]
          and packed.encode() in data[SRC+"m5_unified_fusion_source.py"]
          and digest(data[SRC+"M5UnifiedFusion.swift"]) == large["sourcem5attnl/M5UnifiedFusion.swift"],
          "packed/fusion ancestry")
    check('Tile("naxlocal64", rows: 64, rowsPerGroup: 16, vector: true, local: true)' in wrapper
          and 'rhsTiles[2 * 64 * 72]' in wrapper
          and b"n / 32 * 128" in data[SRC+"M5UnifiedFusion.swift"]
          and b"out4[2*u+1]" in data[SRC+"m5_packed_source.py"]
          and b"metal::precise::exp" in data[SRC+"m5_unified_fusion_source.py"],
          "different loader geometry")
    return dict(packed_wrapper=small["M5Packed.swift"], generated_packed=packed,
                generated_fusion=large["sourcem5attnl/M5UnifiedFusionSource.swift"])


def block(m, fused):
    """One active chunk and layer. Count source expression volume, never cache misses."""
    check((m in (2043, 2044) and fused) or (m in (2047, 2048) and not fused), "shape")
    padded = ((m+63)//64)*64
    check(0 <= padded-m < 16, "empty SIMD group would change the load counts")
    # Two 64-column launches or one fused launch of two 32-column panels.
    gu = (padded//TILE)*(2*F//TILE)
    down = (padded//TILE)*(H//TILE)
    steps = gu*(H//64) + down*(F//64)
    coeff = 3*H*F
    decoded = steps*TILE*TILE
    check(decoded == coeff*(padded//64), "matrix coverage")
    # Each lane reads 4 uint32 words and a BF16 scale and bias. Two lanes
    # read the same metadata. The 4 SIMD groups consume the same staged RHS.
    lhs_input = 2*padded*H*(2*F//64)
    lhs_down = 2*padded*F*(H//64)
    gu_bytes = 0 if fused else 4*m*F
    active = 2*m*F
    outputs = 2*m*H
    return dict(
        blocks=1, rows=m, padded_rows=padded, useful_mac_ops=2*m*coeff,
        issued_shape_mac_ops=2*padded*coeff, mma_16x32x16_calls=padded*coeff//(16*32*16),
        gate_up_threadgroups=gu, down_threadgroups=down, k64_steps=steps,
        threadgroup_barriers=steps+gu+down,
        dense_affine_groups=coeff//64, packed_rhs_once_bytes=coeff//2+4*(coeff//64),
        decoded_coefficients=decoded, affine_mul_add_ops=2*decoded, bf16_rhs_conversions=decoded,
        packed_words=decoded//8, code_load_bytes=decoded//2,
        metadata_distinct_per_tile_bytes=4*decoded//64, metadata_lane_load_bytes=4*decoded//32,
        bf16_rhs_scratch_store_bytes=2*decoded, bf16_rhs_scratch_load_bytes=4*2*decoded,
        bf16_input_panel_load_bytes=lhs_input, bf16_down_panel_load_bytes=lhs_down,
        optional_final_prefetch_bytes=(gu+down)*64*64*2,
        gate_up_intermediate_write_bytes=gu_bytes, gate_up_intermediate_read_bytes=gu_bytes,
        activated_write_bytes=active, down_output_write_bytes=outputs,
        # An activation function per output. The fused epilogue masks stores
        # after computing the clamped tail. Short MLX is counted by valid rows.
        swiglu_elements=(padded if fused else m)*F,
        exposed_tensor_writes_bytes=gu_bytes+active+outputs,
        # One read per logical tensor per product, before repeated panel reads.
        input_tensor_reads_bytes=2*m*H*(1 if fused else 2),
        activated_tensor_read_bytes=active,
        raw_device_read_bytes=lhs_input+lhs_down+decoded//2+4*decoded//32+gu_bytes)


def no_handoff(totals):
    """One group owns 64 whole rows, visiting every activation slice in order."""
    boundaries = F//64-1
    # Assume even the padded positions can be dropped from the spill image.
    spill = totals["rows"]*H*boundaries*2*4
    saved = sum(totals[k] for k in ("gate_up_intermediate_write_bytes",
                                    "gate_up_intermediate_read_bytes","activated_write_bytes",
                                    "bf16_down_panel_load_bytes"))
    return dict(private_fp32_bytes_per_64_rows=64*H*4, fp32_words_per_lane_128_threads=64*H//128,
                activation_slice_bf16_bytes=64*64*2, boundaries=boundaries,
                removed_device_bytes=saved, all_partial_spills_bytes=spill,
                net_added_device_bytes_if_all_spilled=spill-saved,
                min_retained_pct_to_break_even=100*(1-saved/spill),
                # Duplicate both producer products for 2 independent output owners.
                two_owners_mac_multiplier=5/3, groups_per_chunk_if_one_owner=2048//64)


def union(spans):
    end = total = 0
    for a, b in sorted(spans):
        check(0 <= a < b, "invalid interval")
        total += max(0,b-max(end,a))
        end = max(end,b)
    return total


def clocks(rows, ids):
    chosen = [r for r in rows if r[2] in ids]
    gpu = lambda rr: union((r[7],r[8]) for r in rr)
    inclusive = gpu(chosen)
    exclusive = gpu(rows)-gpu(r for r in rows if r[2] not in ids)
    return dict(commands=len(chosen), command_sum_ns=sum(r[8]-r[7] for r in chosen),
                command_union_ns=inclusive, command_exclusive_ns=exclusive,
                overlap_other_ns=inclusive-exclusive,
                host_submit_union_ns=union((r[5],r[6]) for r in chosen),
                host_open_wait_union_ns=union((r[5]-r[12],r[5]) for r in chosen if r[12]))


def trace(n, data):
    path = EV+f"tail-{n}/"
    rec = path+"records/"
    plan, summary = data[rec+"plan.json"], data[path+"verified.json"]
    ref = data[SMALL if n == 8192 else LARGE]
    clean, prof = (data[rec+f"dictionary-{a}-{n}.json"] for a in ("current","gpu"))
    metal = data[rec+f"dictionary-gpu-{n}.metal.json"]
    tag = "m5extended" if n == 8192 else "m5attnl"
    check(plan["builds"][str(n)]["current"]["build"] == tag and
          ref["hashes"][tag+"/oscilla"] == clean["binary_sha256"] and
          ref["settings"][str(n)] == clean["marker"][1] and
          clean["marker"] == prof["marker"] and
          clean["token_ids"] == prof["token_ids"] and len(clean["token_ids"]) == 64 and
          clean["prompt_sha256"] == prof["prompt_sha256"] and
          summary["power"] == "AC Power" and summary["matched_predictions"] == 64 and
          (clean["ttft_s"],prof["ttft_s"]) == (summary["clean_s"],summary["profile_s"]),
          "mismatched trials")
    for row, arm in ((clean,"current"),(prof,"gpu")):
        meta = plan["builds"][str(n)][arm]
        check(row["n"] == n and row["binary_sha256"] == meta["binary"] and
              row["settings"] == meta["settings"] and row["reused_tokens"] == row["swapouts_pages"] == 0
              and row["peak_gib"] < 12 and row["cache_bits"] == 4 and row["completed"], "arm")
    check(metal["n"] == n and metal["max_pending"] == 6 and not metal["dispatch_sampling"]
          and metal["traffic_counter_names"] == 0 and len(metal["rows"]) == summary["commands"],
          "unexpected profile")
    return tag, summary, metal


def account(n, metal):
    check(n in (8192,32704), "length")
    fused = n == 32704
    width = 2044 if fused else 2048
    rows = metal["rows"]
    i = last = 0
    totals = Counter()
    envelopes = {"gpu": [], "host": []}
    block_ns = []
    for chunk in range(n//width):
        m = min(width,n-1-chunk*width)
        work = block(m, fused)
        for layer in range(LAYERS):
            totals.update(work)
            begin = None
            for stage in range(10):
                if stage == 3 and not chunk or stage == 8 and fused:
                    continue
                r = rows[i]
                i += 1
                check(len(r) == 13 and all(type(v) is int and v >= 0 for v in r)
                      and r[:4] == [chunk,layer,stage,m] and last+r[12] <= r[5] < r[6] <= metal["window_ns"]
                      and r[7] < r[8] <= metal["window_ns"], "command coverage or clock")
                last = r[6]
                if stage == 7:
                    begin = i-1
            commands = rows[begin:i]
            writes = [2*m*F, 2*m*H] if fused else [4*m*F, 2*m*F, 2*m*H]
            check([r[4] for r in commands] == writes and sum(writes) == work["exposed_tensor_writes_bytes"],
                  "FFN tensor bytes")
            block_ns.append(union((r[7], r[8]) for r in commands))
            for name, start in (("gpu",7),("host",5)):
                envelopes[name].append((min(r[start] for r in commands),max(r[start+1] for r in commands)))
    check(i == len(rows) and totals["rows"] == (n-1)*LAYERS, "missing or extra layer")
    timing = {k:clocks(rows,v) for k,v in (("all",set(range(10))),("ffn",FFN),
              ("gate_up",{7}),("activation",{8}),("down",{9}))}
    timing["ffn"].update(gpu_envelope_union_ns=union(envelopes["gpu"]),
                         host_envelope_union_ns=union(envelopes["host"]))
    block_ns.sort()
    timing["ffn"]["block_union_ns_by_percentile"] = {
        str(p):block_ns[(len(block_ns)*p-1)//100] for p in (10,50,90)}
    return dict(totals), timing


def scenario(clean, profile, budget, replacement):
    # Both budget and replacement are on the instrumented time scale.
    delta = (budget-replacement)*clean/profile
    return dict(estimated_ttft_s=clean-delta, saved_s=delta, saved_pct=100*delta/clean)


def estimates(n, data, summary, totals, ffn):
    clean, profile = summary["clean_s"], summary["profile_s"]
    upper, lower = ffn["command_union_ns"]/S, ffn["command_exclusive_ns"]/S
    check(0 < lower <= upper < profile, "bad interval budget")
    one = totals["issued_shape_mac_ops"]/3/1e12
    hot, square = (data[EV+sample+"/verified.json"] for sample in ("hot-01","square-01"))
    check(hot["power"] == square["power"] == "AC Power" and
          not square["lengths"][str(n)]["proceed_to_operator_test"], "unexpected proxy")
    def arithmetic(ev, method):
        # Repeated BF16 inputs. No packed loader or activation in either proxy.
        rate = lambda shape: ev["by_shape"][shape][method]["useful_tops"]
        return one*(2/rate("proj5120") + 1/rate("down17408"))
    helper = arithmetic(hot,"helper")
    fast = arithmetic(square,"square")
    measured = data[EV+"frag-02/verified.json"]["lengths"][str(n)]
    check(not measured["advance"], "unexpected fragment result")
    times = measured["weighted_mean_ms"]
    control = "separate" if n == 8192 else "fused"
    # Restrict credit to measured fusion, preserving all packed block costs.
    packed = lower*times["fused"]/times[control]
    goals = {}
    for label, multiplier in (("30pct",.7),("60pct",.4)):
        target = summary["prior_goal_s"]*(multiplier/.4)
        available = upper-(clean-target)*profile/clean
        goals[label] = dict(ttft_s=target,
                            required_ffn_speedup=upper/available if available > 0 else None,
                            required_padded_tops=(3*one/available if available > 0 else None))
    return dict(
        measured_command_useful_tops=totals["useful_mac_ops"]/1e12/upper,
        packed_synthetic_wall_ms_per_block=times,
        packed_synthetic_fusion_ratio=times["fused"]/times[control],
        conservative_fusion_only=scenario(clean,profile,lower,packed),
        hot_helper_sensitivity=scenario(clean,profile,lower,helper),
        optimistic_no_exposed_overhead=scenario(clean,profile,upper,fast),
        optimistic_ffn_proxy_s=fast,
        zero_ffn_floor_s=clean*(1-upper/profile), historical_targets=goals)


def length(n, data):
    tag, summary, metal = trace(n,data)
    totals, timing = account(n,metal)
    check(timing["all"]["command_union_ns"] == round(S*summary["gpu"]["covered_s"]) and
          timing["all"]["host_submit_union_ns"] == round(S*summary["host"]["covered_s"]) and
          timing["all"]["host_open_wait_union_ns"] == round(S*summary["host"]["open_including_throttle_s"]),
          "clock discrepancy")
    for stage, key in (("gate_up","gateUp"),("activation","activation"),("down","down")):
        check(timing[stage]["command_sum_ns"] == summary["stages"].get(key,{}).get("gpu_ns",0),
              "stage discrepancy")
    forecast = estimates(n, data, summary, totals, timing["ffn"])
    stream = no_handoff(totals)
    check(stream["net_added_device_bytes_if_all_spilled"] > 0 and
          forecast["optimistic_no_exposed_overhead"]["estimated_ttft_s"] >
          forecast["historical_targets"]["30pct"]["ttft_s"], "revisit decision")
    return dict(route=tag, clean_ttft_s=summary["clean_s"], profile_ttft_s=summary["profile_s"],
                prompt_window_ns=metal["window_ns"], measured_clocks=timing, modeled_control=totals,
                modeled_channel_streaming=stream, scenarios=forecast)


def report(repo):
    repo = Path(repo)
    data = inputs(repo)
    return dict(schema=1, inputs_sha256=INPUTS, sources=sources(repo,data),
                decision="No device trial for one 64-row owner streaming 272 hidden slices.",
                scope="Single AC clean/profile pair per length. Multirow FFN only, layers 0 through 38. "
                      "Other work remains charged. The clean path has no per-stage timestamps.",
                traffic="Source-level bytes and shape counts. Device expressions exclude the optional "
                        "terminal LHS prefetch. Tensor, lane and threadgroup counts overlap conceptually. "
                        "No measured DRAM traffic, instruction counts, bandwidth or unpack durations.",
                clocks="Host submit, queue throttle and command clocks are distinct. A block envelope "
                       "includes internal gaps. The host and GPU time origins differ.",
                assumptions="Scale profile intervals by clean/profile. Credit standalone packed fusion only "
                            "on exclusive time in the conservative scenario. Optimistic arithmetic uses the "
                            "square proxy medians on padded shapes with no exposed overhead, assigning "
                            "all overlap to the FFN. No guaranteed savings or hardware peak inferred.",
                mac_ops="A multiply and an accumulation count as two operations. Rates exclude affine, "
                        "SwiGLU and conversion work. Null goals are impossible even at zero FFN cost.",
                single_block_by_rows={str(m):block(m,m<2047) for m in (2048,2047,2044,2043)},
                lengths={str(n):length(n,data) for n in (8192,32704)})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1])
    print(json.dumps(report(parser.parse_args().repo), sort_keys=True, indent=2, allow_nan=False))
