"""Useful arithmetic needed to reach the frozen first-token goal on M5 Pro.

    python3 -I -B -S project_throughput.py EVIDENCE

EVIDENCE contains tail-8192 and tail-32704. No hardware or weights are
required. Each scenario uses that length's own paired clean/profile trial.
"""
from argparse import ArgumentParser
import json
from math import ceil
from pathlib import Path
import runpy


tail = runpy.run_path(str(Path(__file__).with_name("project_tail_run.py")))
check, pinned, parse = (tail[k] for k in ("check","pinned","parse"))
PINS = {
    8192: ("bb3cf762c172cf3fca4bb3e0c5b80fbf47c78a351577ed1bc2383c534fcd3ef4",
           "cbe71362e78b5027d2900c8fb8f16ce2ac741eb7fce25b5cbacbfb11f78bbfcf"),
    32704: ("d3e1f75bda07615f069bf31442c5636c3217a649a78bd83050f6bf6338c6bc41",
            "bf67af6f0b51126d654165b5af3e5135bde618fa340bb93788d71370941fadd0"),
}
H, KV, FF, HEADS, DIM = 5120, 1024, 17408, 40, 128
LABELS = tail["strict"]["LABELS"]
PROJ = {1,5,7,9}
ATTN = {4}
GROUPS = dict(projections=PROJ, causal_attention=ATTN, combined=PROJ|ATTN,
              feed_forward={7,8,9})
MACS_PER_ROW = {1:H*(H+2*KV),5:H*H,7:2*H*FF,9:FF*H}


def operations(rows,n):
    # One multiply and one accumulation per MAC, including the first.
    # Only real rows and causally valid pairs contribute. Every attention
    # pair has a 128-term score and contributes to 128 output channels.
    width = 2048 if n==8192 else 2044
    totals = [0]*len(LABELS)
    pairs = 0
    for chunk,layer,stage,m,*_ in rows:
        check(0<=layer<39 and m==min(width,n-1-chunk*width) and m>0,"Unexpected active rows")
        if stage in MACS_PER_ROW:
            totals[stage] += 2*m*MACS_PER_ROW[stage]
        if stage==4:
            valid = HEADS*(chunk*width*m + m*(m+1)//2)
            pairs += valid
            totals[stage] += 4*DIM*valid
    check(pairs==39*HEADS*n*(n-1)//2, "Missing or duplicated causal pairs")
    for stage,macs in MACS_PER_ROW.items():
        check(totals[stage]==2*39*(n-1)*macs,"Missing or duplicated projection rows")
    return totals,pairs


def union_ns(rows,stages):
    end = covered = 0
    for a,b in sorted((r[7],r[8]) for r in rows if r[2] in stages):
        covered += max(0,b-max(end,a))
        end = max(end,b)
    return covered


def scenario(clean,goal,scaled,ops):
    # Assign one selected share of the clean TTFT to the operations.
    # Keep every other cost fixed. A nonpositive budget precludes any
    # finite speedup achieving the target under that assumption.
    fixed = clean-scaled
    check(0<=fixed<clean,"Out-of-range time share")
    budget = goal-fixed
    return dict(scaled_selected_s=scaled,zero_cost_floor_s=fixed,
                doubled_rate_s=fixed+scaled/2,
                required_speedup=scaled/budget if budget>0 else None,
                required_useful_tops=ops/1e12/budget if budget>0 else None)


def length(evidence,n):
    folder = evidence/("tail-"+str(n))
    plan,metal_pin = PINS[n]
    result = tail["verify"](folder/"records",plan)
    check(result==parse((folder/"verified.json").read_bytes()) and result["n"]==n,
          "Different paired summary")
    metal = folder/"records"/f"dictionary-gpu-{n}.metal.json"
    rows = parse(pinned(metal,metal_pin))["rows"]
    op,pairs = operations(rows,n)
    clean,profile,goal = (result[k] for k in ("clean_s","profile_s","prior_goal_s"))
    check(0<goal<clean and 0<goal<profile,"Invalid target")
    all_ids = set(range(len(LABELS)))
    union = union_ns(rows,all_ids)
    total = sum(r[8]-r[7] for r in rows)
    check(round(result["gpu"]["covered_s"]*1e9)==union and
          round(result["gpu"]["sum_s"]*1e9)==total,"Wrong command coverage")
    scale = clean/profile
    layers = [[r for r in rows if r[1]==i] for i in range(39)]
    groups = {}
    for name,ids in GROUPS.items():
        count = sum(op[k] for k in ids)
        inclusive = union_ns(rows,ids)
        exclusive = union-union_ns(rows,all_ids-ids)
        check(0<exclusive<=inclusive<=union,"Invalid overlap")
        # Equal-work layers, each including all full and final short chunks.
        rates = sorted(count/39/1e3/union_ns(layer,ids) for layer in layers)
        groups[name] = dict(
            useful_ops=count, command_union_s=inclusive/1e9,
            shared_with_other_commands_s=(inclusive-exclusive)/1e9,
            measured_union_useful_tops=count/1e3/inclusive,
            layer_useful_tops={f"p{p}":rates[ceil(p*len(rates)/100)-1] for p in (10,50,90)},
            overlap_assigned_to_selected=scenario(clean,goal,inclusive/1e9*scale,count),
            overlap_assigned_to_fixed=scenario(clean,goal,exclusive/1e9*scale,count))
    best = max(all_ids,key=lambda s:union_ns(rows,{s}))
    most = union_ns(rows,{best})/1e9*scale
    return dict(n=n,plan_sha256=plan,metal_sha256=metal_pin,power=result["power"],
                measured_multirow_tokens=n-1,measured_layers=39,head_query_key_pairs=pairs,
                useful_ops={LABELS[i]:v for i,v in enumerate(op) if v},
                clean_s=clean,profile_s=profile,clean_to_profile_ratio=scale,
                command_sum_s=total/1e9,command_union_s=union/1e9,overlap_s=(total-union)/1e9,
                frozen_goal_s=goal,gap_s=clean-goal,
                clean_whole_request_useful_tops=sum(op)/1e12/clean,
                target_whole_request_minimum_useful_tops=sum(op)/1e12/goal,
                largest_single_stage=LABELS[best],largest_scaled_stage_s=most,
                any_single_stage_can_close_gap_at_zero_cost=(clean-most<=goal),groups=groups)


def report(evidence):
    return dict(
        scope="Fresh M5 Pro Qwen3-14B. Count useful projection and causal QK/PV multiply-adds only. "
              "One multiply-add counts as two operations. No counts for padding, unpacking, softmax, "
              "activation, cache, normalization, layer 39 or the final single token. Their times remain "
              "in the measured requests. Long gate/up includes fused activation in the same command.",
        units="Useful TOP/s means 1e12 counted operations per second. Neither GPU peak, utilization "
              "nor memory bandwidth is inferred. Timings are command intervals and may include other work.",
        sensitivity="Scale measured interval unions by clean TTFT / profiled TTFT. Hold the remainder "
                    "fixed. Assign all overlap with unrelated commands first to selected work, then to "
                    "fixed time. Null denotes no finite solution. Percentiles use nearest ranks across "
                    "the 39 equal-work layers within one run. These are scenarios, not confidence bounds.",
        target="Each target is 40% of the pinned earlier original mean. Current clean trials and target "
               "baselines differ in power and workload. This is a planning comparison.",
        lengths={str(n):length(evidence,n) for n in PINS})


if __name__=="__main__":
    cmd = ArgumentParser(description=__doc__)
    cmd.add_argument("evidence",type=Path)
    print(json.dumps(report(cmd.parse_args().evidence),indent=2,allow_nan=False))
