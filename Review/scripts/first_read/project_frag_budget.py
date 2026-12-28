"""Offline FFN planning using the paired AC trials and resident arithmetic probe."""
from argparse import ArgumentParser
import json
from pathlib import Path
import runpy


cost = runpy.run_path(str(Path(__file__).with_name("project_throughput.py")))
check, pinned, parse = (cost[k] for k in ("check","pinned","parse"))
PINS = {"tail-8192":"94a1f7d35768ddee08c83377cba90f766b0349f494111dc455ad75db50e9e1bd",
        "tail-32704":"5e629ce1654be93910fb3d83c765219b0c37794183d2f038941eaa6eb0e2da22",
        "hot-01":"1efd90a5b70fbf4821dd2fd8c187a0259d9180820619f04e4bebddef1a2ae448"}


def model(root):
    refs = {name:parse(pinned(root/name/"verified.json",pin)) for name,pin in PINS.items()}
    check(all(s["power"]=="AC Power" for s in refs.values()),"AC references required")
    hot = refs["hot-01"]["by_shape"]["down17408"]["helper"]["useful_tops"]
    layers,width,k,f = 39,2048,cost["H"],cost["FF"]
    panels = k//64
    words = width*f*panels
    lengths = {}
    for n,chunks in ((8192,4),(32704,16)):
        evidence = cost["length"](root,n)
        summary = refs[f"tail-{n}"]
        rows = parse(pinned(root/f"tail-{n}/records/dictionary-gpu-{n}.metal.json",
                            evidence["metal_sha256"]))["rows"]
        ffn = evidence["groups"]["feed_forward"]
        down_id = cost["LABELS"].index("down")
        check(len([r for r in rows if r[2]==down_id])==chunks*layers,"down projection count")
        down = cost["union_ns"](rows,{down_id})/1e9
        work = 2*(n-1)*layers*k*f
        check(ffn["useful_ops"]==3*work,"FFN operation count")
        rate = work/down/1e12
        ratio = evidence["clean_to_profile_ratio"]
        baseline = summary["clean_s"]
        total = ffn["command_union_s"]
        stage = summary["stages"]
        lengths[str(n)] = dict(
            chunks=chunks,clean_s=baseline,target_s=evidence["frozen_goal_s"],
            ffn_command_share_pct=sum(stage[t]["command_share_pct"]
                                      for t in ("gateUp","activation","down") if t in stage),
            ffn_union_s=total,down_union_s=down,down_useful_tops=rate,
            down_zero_cost_floor_s=baseline-down*ratio,
            saved_s_if_down_reaches_hot_helper=down*(1-rate/hot)*ratio,
            saved_s_if_down_takes_10pct_less=down*.10*ratio,
            saved_s_if_ffn_takes_1pct_less=total*.01*ratio,
            ffn_rate_multiple_to_target=ffn["overlap_assigned_to_selected"]["required_speedup"],
            padding_rows=chunks*width-(n-1))
    return dict(hot_helper_down_useful_tops=hot,lengths=lengths,
        per_chunk_layer=dict(logical_read_bytes=2*words,output_panels=panels,
            old_vec4_terms=words//4,new_vec8_terms=words//8,max_added_scratch_bytes=5*(k+f)*2),
        scope="Duration scenarios assign shared intervals to the chosen stage and scale by clean/profile. "
              "The hot helper uses repeated operands. Source-level vector counts exclude final speculative "
              "prefetch. These figures do not measure instruction issue, physical bandwidth or hardware peak.")


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("evidence",type=Path)
    print(json.dumps(model(p.parse_args().evidence),indent=2,allow_nan=False))
