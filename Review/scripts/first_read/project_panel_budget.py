"""Planning bound from a strictly verified 32K clean/diagnostic pair.

    python3 -I -B -S project_panel_budget.py TAIL_OUT --pin PLAN_SHA256

The first chunk uses ordinary attention and is excluded. These sums are
intervals on captured commands and can overlap. No timing is attributed to
the proposed kernel without an actual measurement.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import runpy


base = runpy.run_path(str(Path(__file__).with_name("project_tail_run.py")))
check = base["check"]


def budget(folder,pin):
    result = base["verify"](folder,pin)
    check(result["n"]==32704,"Only resident 32K history is eligible")
    rows = base["parse"]((folder/"dictionary-gpu-32704.metal.json").read_bytes())["rows"]
    selected = [r for r in rows if r[0] and r[2] in (3,4)]
    check(len(selected)==1170,"Missing historical pairs")
    convert,attention = (sum(r[8]-r[7] for r in selected if r[2]==s)/1e9 for s in (3,4))
    union = base["strict"]["intervals"]([(r[7],r[8]) for r in selected])["covered_s"]
    visits, visible = 0,0
    for r in selected:
        if r[2]!=4:
            continue
        start, m = 2044*r[0],r[3]
        for q in range(0,m,64):
            visits += 40*((start+min(m,q+64)+31)//32)
            visible += 40*((start+q)//32)
    gap = result["clean_s"]-result["prior_goal_s"]
    costs = []
    for factor in (1,1.25,1.5,2):
        overhead = (factor-1)*convert
        costs.append(dict(conversion_time_factor=factor, extra_conversion_s=overhead,
                          break_even_attention_saved_pct=100*overhead/attention,
                          conditional_net_s_at_five_pct=attention*.05-overhead))
    return dict(n=result["n"],pin=pin,power=result["power"],clean_s=result["clean_s"],
                prior_goal_s=result["prior_goal_s"],clean_gap_to_prior_goal_s=gap,
                historical_attention_command_s=attention,conversion_command_s=convert,
                command_sum_ceiling_s=attention+convert,overlap_adjusted_union_s=union,
                logical_dense_bytes=sum(r[4] for r in selected if r[2]==3),
                max_logical_dense_pair_bytes=max(r[4] for r in selected if r[2]==3),
                extra_dense_bytes=0,extra_conversions=0,historical_tile_visits=visits,
                fully_visible_tile_visits=visible,sensitivity=costs,
                scope="The optimistic ceiling deletes all identified history attention and conversion "
                      "commands while holding other work fixed. It is not observed savings. Logical "
                      "storage and tile visits do not measure traffic or cache efficiency.")


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--pin",required=True)
    args = p.parse_args()
    print(json.dumps(budget(args.out/"records",args.pin),indent=2,allow_nan=False))
