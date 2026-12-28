"""Replay AC command intervals and size an alternate, exact tensor backend.

    python3 -I -B -S scripts/first_read/project_backend_budget.py EVIDENCE

Only CPU arithmetic. Uses archived AC profiles and earlier fixed battery goals.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
prior = HERE.parents[1]/"docs/prefill/scheduling/m5/summary.json"
cost = runpy.run_path(str(HERE/"project_throughput.py"))
check,parse,pinned = (cost[k] for k in ("check","parse","pinned"))
BASE = "1c876ecbe89226a2047ed96dda7349f52f42d0416aa08e958f9ef2c696c9f8a0"
HOT = "1efd90a5b70fbf4821dd2fd8c187a0259d9180820619f04e4bebddef1a2ae448"
PANEL = "a4bd73b48dc362f493efca27f01c3e8a098dba9995c13beb3d21b0bbb92df53e"
SPLITS = ("overlap_assigned_to_selected","overlap_assigned_to_fixed")


def bounds(clean,goal,group):
    cases = [cost["scenario"](clean,goal,group[k]["scaled_selected_s"],group["useful_ops"])
             for k in SPLITS]
    return {k:[s[k] for s in cases] for k in ("required_speedup","required_useful_tops")}


def length(evidence,n,ref,hot,fastest):
    t = cost["length"](evidence,n)
    clean,groups = t["clean_s"],t["groups"]
    check(t["power"]=="AC Power" and ref["power"]=="Battery Power" and
          t["frozen_goal_s"]==ref["target_s"]==ref["original_s"]*.4,"control mismatch")
    combined = groups["combined"]
    work = combined["useful_ops"]
    weights = hot["duration_sensitivity"][str(n)]["sustained_proxy"]["useful_ops"]
    check(sum(weights.values())==work,"incorrect stage weights")
    tested = {}
    for method in ("helper","persistent"):
        estimate = work/sum(count/hot["by_shape"][k][method]["useful_tops"] for k,count in weights.items())
        expected = hot["duration_sensitivity"][str(n)]["sustained_proxy"][method]["weighted_tops"]
        check(abs(estimate-expected)<1e-10,"incorrect weighted rate")
        tested[method] = estimate
    targets = {}
    for pct in (30,60):
        goal = ref["original_s"]*((100-pct)/100)
        by_stage = {name:bounds(clean,goal,b) for name,b in groups.items()}
        if pct==60:
            check(by_stage["combined"]["required_speedup"]==
                  [combined[k]["required_speedup"] for k in SPLITS],"inconsistent fixed goal")
        targets[str(pct)] = dict(target_s=goal,gap_s=clean-goal,
            bare_minimum_tops=work/goal/1e12,by_stage=by_stage)
    floor = [combined[k]["zero_cost_floor_s"] for k in SPLITS]
    arithmetic = work/fastest/1e12
    return dict(clean_ac_s=clean,original_battery_s=ref["original_s"],targets=targets,
                combined_useful_ops=work,proxy_weights=weights,observed_proxy_tops=tested,fixed_s=floor,
                seconds_at_best_hot_rate=dict(no_other_work=arithmetic,
                    fixed_costs=[arithmetic+x for x in floor]),
                gate_tops=max(targets["30"]["by_stage"]["combined"]["required_useful_tops"]))


def report(evidence):
    prior_data = parse(pinned(prior,BASE))["lengths"]
    check(sha256((HERE/"project_throughput.py").read_bytes()).hexdigest()==
          "d27b5599b3df7dc070d0b7552e867111affc5f382a3bb7a8f6114afe40c7a122","cost logic changed")
    hot = parse(pinned(evidence/"hot-01/verified.json",HOT))
    panel = parse(pinned(evidence/"layout-01/verified.json",PANEL))
    check(hot["power"]=="AC Power" and panel["exact"],"unexpected controls")
    rates = [(result[method]["useful_tops"],name,method) for name,result in hot["by_shape"].items()
             for method in ("helper","persistent")]
    best,shape,method = max(rates)
    long = panel["lengths"]["32704"]
    delta = long["sum_median_ms"]["resident"]-long["sum_median_ms"]["panels"]
    return dict(best_hot_median_tops=best,shape=shape,method=method,
        long_panel_linear_saving_s=delta*39/1000,
        lengths={str(n):length(evidence,n,prior_data[str(n)],hot,best) for n in (8192,32704)},
        scope="Compare frozen battery targets to AC dictionary planning estimates only. Each pair "
              "assigns shared GPU intervals to selected then fixed work. Null means even deleting "
              "the selected stage is insufficient. Applying the fastest repeated-operand shape to "
              "all arithmetic and extending the panel medians across 39 layers are thought experiments.")


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("evidence",type=Path)
    print(json.dumps(report(p.parse_args().evidence),indent=2,allow_nan=False))
