"""Offline first-read sensitivity. No device access, tokenization or inference."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose,isfinite
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EV = "docs/prefill/project-cycle/evidence/"
BATTERY = "docs/prefill/scheduling/m5/summary.json"
SCREENS = {
    "device":"Research/ProjectDeviceMatrix/evidence/mtx-02/verified.json",
    "palette":"Research/ProjectPalette/evidence/pal-01/verified.json",
    "streams":"Research/ProjectDualStream/evidence/dual-01/verified.json",
}
INPUTS = {
    BATTERY:"1c876ecbe89226a2047ed96dda7349f52f42d0416aa08e958f9ef2c696c9f8a0",
    EV+"tail-8192/records/dictionary-gpu-8192.metal.json":
        "cbe71362e78b5027d2900c8fb8f16ce2ac741eb7fce25b5cbacbfb11f78bbfcf",
    EV+"tail-32704/records/dictionary-gpu-32704.metal.json":
        "bf67af6f0b51126d654165b5af3e5135bde618fa340bb93788d71370941fadd0",
    EV+"tail-8192/verified.json":"94a1f7d35768ddee08c83377cba90f766b0349f494111dc455ad75db50e9e1bd",
    EV+"tail-32704/verified.json":"5e629ce1654be93910fb3d83c765219b0c37794183d2f038941eaa6eb0e2da22",
    EV+"epilogue-8192/verified.json":"b34e9aaa9d5dbcee100324d0c95bdafd5a7adca5f2851768b3ae53c35037467e",
    EV+"epilogue-32704/verified.json":"0509a955e21c5dbdf428e71f454340859714060d1878e50db5fdafc7169f8e9e",
    EV+"panels/verified.json":"0c4bd319e828ff26a6f45395da099b74a55ebc32e61c4384830266ac952589e8",
    EV+"square-01/verified.json":"38b658d5ac77b1d6906689d45b7d9e37f86a88d0c8ae0d5b5f54955feb0fdd1b",
    EV+"throughput.json":"81060b684190094622ab6e6cddbc1cb534ff553e106eba85efbb58df54738ef0",
    SCREENS["device"]:"7c1114b383d50e1d51ca842d023d53e9a2e6c822922ddbb3dd863488bb1b18c5",
    SCREENS["palette"]:"5debe563d7d695c78bc63c049f1d32a01113599d0d9235dd56959bb4a015f389",
    SCREENS["streams"]:"8d02fde1deed7222964f9bdd1a23e36eda6ddc330c3cba2f47975ec244ea98b4",
}
AC_PLAN = "4807d7a5e5fdde634b44b98bc7e18cfc9f606ad1c7fdbfad8fe4fc6ac31ec440"
WIDTHS = {8192:2048,32704:2044}
PROJECTIONS = {1,5,7,9}
ARM = {"original","current"}
GROUPS = {"projections":PROJECTIONS,"attention":{4},"combined":PROJECTIONS|{4}}
S = 1_000_000_000


def check(ok,why):
    if not ok:
        raise ValueError(why)


def parse(raw):
    def pairs(items):
        check(len(dict(items))==len(items),"Duplicate field")
        return dict(items)
    def invalid(_):
        raise ValueError("Nonfinite value")
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=invalid)


def evidence(repo):
    out = {}
    for name,pin in INPUTS.items():
        path = Path(repo)/name
        check(path.is_file() and not path.is_symlink(),"Missing "+name)
        data = path.read_bytes()
        check(sha256(data).hexdigest()==pin,"Changed "+name)
        out[name] = parse(data)
    return out


def union(rows):
    end = total = 0
    for a,b in sorted((r[7],r[8]) for r in rows):
        check(0<=a<b,"GPU interval")
        total += max(0,b-max(a,end))
        end = max(b,end)
    return total


def profile(data,n):
    name = EV+f"tail-{n}/"
    ac = data[name+"verified.json"]
    trace = data[name+f"records/dictionary-gpu-{n}.metal.json"]
    old = data[EV+"throughput.json"]["lengths"][str(n)]
    rows = trace["rows"]
    check(ac["power"]=="AC Power" and ac["matched_predictions"]==64 and trace["n"]==n and
          ac["n"]==n and not trace["dispatch_sampling"] and trace["traffic_counter_names"]==0,
          "Wrong pair")
    w = WIDTHS[n]
    # One useful multiply and one addition at each projected coefficient,
    # and for each feature in both causal QK and PV. Padding is excluded.
    coeff = {1:5120*(5120+2*1024),5:5120**2,7:2*5120*17408,9:5120*17408}
    ops = {s:0 for s in PROJECTIONS|{4}}
    seen = set()
    for j,l,s,m,*_ in rows:
        check(0<=j<n//w and 0<=l<39 and m==min(w,n-1-j*w),"Wrong geometry")
        if s in ops:
            check((j,l,s) not in seen,"Duplicate projection or attention")
            seen.add((j,l,s))
            ops[s] += (4*40*128*(j*w*m+m*(m+1)//2) if s==4 else 2*m*coeff[s])
    check(len(seen)==39*(n//w)*5 and ops[4]==4*40*128*39*(n-1)*n//2,"Missing work")
    full = union(rows)
    check(full==round(ac["gpu"]["covered_s"]*S),"Command union drift")
    group = {}
    for key,ids in GROUPS.items():
        ref = old["groups"]["causal_attention" if key=="attention" else key]
        count = sum(ops[s] for s in ids)
        inc = union([r for r in rows if r[2] in ids])
        exc = full-union([r for r in rows if r[2] not in ids])
        check(0<exc<=inc<=full and ref["useful_ops"]==count and
              round(ref["command_union_s"]*S)==inc and
              round(ref["shared_with_other_commands_s"]*S)==inc-exc,"Prior ledger drift")
        group[key] = dict(useful_ops=count,interval_s=[inc/S,exc/S],
                          share=[t/S/ac["profile_s"] for t in (inc,exc)],
                          measured_useful_tops=count/(1000*inc))
    return dict(ac_clean_s=ac["clean_s"],ac_profile_s=ac["profile_s"],
                observed_clean_peak_gib=ac["clean_peak_gib"],command_union_s=full/S,
                groups=group,stage_product_ops=ops)


def stage_math(current,goal,share,work):
    selected = current*share
    remain = current-selected
    available = goal-remain
    return dict(max_stage_s=available,
                required_multiplier=selected/available if available>0 else None,
                required_useful_tops=work/1e12/available if available>0 else None)


def model(original,current,prof,proxy):
    check(0<original<1e5 and 0<current<1e5,"Invalid waits")
    goals = {}
    for pct in (30,60):
        goal = original*((100-pct)/100)
        cases = {}
        for name in ("projections","combined"):
            g = prof["groups"][name]
            bounds = [stage_math(current,goal,f,g["useful_ops"]) for f in g["share"]]
            cases[name] = {k:[r[k] for r in bounds] for k in bounds[0]}
            # Conditional arithmetic-only work that would have to disappear
            # if a single backend sustained the chosen rate with no overhead.
            cases[name]["proxy_work_removal_pct"] = [
                None if rate is None else 100*max(0,1-proxy/rate)
                for rate in cases[name]["required_useful_tops"]]
        # At unequal rates the 0.57 ms of shared projection/attention
        # intervals at 8K must still be priced once. Attribute those to
        # projections for inclusive bounds and attention for exclusive.
        mixed = {"min_projection_if_attention_free":[],
                 "min_attention_if_projection_doubled":[]}
        for p,both in zip(prof["groups"]["projections"]["share"],
                          prof["groups"]["combined"]["share"]):
            a = both-p
            room = goal/current - (1-both)
            mixed["min_projection_if_attention_free"].append(p/room if room>0 else None)
            mixed["min_attention_if_projection_doubled"].append(
                a/(room-p/2) if room>p/2 else None)
        goals[str(pct)] = dict(goal_s=goal,gap_s=current-goal,
                               further_current_cut_pct=100*(1-goal/current),**cases,mixed=mixed)
    curves = {}
    for name in ("projections","combined"):
        g = prof["groups"][name]
        fixed = [current*(1-f) for f in g["share"]]
        curves[name] = dict(zero_time_floor_s=fixed,
                            double_speed_wait_s=[(current+t)/2 for t in fixed],
                            at_proxy_s=[t+g["useful_ops"]/1e12/proxy for t in fixed])
    return dict(original_s=original,current_s=current,current_saving_pct=100*(1-current/original),
                estimates=goals,curves=curves)


def controls(data,n,prof,rate):
    past = data[BATTERY]["lengths"][str(n)]
    ref = past["routes"]["current"]
    check(past["power"]=="Battery Power" and ref["matched_ids"]==128 and
          ref["active_cache_matches"] and isclose(past["original_s"]*.4,past["target_s"]),
          "Historical control")
    out = {"historical_battery":model(past["original_s"],ref["mean_s"],prof,rate),
           "historical_goal_vs_ac_trace":model(past["original_s"],prof["ac_clean_s"],prof,rate)}
    for study in [f"epilogue-{n}"]+(["panels"] if n==32704 else []):
        block = data[EV+study+"/verified.json"]
        arms = block["timed"]
        check(block["n"]==n and block["power"]=="AC Power" and
              block.get("cache_match_and_exact_fallback",block.get("active_cache_and_fallback_match"))
              and all(arms[a]["matched_predictions"]==128 for a in ARM),"Older AC control")
        out[study] = model(arms["original"]["mean_s"],arms["current"]["mean_s"],prof,rate)
    return out


def screens(data,n):
    out = {}
    for name,path in SCREENS.items():
        raw = data[path]
        r = raw["lengths"][str(n)]
        check(raw["power"]=="AC Power" and raw["swapouts"]==0 and not raw["eligible_for_release"]
              and not r["passed"],"Eligibility drift")
        if name=="streams":
            check(raw["exact"] and not raw["advance"] and raw["measured_pairs"]==240,"Stream trial")
            out[name] = dict(saved_pct=r["saved_pct"],wins=r["pairs_won"],pairs=r["pairs"],
                             measured_pair_tops=r["pair_useful_tops"],
                             estimated_wait_saving_pct=r["exclusive_wait_saved_pct"])
        else:
            check(raw["all_exact"] and not raw["advance_primary"]
                  and raw["checked_warm_and_measured_outputs"]==480,"Block trial")
            primary = "block" if name=="device" else "all"
            s = r["stats"][primary]
            check(s["eligible"] and not s["clears_threshold"],"Block gate")
            out[name] = dict(saved_pct=s["saved_pct"],case_wins=s["wins"],cases=6,
                             completed_block_tops=[s["useful_control_tops"],s["useful_candidate_tops"]])
    return out


def finite(x):
    return type(x) in (float,int) and isfinite(x)


def same(x,y):
    return finite(x) and isclose(x,y,abs_tol=1e-10,rel_tol=1e-12)


def fresh(summary,repo=ROOT):
    """Accept the completed controls.py replay dictionary or its JSON file.

    The supplied report must already be replayed by ProjectAC. This helper
    verifies registration and arithmetic, not the underlying hardware logs.
    """
    data = evidence(repo)
    if isinstance(summary,(str,Path)):
        summary = parse(Path(summary).read_bytes())
    check(type(summary) is dict and set(summary)=={"plan","device_s","lengths","cache_audits",
          "timed_predictions","max_gpu_start_pct"} and summary["plan"]==AC_PLAN and
          finite(summary["device_s"]) and summary["device_s"]>0 and
          type(summary["cache_audits"]) is int and summary["cache_audits"]==4 and
          type(summary["timed_predictions"]) is int and summary["timed_predictions"]==1024 and
          type(summary["max_gpu_start_pct"]) is int and 0<=summary["max_gpu_start_pct"]<=15 and
          type(summary["lengths"]) is dict and set(summary["lengths"])=={"8192","32704"},
          "Need the complete registered AC replay")
    out = {}
    for n in WIDTHS:
        key = str(n)
        row = summary["lengths"][key]
        check(type(row) is dict and set(row)=={"mean_s","peak_gib","per_document_s","paired_wins",
              "saved_pct","target30_s","target60_s","correct_fields_per_panel"} and
              all(type(row[k]) is dict and set(row[k])==ARM for k in ("mean_s","peak_gib","per_document_s")),
              "Incomplete AC block")
        keys = {f"{task}-{n}-{rep}" for task in ("dictionary","logbook") for rep in (1,2)}
        docs = row["per_document_s"]
        for arm in ARM:
            check(type(docs[arm]) is dict and set(docs[arm])==keys and
                  all(finite(t) and 0<t<summary["device_s"] for t in docs[arm].values()) and
                  same(row["mean_s"][arm],mean(docs[arm].values())) and
                  finite(row["peak_gib"][arm]) and 0<row["peak_gib"][arm]<12,"Invalid AC arm")
        old,now = row["mean_s"]["original"],row["mean_s"]["current"]
        check(type(row["paired_wins"]) is int and row["paired_wins"]==
              sum(docs["current"][k]<docs["original"][k] for k in keys)
              and same(row["saved_pct"],100*(1-now/old))
              and same(row["target30_s"],.70*old) and same(row["target60_s"],.40*old)
              and type(row["correct_fields_per_panel"]) is int and row["correct_fields_per_panel"]==
              data[BATTERY]["lengths"][key]["routes"]["current"]["fields_correct"],"Invalid AC arithmetic")
        prof = profile(data,n)
        proxy = data[EV+"square-01/verified.json"]["lengths"][key]["weighted_tops"]["square"]
        by_order = {}
        for first in ("original","current"):
            # Original first for dictionary-1 and logbook-2, reversed for the others.
            keys0 = [f"dictionary-{n}-1",f"logbook-{n}-2"]
            selected = keys0 if first=="original" else sorted(keys-set(keys0))
            by_order[first+"_first"] = 100*(1-sum(docs["current"][k] for k in selected)
                                            /sum(docs["original"][k] for k in selected))
        out[key] = dict(model(old,now,prof,proxy),paired_wins=row["paired_wins"],
                        observed_saving_by_order_pct=by_order,observed_peak_gib=row["peak_gib"],
                        fields_per_panel=row["correct_fields_per_panel"],
                        assumed_shares={k:prof["groups"][k]["share"] for k in ("projections","combined")},
                        proxy_tops=proxy)
    return dict(ac_plan=AC_PLAN,lengths=out,
                scope="Original and current waits are from the supplied AC replay. All stage estimates "
                      "transfer earlier AC dictionary shares, in inclusive then exclusive order. "
                      "The parent verifier owns sample, power, parity and cache checks.")


def report(repo=ROOT):
    data = evidence(repo)
    out = {}
    for n in WIDTHS:
        prof = profile(data,n)
        rate = data[EV+"square-01/verified.json"]["lengths"][str(n)]["weighted_tops"]["square"]
        out[str(n)] = dict(profile=prof,proxy_tops=rate,screens=screens(data,n),
                           baselines=controls(data,n,prof,rate))
    return dict(lengths=out,decision="Keep the measured packed and resident routes. No promotion.",
                scope="One AC dictionary profile per length. Bounds charge shared intervals to "
                      "selected then fixed work. Projected rates are modeled throughputs. "
                      "The repeated-input arithmetic proxy is not a hardware bound.")


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=ROOT)
    parser.add_argument("--ac",type=Path,help="Counterbalanced ProjectAC replay JSON")
    args = parser.parse_args()
    answer = fresh(args.ac,args.repo) if args.ac else report(args.repo)
    print(json.dumps(answer,indent=2,allow_nan=False))
