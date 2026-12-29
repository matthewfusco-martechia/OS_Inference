"""Offline rendering of a replayed MatrixPlan bundle or terminal attempt."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DRIVER = "fddb4c1d56f8e459df027024c1a7c390a01e0424c68ba74e2ef65356838b25cd"
STAGE = "522ed978ec042b61a602fe6a388ba5ce7088fde9d4d9e71e368ea4604256be86"
AC = "5949a3f609fa9a44cdb68d84d50999c2856ae08508865abe5427e71c825ed246"
BUDGET = "ac50c254858cb3977606c283499f0cf800a282ba0274822f2426bd4260454d0f"
driver = HERE/"probe.py"
if driver.resolve()!=driver or sha256(driver.read_bytes()).hexdigest()!=DRIVER:
    raise ValueError("Unrecognized pilot")
P = runpy.run_path(str(driver))
check = P["check"]
check(P["digest"](P["encode"](P["manifest"]()))==STAGE,"Stage drift")


def replay(out, pin, evidence):
    """Reauthenticate raw bytes first. No inferred time on a stopped attempt."""
    check(P["base"]["is_hash"](evidence),"An independent evidence digest is required")
    out = Path(out)
    measured = (out/"records/clock.json").exists()
    receipt = P["replay" if measured else "stopped"](out,pin,evidence)
    result = dict(registration=pin,evidence_sha256=evidence,stage=STAGE,complete=measured,
                  disposition="stop",lengths={},ttft_measured=False,reader_test_authorized=False,
                  eligible_for_release=False)
    if not measured:
        return dict(result,physical_lines=receipt["physical_lines"],prefix=receipt["prefix"],
                    scope="Stopped attempt. Partial rows withheld from all timing estimates.")
    ac = P["parse"](P["read"](ROOT/"docs/prefill/project-cycle2/evidence/ac-02/verified.json",AC))
    P["read"](HERE.parent/"ProjectFreshArchitecture/panels.py",BUDGET)
    # This pinned helper uses the Amdahl interval union and the two
    # frozen profile traces. It independently checks the AC and trace pins.
    costs = P["rolling"]["prior"]["budget"]["report"]()["lengths"]
    check(receipt["all_exact"] and receipt["fp32_products"]==84
          and receipt["checked_bf16_outputs"]==1200,"Incomplete operator checks")
    for n,row in receipt["lengths"].items():
        observed = row["all_roles"]
        baseline = ac["lengths"][n]
        current,original = (baseline["mean_s"][k] for k in ("current","original"))
        cost = costs[n]
        check(cost["current_s"]==current and
              (baseline["target30_s"],baseline["target60_s"])==(.7*original,.4*original),"AC drift")
        a,b = observed["twice_median_sum_ns"]
        # Three layers, twice the median at each, with full:tail multiplicity.
        ops = receipt["projected_work"][n]["useful_ops"]//39
        sensitivity = {}
        for scope,component in cost["all_projections"]["cases"].items():
            seconds = component["transferred_s"]
            check(0 < seconds < current,"Invalid profile share")
            delta = seconds*(a-b)/a
            wait = current-delta
            sensitivity[scope] = dict(projection_s=seconds,delta_saved_s=delta,
                wait_if_ratio_transfers_s=wait,change_saved_vs_current_pct=100*delta/current,
                gap_to_30_s=wait-baseline["target30_s"],gap_to_60_s=wait-baseline["target60_s"])
        check(abs(sensitivity["exclusive"]["change_saved_vs_current_pct"]-row["proxy_saved_pct"])<1e-9,
              "Attribution drift")
        result["lengths"][n] = dict(ac_original_s=original,ac_current_s=current,
            primary_minimum_bps=row["minimum_bps"],screen_pass=row["screen_pass"],
            measured_bundles=observed,ffn_exploratory_saved_pct=row["ffn_only"]["saved_pct"],
            useful_bundle_tops=dict(control=6*ops/(1000*a),candidate=6*ops/(1000*b)),
            conditional_sensitivity=sensitivity)
    if receipt["review_only_if_both_pass"]:
        result["disposition"] = "review_only"
    return dict(result,ac_plan=ac["plan"],ac_receipt_sha256=AC,prefixes=receipt["prefixes"],
                operator_checks=dict(fp32=receipt["fp32_products"],bf16=receipt["checked_bf16_outputs"]),
                scope="Warm real-weight bundles on synthetic activations. Throughput includes activation "
                      "and synchronized host costs. Estimated deltas transfer one ratio to prior dictionary "
                      "profile shares of AC-02 current means. Positive gap is seconds still needed against "
                      "the original target. Shared command time is assigned once per scenario. No new "
                      "request time, memory bound, active state, quality or release result.")


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--pin",required=True)
    parser.add_argument("--evidence",required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.out,args.pin,args.evidence),allow_nan=False,indent=2))
