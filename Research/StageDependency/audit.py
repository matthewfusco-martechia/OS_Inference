"""Verify the negative control and enforce that this record has no success path."""
from pathlib import Path
import json
import runpy

D = Path(__file__).resolve().parent
A = runpy.run_path(str(D.parent / "ActivationPeer/audit.py"))
P = A["P"]
need, same, whole = P["need"], A["same"], P["whole"]
DATA = "c429f34ef877a4e6a8105f4920e76cf590509b1d49a8952877ae7e626b6c1276"
BUILD = "d6a20cf98c6c320e84249b6ba2f160b8135806f15e0c339d8d22b82d90bf4ebb"
SOURCE = "f60020af0b2ac342bd1ed6993d02dd5019c129c8a36ec0b33d5a0025195db753"
RELAY = "a10a65837d597eba6c7f46b2d20574339645e653565c8c7ee054d28416ccb6d8"


def evidence():
    prior = A["evidence"]()
    need(A["audit"](*prior)["decision"] == "activation_fixture_only", "activation")
    return P["load"](D / "observed.json", DATA), prior[1]["native"]


def strict_edge(before, after):
    for pair in (before, after):
        need(type(pair) is list and len(pair) == 2
             and all(whole(x, 0, 2**64 - 2) for x in pair)
             and pair[0] < pair[1], "clock")
    need(before[1] <= after[0], "dependency 0->1")


def audit(d, control):
    need(same(d["schema"], 1) and d["device"] == "M5 Pro 48 GiB" and d["power"] == "AC"
         and d["order"] == ["control", "relay", "relay", "control"]
         and d["decision"] == "hold_stage_dependency"
         and d["prerequisite"] == "activation_fixture_only", "scope")
    need(same(d["claims"], dict.fromkeys(("throughput", "overlap_gain", "ordering_bug",
         "whole_request", "quality", "advance"), False)), "claims")
    b = d["setup"]
    P["admission"](b)
    need(same([b["commands"], b["guards"], b["exits"]], [3, 17, [0, 0, 0]])
         and b["source"] == SOURCE and b["program"] == BUILD and b["candidate"] == RELAY
         and b["bridge"] == control["libraries"][2], "build")
    need(same(d["before_registration"], dict(phase="before_registration",
         swap_delta=[1, 0], registration_exit=1, rejection_audit=0,
         ticket=False, submission=False, supervisor=None, child=None,
         arithmetic=None, timing=False)), "pre-registration")
    t = d["trial"]
    need(same(t["quiet_restart_delta"], [4, 0])
         and same(t["quiet_elapsed_ns"], 300023738958), "independent quiet window")
    P["admission"](dict(cpu=t["cpu"], gpu=t["gpu"],
                        swaps_delta=t["swaps_delta_through_last_check"]))
    need(t["full_swap_coverage"] is False, "unfinished sweep")
    a, m = t["sample_age_ns"], t["observed_bytes"]
    need(len(a) == len(m) == 12 and all(whole(x, 1, 19_999_999_999) for x in a)
         and all(0 < y - x <= 1_500_000_000 for x, y in zip([0] + a, a))
         and all(whole(x, 1, (12 << 30) - 1) for x in m)
         and same(max(m), t["partial_peak_bytes"]) and max(m) == 2707605880, "samples")
    need(t["events"] == ["R", "startup", "G"] + ["poll"] * 11 + ["D"], "no final release")
    need(t["parameter_digest"] == control["parameters"] and t["output_digest"] == control["outputs"]
         and same(t["quarantined_bytes"], 10924) and same(t["observed_rows"], 4), "wire")
    need(t["first_path"] == "control" and t["first_dependency"] == ["pre_norm", "q"]
         and t["reason"] == "dependency 0->1", "first failure")
    need(same(t["relative_device_ticks"], [[0, 415000], [413750, 13836583]]), "observed intervals")
    before, after = t["relative_device_ticks"]
    try:
        strict_edge(before, after)
    except ValueError as error:
        need(str(error) == t["reason"], "unrelated veto")
    else:
        raise ValueError("rejected control was accepted")
    overlap = min(before[1], after[1]) - max(before[0], after[0])
    need(overlap == 1250 and same(t["reported_overlap_ticks"], overlap), "intersection")
    need(same([t[k] for k in ("wrapper", "supervisor", "child", "contained", "cleanup_errno",
                               "empty_snapshots", "later_empty", "acceptance_exit",
                               "rejection_audit", "arithmetic", "timing")],
              [1, 1, 2, False, 1, 2, True, None, 0, None, False]), "rejection status")
    return dict(decision=d["decision"], first_intersection_ticks=overlap,
                partial_peak_bytes=max(m), arithmetic=None, timing=False,
                contained=False, advancement=False)


if __name__ == "__main__":
    print(json.dumps(audit(*evidence()), sort_keys=True))
