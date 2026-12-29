"""Read-only cold-start budget replay. No function in this file starts a model."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
LAUNCH = "efb6d19a49b7ee547f6b21a89e39219a2656c02d5441d4dd1684f0e456a738e1"
TIMED = "b94b2be873e89fd4c0e855db27679e0aaff5bc75be67b0ce9d2d56606f2ab584"
PLAN = "4807d7a5e5fdde634b44b98bc7e18cfc9f606ad1c7fdbfad8fe4fc6ac31ec440"
MIB = 1 << 20
ROW, CHAT, KV, PROCESS = 46080, 2560 * 46080, 2560 * MIB, 12 << 30


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def module(rel, pin):
    path = RESEARCH / rel
    require(path.resolve() == path and sha256(path.read_bytes()).hexdigest()==pin,
            "source changed " + rel)
    return runpy.run_path(str(path))


def observations():
    # setup reconstructs Evidence.h and verifies the original 20 entries. It
    # neither opens the model nor starts the rehearsal's inert children.
    launch = module("ProjectAdaptiveLaunch/launch.py",LAUNCH)
    data = launch["setup"]()
    estimate = data["c"]["v"]["memory"]["estimated_bytes"]
    rows = []
    for i, name in enumerate(data["plan"]["schedule"]):
        if name.startswith("audit-"):
            continue
        job = launch["prepare"](data,i)
        t = job["ticket"]
        p = data["profiles"][t["n"]]
        entry = data["entries"][name]
        record = entry["row"]
        sample = max(map(estimate,entry["samples"]))
        rss = record["peak_rss_bytes"]
        require(type(sample) is int and type(rss) is int and 0<rss<PROCESS and
                0<sample==math.ceil(record["peak_gib"]*(1<<30))<PROCESS and
                t["allocated"]==record["cache_allocated_bytes"] and t["plan"]==PLAN and
                t["allocated"]==(9728 if t["n"]==8192 else 33792)*ROW,
                "physical allocation or sample")
        rows.append(dict(index=i,name=name,ticket=launch["digest"](t),n=t["n"],arm=job["arm"],
                         prompt=t["prompt"],binary=record["binary_sha256"],build=job["spec"]["build"],
                         predictions=record["tokens_sha256"],exact=record["exact_answer"],
                         score=record["correct_positions"],sampled_bytes=sample,rss_bytes=rss,
                         allocated_bytes=t["allocated"],active_bytes=(t["n"]+63)*ROW,
                         samples=len(entry["samples"]),route_sample=p["originalPeakBytes"] if
                         job["arm"]=="original" else p["peakBytes"]))
    return rows


def render(rows):
    lines = ["// Generated from verified timed AC-02 tickets. No diagnostic slots.",
             "#pragma once",'#include "ColdAdmission.h"', "namespace osc::research::cold {",
             "struct Slot { unsigned slot, profile; bool current, logbook; Text ticket; Bytes peak, rss; };",
             "inline constexpr std::array<Slot,16> slots{{"]
    for r in rows:
        fields = [r["index"], int(r["n"]==32704), str(r["arm"]=="current").lower(),
                  str(r["name"].startswith("logbook-")).lower(), '"'+r["ticket"]+'"',
                  str(r["sampled_bytes"])+"ULL",str(r["rss_bytes"])+"ULL"]
        lines.append("    Slot{"+", ".join(map(str,fields))+"},")
    return ("\n".join(lines+["}};","} // namespace osc::research::cold"])+"\n").encode()


def review():
    rows = observations()
    header = HERE/"ColdSlots.h"
    require(header.resolve()==header and header.read_bytes()==render(rows),"stale native slot table")
    report = []
    for n in (8192,32704):
        for arm in ("original","current"):
            panel = [r for r in rows if (r["n"],r["arm"])==(n,arm)]
            require(len(panel)==4 and len({r["ticket"] for r in panel})==4,"incomplete observations")
            sample = max(r["sampled_bytes"] for r in panel)
            rss = max(r["rss_bytes"] for r in panel)
            v = panel[0]
            allocated = v["allocated_bytes"]
            require(all(r["route_sample"]==sample and r["allocated_bytes"]==allocated for r in panel),
                    "profile aggregation drift")
            floor = max(sample,rss,allocated)
            projected = floor+CHAT
            report.append(dict(n=n,build=v["build"],sampled_peak_bytes=sample,
                reported_peak_rss_bytes=rss,process_comparison_floor=floor,
                process_margin_at_most=PROCESS-1-floor,
                unexplained_if_full_kv_charged=floor-allocated,
                active_logical_bytes=v["active_bytes"],allocated_bytes=allocated,
                protected_kv_bytes=CHAT,kv_required_bytes=allocated+CHAT,
                kv_margin_bytes=KV-allocated-CHAT,
                host_floor_including_chat_kv=projected,
                example_host_margin_12gib_with_1gib_other=PROCESS-projected-(1<<30),
                timed_jobs=len(panel),samples=sum(r["samples"] for r in panel),
                correct_answers=sum(r["exact"] for r in panel)))
    return dict(schema=1,source="AC-02 fresh processes with warmed files",plan=PLAN,
                native_slots_sha256=sha256(render(rows)).hexdigest(),
                disposition="NotBounded",authorized=False,selected=None,live_qualified=False,
                unknowns=["model_residency_allowance","load_temporary","initialization","fixed_child",
                          "route_scratch","protected_chat_scratch","other_host_reservations","host_limit"],
                process_limit_exclusive=PROCESS,kv_limit=KV,profiles=report,observations=rows)


def timed_state(folder, pin, evidence):
    """Attach only a caller-pinned, fully replayed TimedState panel. Authority stays absent."""
    timed = module("ProjectTimedState/study.py",TIMED)
    folder = Path(folder).absolute()
    require(timed["sha"](pin) and timed["sha"](evidence),"external plan and evidence pins required")
    plan, files, summary = timed["review"](folder,pin)
    require(plan["ac"]==PLAN and summary["complete"] is True and summary["verified"]==8 and
            summary["failure"] is None and summary["evidence"]==evidence and
            summary["adaptive_authority"] is False and summary["release_qualified"] is False,
            "incomplete or substituted state study")
    parent = {x["name"]:x for x in review()["observations"]}
    rows = []
    for i, j in enumerate(plan["jobs"]):
        prev = parent[j["archive"]]
        require(j["route"]==prev["build"] and j["original_binary"]==prev["binary"] and
                j["binary"]!=prev["binary"] and j["prompt"]==prev["prompt"] and
                j["predictions"]==prev["predictions"] and j["allocated"]==prev["allocated_bytes"],
                "diagnostic linked to wrong route")
        key = f"{i:02}.json"
        event = timed["parse"](timed["bounded"](folder/key,files[key]))["event"]
        state = event["state"]
        floor = max(event[k] for k in ("resident","footprint","peak_rss"))
        floor = max(floor,event["process"]["sampled_peak_bytes"])
        rows.append(dict(archive=j["archive"],diagnostic_binary=j["binary"],slot=prev["index"],
                         peak_observation_bytes=floor,diagnostic_process_margin=PROCESS-1-floor,
                         setup_to_ready_ns=state["ready_ns"]-state["setup_ns"],
                         entry_to_turn_ns=state["turn_ns"],active_bytes=state["active_bytes"],
                         active_sha256=state["active_sha256"],score=event["correct_positions"],
                         exact=event["exact_answer"]))
    return dict(plan=pin,evidence=evidence,diagnostics_only=True,applies_to_ac_binary=False,
                adaptive_authority=False,rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timed",type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--evidence")
    args = parser.parse_args()
    result = review()
    values = (args.timed,args.pin,args.evidence)
    if any(v is not None for v in values):
        require(all(values),"supply all three timed-state arguments")
        result["timed_state"] = timed_state(*values)
    print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))
