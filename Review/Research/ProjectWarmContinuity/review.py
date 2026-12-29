"""Read-only joint checks of sealed G64 warm tails. Never an admission or release gate."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
DOCS = HERE.parents[1] / "docs/prefill/project-cycle2"
BANK = DOCS / "evidence"
# Catalog entry stamps are for index.json. Eligibility uses registry.json, a different file.
PINS = {
    "fit-8192-01": "2597e8a3a52160fc182ea9b647086432335caae323b477c40ce9d8debd620eb9",
    "fit-32704-01": "c32e4bef2b693c51b9d83b8e164b162bf763bec2ee00e37d2cf00490bfa86e2f",
    "rs-8192-01": "414689ee63c11365660b74be71358d6d29bf7daf47063797e62652d853c06f11",
    "rs-32704-01": "466ecade03213c2245287abb25bf04f7203c7e1b7b27103ca5597b42c45750d8",
    "c-screen-32704-01": "a2b954d21de9656d00bcdb38a4b188d308161f3f722478ce4c563706d5cd46d9",
    "unrelated-32704-01": "318b15b190ea3dc674669f20f43a6ce0dc2bf102603f7db11e523419778b9461",
    "w-screen-8192-02": "fc92438d120e6f797efa71448b9c757e73a1937ac2cc136d56b2ace3e9f21ff4",
    "w-screen-32704-01": "1a936ada18b679979e4ec05124d48eb53de98002878981c23eb67801c1c8a3ba",
}
EXCLUDED = {
    "c-screen-8192-01": "7e154e41a6648bfa58b85470cc6fdaabe3c0f4bb7f151b0b1979c338b99d31ed",
    "w-screen-8192-01": "832cbfc9bc9767cf8ba2f6dd767b389e6d0c65f7efeff5d4ea9fd409f634496c",
}
SCREENS = {8192: "w-screen-8192-02", 32704: "w-screen-32704-01"}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def pin(path, stamp):
    check(path.resolve() == path, "unexpected redirect")
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == stamp, "changed " + path.name)
    return raw


def source(module, stamp):
    path = HERE.parent / module / "review.py"
    pin(path, stamp)
    return runpy.run_path(str(path))


C = source("ProjectWarmCompletion", "bebdc84051dd40cbe61f440b09d41254e4b4db5d0374900d582c499edc02443a")
V = source("ProjectVisibleCallback", "463d47882bc0fb764679a3dc709d97fced781812e687e13eb0ed075fb0e36901")
W = C["W"]
E = W["E"]
Warm = E["Warm"]
same = W["same"]


def reference(name):
    folder = BANK / name
    index = json.loads(pin(folder / "index.json", PINS[name]))
    report = json.loads(pin(folder / "verified.json", index["report_sha256"]))
    meta = index["study"]
    check(meta["stopped"] is (name == "rs-32704-01") and meta["pin"] == report["pin"],
          "wrong public reference")
    return meta, report


def stopped_service(short, report):
    """Bind terminal 06 to the attempted stock command. Never borrow credit from a child."""
    name = "rs-32704-01"
    path = BANK/name
    idx = json.loads(pin(path/"index.json", PINS[name]))
    files = idx["files"]
    expected = {"plan.json","started","terminal.json","06.started"} | {
        f"{i:02}.{suffix}" for i in range(6) for suffix in ("started","json")}
    check(set(files) == expected and files["plan.json"] == report["pin"], "wrong stop inventory")
    blobs = {k:pin(path/"data"/k,v) for k,v in files.items()}
    plan = json.loads(blobs["plan.json"])
    same(plan["jobs"], ["fresh-a","fresh-b","fresh-edited-a","fresh-edited-b","fresh-chat","save",
                        "stock","fit","stock-edited","fit-edited"], "wrong loaded job")
    same(report["short"], {k:short[k] for k in ("pin","evidence")}, "wrong short service")
    same(report["fit"],short["fit"],"wrong fitted references")
    same(json.loads(blobs["06.started"]),dict(index=6,pin=report["pin"],previous=files["05.json"]),
         "wrong last attempted job")
    term = report["terminal"]
    same(json.loads(blobs["terminal.json"]),term,"lost failure")
    peak = term["failed_guard"]["sampled_peak_bytes"]
    check(idx["study"]["evidence"] == report["evidence"] == sha256(W["encode"](files)).hexdigest()
          and term["pin"] == report["pin"] and term["previous"] == files["06.started"]
          and term["verified"] == 6 and term["reason"] == "peak" and term["cleaned"] is True
          and peak == 12942002624 > C["LIMIT"] and report["size"] == 32704
          and [r["action"] for r in report["jobs"]] == plan["jobs"][:6]
          and sum(r["forced_ids"] for r in report["jobs"]) == report["forced_ids"] == 576
          and all(report[k] is False for k in ("complete","timing_eligible","release_qualified",
                                                 "chat_quality_assessed")), "wrong failure status")
    failures = [r["action"] for r in report["jobs"][:4] if
                any(not (j["stopped"] and j["exact"]) for j in r["scores"].values())]
    same(failures,report["agent_quality_failures"],"lost incorrect answers")
    return dict(name=name,reviewed_here=True,complete=False,credit=False,reason=term["reason"],
                verified=6,forced_ids=576,attempted=plan["jobs"][6],unstarted=plan["jobs"][7:],
                loaded_verified=0,sampled_peak_bytes=peak,over_limit_bytes=peak-C["LIMIT"],
                agent_quality_failures=failures,cleaned=True)


def predecessors():
    """Only already reviewed, fixed reports. No discovery and no cross-profile timing pool."""
    catalog = json.loads((DOCS / "catalog.json").read_bytes())["studies"]
    reports = {}
    for name, digest in PINS.items():
        m, report = reference(name)
        check(catalog[name]["stamp"] == digest and catalog[name]["registration"] == m["pin"]
              and catalog[name]["stopped"] is m["stopped"], "predecessor drift")
        reports[name] = report
    stopped = {}
    exclusions = json.loads((DOCS / "exclusions.json").read_bytes())
    for name, digest in EXCLUDED.items():
        node = exclusions[name]
        check(sha256(V["canonical"](node)).hexdigest() == digest and node["scored"] is False,
              "changed exclusion")
        stopped[name] = dict(completed=node["completed"], scored=False)

    c = reports["c-screen-32704-01"]
    groups = {}
    loaded = [r for r in c["runs"] if r["loaded"]]
    for role in ("agent_b", "unrelated"):
        group = [r for r in loaded if r["b"] == role]
        groups[role] = dict(attempts=len(group), deferred=sum(r["deferred"] for r in group),
                            used_shared=sum(r["tasks"][role]["reused"] == 30660 for r in group),
                            correct_a=sum(r["tasks"]["agent_a"]["score"]["exact"] for r in group),
                            all_three_exact=sum(r["exact"] == 3 for r in group))
    peak_i = max(range(len(c["runs"])), key=lambda i: c["runs"][i]["sampled_peak_bytes"])
    peak = c["runs"][peak_i]["sampled_peak_bytes"]
    u = reports["unrelated-32704-01"]
    orig = u["original"]["comparison"]
    on, off = [c["runs"][i] for i in orig["indices"]]
    check(u["parent"]["pin"] == c["pin"] and u["parent"]["index"] == PINS["c-screen-32704-01"]
          and on["finish_ns"]-off["finish_ns"] == orig["delta_ns"]
          and on["finish_ns"]/off["finish_ns"] == orig["finish_ratio"] > 1.10
          and u["original_failure_overturned"] is False and u["p95_eligible"] is False,
          "lost original unrelated regression")

    service = reports["rs-8192-01"]
    fitted = {}
    for row in service["fit"]:
        fit = reports[f"fit-{row['size']}-01"]
        same({k: fit[k] for k in row}, row, "compound input drift")
        check(fit["complete"] and not fit["timing_eligible"], "bad restore control")
        edit = fit["comparisons"]["edit_at"]
        fitted[str(row["size"])] = dict(forced_ids=fit["verified_predictions"],
            edit_at_restored=edit["restored_rows"], edit_at_allocated_saved=edit["allocated_bytes_saved"])
    check(service["complete"] and not service["chat_quality_assessed"] and not service["timing_eligible"],
          "unexpected service scope")
    screens = {}
    for n, name in SCREENS.items():
        s = reports[name]["summary"]
        check(s["complete"] and s["eligible"] and s["ordinary_delivered"] and
              s["use_one_for_generation"] and not s["paired_p95_established"], "wrong warm parent")
        screens[str(n)] = dict(processes=s["processes"], correct=s["all_correct"],
            attempts=s["matched_active_states"], eligible_for_tails=True, p95_established=False)
    return dict(excluded=stopped, warm_screens=screens, restore_fit=fitted,
        service_8192=dict(forced_ids=service["forced_ids"], jobs=len(service["jobs"]),
            max_accepted_kv_bytes={j["action"]: j["max_accepted_bytes"] for j in service["jobs"]
                                   if j["action"] in ("stock-edited", "fit-edited")},
            chat_scored=False, natural_completion_credit=False),
        service_32704=stopped_service(service,reports["rs-32704-01"]),
        combined_32704=dict(loaded=groups, sampled_peak_at=peak_i, sampled_peak_bytes=peak,
                            sampled_margin_bytes=C["LIMIT"]-peak, max_admission_bytes=c["summary"]["max_admission"]),
        unrelated_32704=dict(original_indices=orig["indices"], finish_ratio=orig["finish_ratio"],
            finish_delta_ns=orig["delta_ns"], chat_text_delta_ns=orig["chat_text_delta_ns"],
            repeat_ratios=[p["finish_ratio"] for p in u["comparison"]["pairs"]],
            denied_requirements_bytes=[r["denied_required_bytes"] for r in u["runs"]],
            correct_stops=u["correct_stops"], attempts=u["tasks"], correct_triplets=u["correct_triplets"],
            original_failure_overturned=False, p95_eligible=False),
        release_qualified=False)


def bind(plan, report, link):
    """Require the selected depth, exact control identities, selection and full timing result."""
    n = plan["n"]
    stage = plan["profile"]
    meta, control = reference(SCREENS[n])
    screen = json.loads(pin(BANK / SCREENS[n] / "data/plan.json", meta["pin"]))
    check(E["_match"](screen, control["summary"], plan, stage) == stage, "unselected arm")
    summary = report["summary"]
    same(Warm.outcome(report["runs"], plan), summary, "changed primary summary")
    expected = dict(schema=1, stage=stage, profile=stage, n=n, host=plan["host"], binary=plan["binary"],
        ring=plan["arms"][0], screen_pin=meta["pin"], screen_stamp=meta["evidence"],
        tail_pin=report["pin"], tail_stamp=link["tail_stamp"], registered_pairs=100,
        complete=True, target_met=summary["target_met"], prior_32k_a_miss=n == 32704,
        release_qualified=False, scheduled_ratio=summary["from_intended_arrival"]["ratio"],
        submitted_ratio=summary["from_submit"]["ratio"], missed_target_arrivals=summary["missed_target_arrivals"])
    check(W["L"]["H"]["receipt"](link["tail_stamp"]) and link["tail_stamp"] != meta["evidence"],
          "bad tail stamp")
    same(link, expected, "wrong eligibility link")


def continuity(n, e, row, marker):
    """Check per-branch transaction boundaries. Progress requires a non-stop *after* chat."""
    direct = e["mode"] == "alone"
    names = ("chat",) if direct else C["SLOTS"]
    final = {str(e[k]["slot"]): {t:e[k][t] for t in ("cache_sha256", "active_tokens")} for k in names}
    same(e["final"], final, "stale or extra branch")
    check(e["owner_denied"] is True and e["chat"]["reused"] == 0 and
          marker["preload"]["retained_bytes"] == marker["preload"]["reused"] == 0,
          "scope or private reuse")
    same({k:marker["preload"][k] for k in ("prompt_sha256","cache_sha256","ids","active_tokens")},
         {k:e["chat"][k] for k in ("prompt_sha256","cache_sha256","ids","active_tokens")},
         "standalone preload changed")
    retained = (512 if direct else 11776 if n == 8192 else 36352)*46080
    check(retained == row["retention_bytes"] == max((e[x] for x in names),
          key=lambda t:t["return_ns"])["allocated_bytes"], "changed retained storage")
    maximum = 0
    for name in names:
        job = e[name]
        budget = job["admission"]
        required = budget["peak"] + (0 if name == "chat" else 2560*46080)
        check(required == budget["required"] <= C["CAP"] and budget["reserve"] == 2560*46080
              and budget["peak"] == budget["held"] + budget["extra"]
              and 0 <= budget["paused"] <= budget["held"], "KV overlap")
        maximum = max(maximum, required)
    if direct:
        return dict(max_required_bytes=maximum)
    a,b,t = (e[x] for x in C["SLOTS"])
    cap = 6144 if n == 8192 else 30660
    check(a["reused"] == 0 and b["reused"] == cap and a["enqueued_ns"] <= b["enqueued_ns"]
          <= a["begin_ns"] and a["return_ns"] <= b["begin_ns"] <= b["first_ns"]
          and b["return_ns"] <= e["end_ns"], "invalid serial handoff")
    nested = e["route"] == "agent_a" and e["disposition"] == "served"
    decode = e["mode"] == "decode"
    ready = nested and (a["native_resume_ns"] is not None if decode else t["begin_ns"] < a["first_ns"])
    check(ready is row["on_time_service"], "changed interruption")
    result = dict(max_required_bytes=maximum, in_window=ready,
                  b_natural=b["ids"][-1] in C["STOPS"], a_natural=a["ids"][-1] in C["STOPS"],
                  post_chat_nonstop=0, resumed_ns=None)
    if not ready:
        return result
    check(t["return_ns"] <= a["resume_ns"] and t["admission"]["paused"] == a["admission"]["peak"],
          "paused owner not charged")
    k = a["drained_ordinal"] if decode else 0
    times = a["token_times_ns"]
    calls = a["callback_times_ns"]
    if decode:
        check(0 < int(e["value"]) <= k < len(times) and calls[k-1] <= a["drained_ns"] <= t["begin_ns"]
              and a["resume_ns"] <= a["native_resume_ns"] <= times[k], "unsettled decode")
    check(a["resume_ns"] <= times[k] and t["return_ns"] <= calls[k], "prediction crossed chat")
    remaining = sum(token not in C["STOPS"] for token in a["ids"][k:])
    if remaining:
        result.update(post_chat_nonstop=remaining, resumed_ns=calls[k]-t["return_ns"])
    return result


def queue_test(idle, busy, queues):
    """Diagnostic holding service, sender and the matched idle arm fixed, in integer ns."""
    check(len(idle) == len(busy) == len(queues) == 100 and all(
        type(x) is int and type(y) is int and type(q) is int and x>0 and y>q>=0
        for x,y,q in zip(idle,busy,queues)), "invalid paired clocks")
    floor = [y-q for y,q in zip(busy,queues)]
    idle95 = W["rank95"](idle)
    cutoff = 11*idle95//10
    def classify(values):
        misses = sum(d>cutoff for d in values)
        return dict(p95_ns=W["rank95"](values), above_cutoff=misses,
                    excess_count=max(0,misses-5))
    return dict(idle_p95_ns=idle95, cutoff_ns=cutoff, measured=classify(busy),
                zero_queue_only=classify(floor),
                within_own_idle=sum(10*y <= 11*x for x,y in zip(idle,busy)),
                still_late_with_zero_queue=sum(10*y > 11*x for x,y in zip(idle,floor)))


def review(plan, report, records, link):
    """After linked replay only. The caller supplies the ordered envelopes from that same seal."""
    bind(plan,report,link)
    checked = C["review"](plan,report,records)
    visible = V["review"](plan,report,records)
    runs = report["runs"]
    results = [continuity(plan["n"], rec["events"][0], row, rec["marker"])
               for row,rec in zip(runs,records,strict=True)]
    trusted = visible["latency_usable"] and checked["resources_ok"]
    diagnostics, joint = {}, Counter()
    lags = []
    for j in range(100):
        i,k = 2*j+j%2, 2*j+1-j%2
        x,y,r = runs[i],runs[k],results[k]
        check(x["mode"] == "alone" and y["mode"] != "alone", "unpaired order")
        progress = r["in_window"] and r["post_chat_nonstop"]>0 and r["a_natural"] and r["b_natural"]
        jobs = records[k]["events"][0]
        correct = all(y["task_exact"][name] and jobs[name]["ids"][-1] in C["STOPS"] for name in C["SLOTS"])
        joint.update(dict(in_window=r["in_window"], post_chat_progress=progress,
                          stopped_and_correct=correct, progress_and_correct=progress and correct))
        if r["resumed_ns"] is not None:
            lags.append(r["resumed_ns"])
        if trusted:
            timely = all(10*y[key] <= 11*x[key] for key in ("intended_ns","submit_ns"))
            joint.update(dict(both_clocks_within_own_idle=timely, timely_progress=timely and progress,
                              timely_progress_correct=timely and progress and correct))
    if trusted:
        idle, busy = ([r for r in runs if (r["mode"] == "alone") == flag] for flag in (True,False))
        for label,key,comparison in (("scheduled","intended_ns","from_intended_arrival"),
                                     ("submitted","submit_ns","from_submit")):
            # Consecutive pairs alternate which member goes first. Filtering leaves both in pair order.
            d = queue_test([x[key] for x in idle], [y[key] for y in busy], [y["queue_ns"] for y in busy])
            registered = report["summary"][comparison]
            check(registered["agents"]["p95_ms"] == d["measured"]["p95_ns"]/1e6
                  and registered["reference"]["p95_ms"] == d["idle_p95_ns"]/1e6, "wrong p95")
            diagnostics[label] = d
    return dict(schema=1,pin=report["pin"],stamp=link["tail_stamp"],n=plan["n"],profile=plan["profile"],
        target_met=link["target_met"], paired_count=100, joint=dict(joint),
        nonterminal_resume_max_ns=max(lags) if trusted and lags else None,
        isolation=dict(owner_denials=len(records), fresh_active_checks=400,
                       negative_controls_only=True, physical_release_proven=False),
        kv_max_required_bytes=max(x["max_required_bytes"] for x in results),
        kv_final_allocated_bytes=max(row["retention_bytes"] for row in runs),
        sampled_peak_bytes=max(r["sampled_peak_bytes"] for r in runs),
        lifetime_peak_rss_bytes=max(r["lifetime_rss_bytes"] for r in runs),
        lifetime_peak_footprint_bytes=max(r["lifetime_footprint_bytes"] for r in runs),
        resources_ok=checked["resources_ok"], visibility_valid=visible["visibility_valid"],
        latency_usable=trusted, conditional_diagnostics=diagnostics if trusted else None,
        paired_target_with_all_correct_progress=trusted and link["target_met"] and joint["progress_and_correct"]==100,
        background_slowdown_established=False, release_qualified=False)


def replay(n,stage,tail,tokenizer,tail_pin,tail_stamp):
    """Read only an externally sealed, complete tail and its fixed public parent."""
    name = SCREENS[n]
    meta,_ = reference(name)
    tail = Path(tail).absolute()
    authority = W["review"](BANK/name/"data",tail,tokenizer=tokenizer,stage=stage,screen_pin=meta["pin"],
                            screen_stamp=meta["evidence"],tail_pin=tail_pin,tail_stamp=tail_stamp)
    registry = json.loads(pin(tail/"registry.json",tail_stamp))
    read = lambda k: json.loads(pin(tail/k, registry["files"][k]))
    return review(json.loads(pin(tail/"plan.json",tail_pin)),json.loads(pin(
        tail/"verified.json",registry["report_sha256"])),[read(f"{i:02}.json") for i in range(200)],
        authority["eligibility"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="action",required=True)
    cmds.add_parser("predecessors")
    cli = cmds.add_parser("replay")
    cli.add_argument("n",type=int,choices=SCREENS)
    cli.add_argument("stage",choices=("prompt","generation"))
    cli.add_argument("tail",type=Path)
    cli.add_argument("--tokenizer",type=Path,required=True)
    cli.add_argument("--tail-pin",required=True)
    cli.add_argument("--tail-stamp",required=True)
    args = vars(p.parse_args())
    result = predecessors() if args.pop("action") == "predecessors" else replay(**args)
    print(json.dumps(result,sort_keys=True,allow_nan=False))


if __name__ == "__main__":
    main()
