"""Explain a sealed warm tail result without changing the preregistered decision."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import mean, median
import sys


HERE = Path(__file__).resolve().parent
LINK = HERE.parent / "ProjectWarmEligibility/check.py"
if LINK.resolve() != LINK or sha256(LINK.read_bytes()).hexdigest() != \
        "b7ff08a137db4e266843b83c931833df7fdd66f4ffe9d9f3a9cf338a07617a64":
    raise ValueError("eligibility verifier drift")
E = runpy.run_path(str(LINK))
L, check, read, encode = (E[k] for k in ("L", "check", "read", "encode"))
PARTS = ("submission", "queue", "service")
WAITS = ("intended", "submitted")
SLOTS = ("agent_a", "agent_b", "chat")


def same(actual, expected, error):
    check(encode(actual) == encode(expected), error)


def rank95(series):
    return sorted(series)[(95 * len(series) + 99) // 100 - 1]


def stats(ns):
    return dict(n=len(ns), mean_ms=mean(ns)/1e6, median_ms=median(ns)/1e6,
                p95_ms=rank95(ns)/1e6, min_ms=min(ns)/1e6, max_ms=max(ns)/1e6)


def clocks(event, row, index, plan):
    # Raw submit_ns is an instant. Verified submit_ns is a duration.
    chat = event["chat"]
    command = plan["commands"][index]
    _, label, mode, value = command
    direct = mode == "alone"
    start, end = event["clock_ns"], event["end_ns"]
    submit, received = event["submit_ns"], event["received_ns"]
    due = submit if direct else event["due_ns" if mode == "deadline" else "signal_ns"]
    begin, first, callback, visible = (chat[k] for k in (
        "begin_ns", "first_ns", "first_callback_ns", "visible_ns"))
    times = [start, due, submit, received, chat["received_ns"], begin, first, callback,
             visible, chat["callback_times_ns"][-1], chat["return_ns"], end]
    check(all(type(t) is int and t > 0 for t in times) and times == sorted(times), "chat chronology")
    check(chat["enqueued_ns"] == submit and visible > submit, "lost original enqueue")
    if mode == "deadline":
        check(due == event["opened_ns"] + int(value)*1_000_000, "deadline origin")
    if mode == "decode":
        check(event["due_ns"] is None and event["trigger"] == "token" and
              event["agent_a"]["callback_times_ns"][int(value)-1] <= due, "signal origin")
    jobs = ("chat",) if direct else SLOTS
    exact = {key: plan["scores"]["chat_short" if key == "chat" else key]["exact"] for key in jobs}
    tokens = {k: len(event[k]["ids"]) for k in jobs}
    same([event["run"], event["mode"], event["value"]], [label, mode, int(value)], "raw registration")
    expected = dict(command=command, mode=mode, value=int(value), n=plan["n"], arm=plan["arms"][index],
                    route=event["route"], disposition=event["disposition"], trigger=event["trigger"],
                    queued_at_ns=submit, visible_at_ns=visible, submit_ns=visible-submit,
                    intended_ns=visible-due, overshoot_ns=submit-due, queue_ns=begin-submit,
                    first_delivery_ns=first-submit, first_callback_ns=callback-submit,
                    finish_ns=max(event[k]["last_ns"] for k in jobs)-start, service_ns=end-start,
                    background_ns=None if direct else event["agent_b"]["return_ns"]-start,
                    task_exact=exact, ticket_correct=exact["chat"], exact=sum(exact.values()),
                    jobs=len(jobs), tokens=sum(tokens.values()))
    same({k: row[k] for k in expected}, expected, "raw clocks, scores or registration differ from replay")
    parts = dict(submission=submit-due, queue=begin-submit, service=visible-begin,
                 intended=visible-due, submitted=visible-submit,
                 to_inbox=received-submit, inbox_to_start=begin-received,
                 to_first_id=first-begin, id_to_callback=callback-first, callback_to_visible=visible-callback)
    drain = None
    if event["route"] in SLOTS[:2]:
        agent = event[event["route"]]
        if agent["requested_ordinal"] is not None:
            detected, drained = agent["requested_ns"], agent["drained_ns"]
            check(received <= detected <= drained <= begin, "drain outside queue")
            drain = dict(inbox_to_detection=detected-received, detection_to_drained=drained-detected,
                         drained_to_start=begin-drained)
    work = {}
    for k in jobs:
        j = event[k]
        work[k] = dict(exact=exact[k], ids=tokens[k], stop=int(j["ids"][-1] in plan["stops"]),
                       to_visible=j["visible_ns"]-j["enqueued_ns"],
                       to_return=j["return_ns"]-j["enqueued_ns"])
    return dict(index=index, phase=row["phase"], route=row["route"], on_time=row["on_time_service"],
                value=int(value), ns=parts, work=work, elapsed=end-start, drain=drain)


def compare(pairs, wait):
    # Keep matched differences separate from the difference between order statistics.
    idle = [p["idle"]["ns"][wait] for p in pairs]
    busy = [p["busy"]["ns"][wait] for p in pairs]
    a, b = rank95(idle)/1e6, rank95(busy)/1e6
    return dict(reference_ms=a, agents_ms=b, ratio=b/a, delta_ms=b-a)


def parts(pairs):
    out = {}
    for k in PARTS + WAITS:
        idle = [p["idle"]["ns"][k] for p in pairs]
        busy = [p["busy"]["ns"][k] for p in pairs]
        delta = [y-x for x, y in zip(idle, busy, strict=True)]
        out[k] = dict(idle=stats(idle), busy=stats(busy), paired_delta=stats(delta),
                      busy_slower=sum(d > 0 for d in delta))
    return out


def leader(values):
    if sum(values.values()) <= 0:
        return "no_excess"
    winners = [k for k in values if values[k] == max(values.values())]
    return winners[0] if len(winners) == 1 else "tie"


def tail(pairs, wait):
    components = PARTS if wait == "intended" else PARTS[1:]
    ranked = sorted(pairs, key=lambda p: (p["busy"]["ns"][wait], p["pair"]))
    threshold = rank95([p["busy"]["ns"][wait] for p in pairs])
    # Show the six rank positions, including rank 95. Count all cutoff ties.
    top = []
    absolute, excess = Counter(), Counter()
    for rank, p in enumerate(ranked, 1):
        busy, idle = p["busy"], p["idle"]
        if busy["ns"][wait] < threshold:
            continue
        cost = {k: busy["ns"][k] for k in components}
        delta = {k: cost[k]-idle["ns"][k] for k in components}
        check(sum(cost.values()) == busy["ns"][wait] and
              sum(delta.values()) == busy["ns"][wait]-idle["ns"][wait], "nonadditive latency")
        absolute[leader(cost)] += 1
        excess[leader(delta)] += 1
        if rank >= 95:
            top.append(dict(rank=rank, pair=p["pair"], order=p["order"], trigger_value=busy["value"],
                            route=busy["route"], phase=busy["phase"], on_time=busy["on_time"],
                            busy_index=busy["index"], idle_index=idle["index"],
                            busy_ms=busy["ns"][wait]/1e6, matched_idle_ms=idle["ns"][wait]/1e6,
                            cost_ms={k: v/1e6 for k, v in cost.items()},
                            delta_ms={k: v/1e6 for k, v in delta.items()},
                            largest=leader(cost), largest_excess=leader(delta)))
    return dict(at_or_above_p95=sum(absolute.values()), largest=dict(absolute),
                largest_excess=dict(excess), ranks_95_to_100=top)


def work(panel):
    # Use the same wall-clock denominator for all loaded roles. Summing
    # overlapping job intervals would double charge foreground service.
    total = sum(x["elapsed"] for x in panel)
    roles = {}
    for key in panel[0]["work"]:
        jobs = [x["work"][key] for x in panel]
        correct = sum(j["exact"] for j in jobs)
        ids = sum(j["ids"] for j in jobs)
        roles[key] = dict(jobs=len(jobs), exact=correct, delivered_ids=ids,
                          ids_excluding_terminal_stop=ids-sum(j["stop"] for j in jobs),
                          exact_per_panel_minute=correct*60e9/total,
                          enqueue_to_visible=stats([j["to_visible"] for j in jobs]),
                          enqueue_to_return=stats([j["to_return"] for j in jobs]))
    agents = [v for k, v in roles.items() if k != "chat"]
    a = sum(v["exact"] for v in agents)
    return dict(panel_seconds=total/1e9, roles=roles, agents_exact=a,
                agent_jobs=sum(v["jobs"] for v in agents), agents_exact_per_panel_minute=a*60e9/total,
                all_jobs_exact_panels=sum(all(j["exact"] for j in x["work"].values()) for x in panel))


def subgroup(pairs):
    return dict(n=len(pairs), mean_trigger_value=mean(p["busy"]["value"] for p in pairs),
                p95={k: compare(pairs, k) for k in WAITS},
                mean_delta_ms={k: mean(p["busy"]["ns"][k]-p["idle"]["ns"][k]
                                       for p in pairs)/1e6 for k in PARTS+WAITS})


def delete_block(pairs, wait):
    ratios = [compare(pairs[:i]+pairs[i+10:], wait)["ratio"] for i in range(0, 100, 10)]
    return [min(ratios), max(ratios)]


def reconcile(link, pairs, totals, panel):
    check(len(pairs) == totals["standalone"] == totals["loaded"] == 100 and
          totals["paired_p95_established"] is True, "incomplete panel")
    for wait, report, key in [("intended", "from_intended_arrival", "scheduled_ratio"),
                              ("submitted", "from_submit", "submitted_ratio")]:
        registered = totals[report]
        for order in (None, "alone_first", "agents_first"):
            subset = [p for p in pairs if not order or p["order"] == order]
            found = compare(subset, wait)
            official = registered[order] if order else registered
            same(found, dict(reference_ms=official["reference"]["p95_ms"],
                             agents_ms=official["agents"]["p95_ms"], ratio=official["ratio"],
                             delta_ms=official["delta_ms"]), "nearest-rank or ordering disagreement")
        same(link[key], registered["ratio"], "linked p95 drift")
        same(delete_block(pairs, wait), registered["delete_ten_range"], "block deletion drift")
    missed = sum(not p["busy"]["on_time"] for p in pairs)
    check(missed == totals["missed_target_arrivals"] == link["missed_target_arrivals"], "missed arrivals")
    expected = totals["observations_complete"] and not missed and max(
        link["scheduled_ratio"], link["submitted_ratio"]) <= 1.10
    check(link["target_met"] is totals["target_met"] is expected, "target drift")
    roles = panel["roles"]
    exact = sum(x["exact"] for x in roles.values())
    tokens = sum(x["delivered_ids"] for x in roles.values())
    elapsed = sum(p["busy"]["elapsed"] for p in pairs)
    check(exact == totals["exact_loaded_all"] and roles["chat"]["exact"] == totals["exact_loaded_chat"]
          and tokens*1e9/elapsed == totals["aggregate_generated_per_s"]
          and exact*60e9/elapsed == totals["correct_per_minute"], "incorrect score denominator")


def _review(study, screen, tail_dir, *, include_pairs=False, **keys):
    for directory, name, length in ((screen, "screen", 16), (tail_dir, "tail", 200)):
        stamp = keys[name + "_stamp"]
        check(L["H"]["receipt"](stamp), "missing " + name + " stamp")
        seal = study.parse(read(directory, "registry.json", stamp))
        check(seal["pin"] == keys[name + "_pin"] and
              set(seal["files"]) == {f"{i:02}.json" for i in range(length)} and
              {p.name for p in directory.iterdir()} ==
              set(seal["files"]) | {"plan.json", "registry.json", "verified.json"}, "unsealed study")
    link = E["_verify"](study, "replay", screen, tail_dir, **keys)
    check(link["complete"] and link["registered_pairs"] == 100, "incomplete link")
    plan = study.load(tail_dir, link["tail_pin"])
    registry = study.parse(read(tail_dir, "registry.json", link["tail_stamp"]))
    report = study.parse(read(tail_dir, "verified.json", registry["report_sha256"]))
    check(len(report["runs"]) == len(plan["commands"]) == len(registry["files"]) == 200, "missing rows")
    pairs = []
    for pair in range(100):
        p = dict(pair=pair, order="alone_first" if pair%2 == 0 else "agents_first")
        for index in (2*pair, 2*pair+1):
            name = f"{index:02}.json"
            item = study.parse(read(tail_dir, name, registry["files"][name]))
            row = report["runs"][index]
            check(item["index"] == index and (row["mode"] == "alone") == (index%4 in (0, 3)), "pair order")
            p["idle" if row["mode"] == "alone" else "busy"] = clocks(
                item["events"][0], row, index, plan)
        pairs.append(p)
    idle, busy = ([p[arm] for p in pairs] for arm in ("idle", "busy"))
    jobs = dict(idle=work(idle), busy=work(busy))
    reconcile(link, pairs, report["summary"], jobs["busy"])
    drains = [p["drain"] for p in busy if p["drain"] is not None]
    output = dict(schema=1, eligibility=link, target_met=link["target_met"],
                  p95={k: compare(pairs, k) for k in WAITS}, paired_components_ms=parts(pairs),
                  delete_ten_ratio_range={k: delete_block(pairs, k) for k in WAITS},
                  by_order={order: subgroup([p for p in pairs if p["order"] == order])
                            for order in ("alone_first", "agents_first")},
                  tail={k: tail(pairs, k) for k in WAITS}, work=jobs,
                  busy_detail={k: stats([x["ns"][k] for x in busy])
                               for k in ("to_inbox", "inbox_to_start", "to_first_id",
                                         "id_to_callback", "callback_to_visible")},
                  detected_requests=len(drains), request_detail={
                      k: stats([d[k] for d in drains]) for k in (drains[0] if drains else {})})
    if link["stage"] == "generation":
        output["by_signal_ordinal"] = {str(v): subgroup([p for p in pairs if p["busy"]["value"] == v])
                                       for v in (8, 16)}
    if include_pairs:
        output["pairs"] = pairs
    return output


def review(screen, tail, *, tokenizer, stage, screen_pin, screen_stamp, tail_pin, tail_stamp,
           include_pairs=False):
    """Replay the linked sealed evidence, then return an analysis of the same bound bytes."""
    study = L["Study"](L["S"]["context"](L["ROOT"], Path(tokenizer)), E["Warm"])
    return _review(study, Path(screen), Path(tail), stage=stage, screen_pin=screen_pin,
                   screen_stamp=screen_stamp, tail_pin=tail_pin, tail_stamp=tail_stamp,
                   include_pairs=include_pairs)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument("tail", type=Path)
    parser.add_argument("--stage", required=True, choices=E["STAGES"])
    parser.add_argument("--tokenizer", required=True, type=Path)
    for flag in ("screen-pin", "screen-stamp", "tail-pin", "tail-stamp"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--include-pairs", action="store_true")
    try:
        result = review(**vars(parser.parse_args()))
    except (ValueError, OSError, KeyError, TypeError, IndexError) as error:
        parser.error(str(error))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["target_met"] else 1


if __name__ == "__main__":
    sys.exit(main())
