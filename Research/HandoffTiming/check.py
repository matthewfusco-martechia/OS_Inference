"""Four matched K32 service windows. Offline replay only, no tail decision or dispatch."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parents[2]
REVIEW = ROOT / "Review"
QUEUE_LIMIT_NS = 20_000_000
TRIGGERS = (8, 16, 16, 8)
LIMIT = 12 << 30


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(path, pin):
    require(path.resolve() == path and sha256(path.read_bytes()).hexdigest() == pin,
            "changed replay dependency")
    return runpy.run_path(str(path))


I = load(ROOT / "Research/ReceiverInputs/check.py",
         "39e8685547f75677be77e7100e11a7be36a5826d1d96c2862424d6ddd242c1c4")
H = load(REVIEW / "Research/ProjectLongHandoff/study.py",
         "9a526925826d56635b3e655034a8536ce83d76266e1fbf9c1f0be63e463a43c2")
encode, digest, read = I["encode"], I["digest"], I["read"]


def sealed(triple, count, study):
    root, pin, stamp = triple
    require(I["pin"](pin) and I["pin"](stamp), "missing independent pins")
    root = I["physical"](root)
    # Require an externally authenticated registry before inspecting any runs.
    index = json.loads(read(root / "registry.json", stamp))
    require(index["pin"] == pin and set(index["files"]) == {f"{j:02}.json" for j in range(count)},
            "incomplete registration")
    hashes = dict(index["files"], **{"plan.json": pin, "verified.json": index["report_sha256"],
                                     "registry.json": stamp})
    require(I["files"](root, hashes) == hashes, "changed seal")
    plan = json.loads(read(root / "plan.json", pin))
    require(plan["study"] == study and plan["n"] == 32704, "wrong source")
    return (root, pin, stamp), plan, index


def crossing(w):
    """Classify the unsubmitted attempt for the triggered input ordinal only."""
    a, t, k, ring = w["agent"], w["chat"], w["ordinal"], w["ring"]
    received = t["received_ns"]
    steps = ring["veto"]["steps"]
    target = [s for s in steps if not s["resumed"] and s["ordinal"] == k]
    drops = [s for s in steps if "discarded_ns" in s]
    require(ring["depth"] == 1 and len(target) <= 1 and len(drops) == ring["veto"]["discarded"] <= 1,
            "ambiguous ring")
    result = dict(discard_ordinal=drops[0]["ordinal"] if drops else None,
                  request_ordinal=a["requested_ordinal"],
                  drain_ordinal=a["drained_ordinal"], rechecked=False, witnessed=False,
                  attempt_to_receipt_ns=None, receipt_to_encoded_ns=None)
    if not target:
        return dict(result, phase="no_trigger_encoding")
    step, = target
    begin, end = step["attempt_ns"], step["encoded_ns"]
    require(step["rechecked"] is True and w["signal_ns"] <= begin < end, "trigger timing")
    phase = ("before_encoding" if received < begin else
             "after_encoding" if received > end else "during_encoding")
    dropped = "discarded_ns" in step
    if dropped:
        require(a["requested_ordinal"] == a["drained_ordinal"] == k and
                max(received, end) <= a["requested_ns"] <= step["discarded_ns"] <= a["drained_ns"]
                <= t["begin_ns"] <= t["return_ns"] <= a["native_resume_ns"]
                <= a["token_times_ns"][k], "unwitnessed claim")
    return dict(result, phase=phase, rechecked=True,
                witnessed=dropped and phase == "during_encoding",
                attempt_to_receipt_ns=received-begin, receipt_to_encoded_ns=end-received)


def window(i, idle, loaded, ref, busy):
    """Durations within each process, never a subtraction of cross-process timestamps."""
    require(idle["index"] == loaded["index"] == i and loaded["ordinal"] == TRIGGERS[i]
            and loaded["agent"]["slot"] == i % 2 and busy["phase"] == "resumed"
            and ref["phase"] == "direct", "wrong pair")
    for w, row in ((idle, ref), (loaded, busy)):
        H["D"]["VIS"]["chat_clocks"](w["chat"], w, row, True)
    a, t = loaded["agent"], loaded["chat"]
    idle_ns = idle["chat"]["visible_ns"] - idle["submit_ns"]
    scheduled = t["visible_ns"] - loaded["signal_ns"]
    submitted = t["visible_ns"] - loaded["submit_ns"]
    sender, queue, service = (busy[k] for k in ("sender_ns", "queue_ns", "private_ns"))
    phases = dict(submit_to_receipt_ns=t["received_ns"]-loaded["submit_ns"],
                  receipt_to_request_ns=a["requested_ns"]-t["received_ns"],
                  request_to_drain_ns=a["drained_ns"]-a["requested_ns"],
                  drain_to_claim_ns=t["begin_ns"]-a["drained_ns"])
    require(min(phases.values()) >= 0 and sum(phases.values()) == queue, "queue drift")
    require(0 < idle_ns and scheduled == sender + submitted and submitted == queue + service,
            "wait drift")
    x = crossing(loaded)
    misses = []
    if not x["witnessed"]:
        misses.append("trigger_discard")
    if queue > QUEUE_LIMIT_NS:
        misses.append("queue")
    if scheduled*10 > idle_ns*11:
        misses.append("scheduled")
    if submitted*10 > idle_ns*11:
        misses.append("submitted")
    return dict(x, **phases, index=i, slot=i%2, replacement=i>=2, trigger=TRIGGERS[i],
                idle_ns=idle_ns, cutoff_ns=idle_ns*11//10, scheduled_ns=scheduled,
                submitted_ns=submitted, sender_ns=sender, queue_ns=queue, service_ns=service,
                remaining_deliveries=len(a["ids"])-a["drained_ordinal"],
                last_agent_id_ns=a["token_times_ns"][-1]-loaded["agent_enqueued_ns"],
                agent_completion_ns=busy["agent_completion_ns"],
                window_ns=busy["window_ns"], misses=misses)


def diagnose(plan, records, report):
    """Non-authoritative timing arithmetic. Only review() authenticates a physical panel."""
    H["control_check"](plan)
    require(plan["study"] == "long-handoff" and plan["stage"] == H["STAGE"]
            and plan["sources"] == H["SOURCE"] and digest(encode(plan)) == report["pin"]
            and len(records) == len(report["runs"]) == 3, "unregistered input")
    runs, summary = report["runs"], report["summary"]
    require(encode(summary) == encode(H["Policy"].outcome(runs, plan)), "changed verdict")
    events = []
    for j, (record, run) in enumerate(zip(records, runs, strict=True)):
        e, = record["events"]
        require(record["arm"] == plan["arms"][j] == run["arm"] and record["index"] == j
                and record["pin"] == report["pin"], "arm identity")
        task = H["Policy"].verify(None, plan, e, record["marker"], plan["commands"][j],
                                  record["arm"], record["ack_ns"])
        require(encode(task) == encode({k: run[k] for k in task}), "changed window")
        events.append(e)
    peaks = {k: max(r[k] for r in runs) for k in (*H["D"]["V"]["PEAKS"], "preload_peak_mlx_bytes")}
    between = [b["swap_before"] - a["swap_after"] for a, b in zip(records, records[1:])]
    reasons = []
    if not summary["functional_screen"]:
        reasons.append("functional_screen")
    if not summary["resource_checks"] or max(peaks.values()) >= LIMIT:
        reasons.append("resources")
    if any(between):
        reasons.append("swap_counter_between_processes")
    windows = []
    if summary["functional_screen"]:
        _, idle, loaded = events
        for i in range(4):
            pair = window(i, idle["windows"][i], loaded["windows"][i],
                          runs[1]["windows"][i], runs[2]["windows"][i])
            windows.append(pair)
            reasons.extend(f"{i}:{name}" for name in pair["misses"])
    return dict(schema=1, pin=report["pin"], verified_replay=False, can_launch=False,
                crossover_candidate=False, timing_eligible=False, release_qualified=False,
                paired_p95_established=False, status="unverified", windows=windows, holds=reasons,
                trigger_discards=sum(w["witnessed"] for w in windows),
                functional_screen=summary["functional_screen"], correct=summary["correct"],
                attempted=summary["attempted"], cancelled=summary["cancelled"],
                deferred=summary["deferred"], peaks=peaks, between_process_swap_deltas=between,
                missed_polls=sum(r["missed_polls"] for r in runs),
                swapouts=sum(r["swapouts"] for r in runs),
                peak_required_kv_bytes=summary["peak_required_kv_bytes"],
                loaded_service_ns=runs[-1]["service_ns"],
                all_attempt_costs=summary["all_measured_work"])


def review(receipt, *, tokenizer, control, screen, receiver=None, g64=None):
    """Replay every registered parent and the 3-process child from external pins."""
    handoff, plan, registry = sealed(receipt, 3, "long-handoff")
    ctl, cp, _ = sealed(control, 1, "warm-keys")
    warm, wp, _ = sealed(screen, 16, "warm-keys")
    require(cp["binary"] == wp["binary"] != plan["binary"] and
            cp["profile"] == "contract" and wp["profile"] == "screen", "warm identity")
    prior = sealed(g64, 3, "sustained-long")[0] if g64 is not None else None
    require((prior is None) == (plan["sustained_g64"] is None), "G64 disclosure")
    parent = I["published"]("shared")[0]
    reverse = I["published"]("receiver", receiver)[0]
    tok = I["physical"](tokenizer, False)
    read(tok, I["TOKENIZER"])
    report = H["replay"](*handoff, tok, parent, reverse, ctl, warm, prior)
    require(digest(encode(report)) == registry["report_sha256"], "unlinked verdict")
    rows = [json.loads(read(handoff[0]/name, registry["files"][name]))
            for name in ("00.json", "01.json", "02.json")]
    out = diagnose(plan, rows, report)
    candidate = not out["holds"] and out["trigger_discards"] == 4
    return dict(out, verified_replay=True, stamp=handoff[2], crossover_candidate=candidate,
                status="compare_scheduler" if candidate else "hold",
                g64_sustained_included=prior is not None,
                historical_g64_a_miss=report["summary"]["historical_g64_a_miss"])


def main():
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("receipt", "control", "screen", "g64"):
        cli.add_argument("--"+name, nargs=3, required=name!="g64", metavar=("DIR","PLAN","SEAL"))
    cli.add_argument("--tokenizer", required=True, type=Path)
    cli.add_argument("--receiver", type=Path)
    args = cli.parse_args()
    try:
        out = review(**vars(args))
    except (OSError, ValueError, LookupError, TypeError, OverflowError, RuntimeError, ImportError):
        cli.error("missing, invalid or unverified handoff evidence")
    print(encode(out).decode(), end="")
    return 0 if out["crossover_candidate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
