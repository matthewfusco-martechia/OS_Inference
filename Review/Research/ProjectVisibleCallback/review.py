"""Visibility veto for already replayed, digit-leading warm and sustained controls."""
from hashlib import sha256
import json


# Canonical three-control arrays (A, B, private chat), excluding the trailing LF.
# The 32K pair deliberately retains the incorrect natural answer for A.
CONTROLS = {
    8192: "7ae84b6cf71af95d6de451ba50abdee64b10899010310f3968542c1811049a96",
    32704: "1bd50469d4ccbaaae8c5a311df0018156830af6aad7f76d741d373bee19fffc8",
}
SLOTS = ("agent_a", "agent_b", "chat")


def canonical(x):
    return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def registration(plan, report):
    n, study, profile = plan["n"], plan["study"], plan["profile"]
    require(type(n) is int and n in CONTROLS and
            sha256(canonical(plan["controls"])).hexdigest() == CONTROLS[n],
            "unreviewed controls")
    require(sha256(canonical(plan)+b"\n").hexdigest() == report["pin"], "unbound plan")
    if study == "warm":
        require(profile in ("screen", "prompt", "generation", "original-generation"),
                "unknown warm profile")
        count, jobs = (16, 40) if profile == "screen" else (200, 400)
    else:
        require(study == "sustained-chat" and n == 8192 and profile == "screen" and
                plan["arms"] == ["cancel", "idle", "loaded"], "unexpected sustained workload")
        count, jobs = 3, 20
    require(len(plan["commands"]) == len(plan["arms"]) == count, "incomplete registration")
    return count, jobs


def first_digit(job, slot, ref, cancelled):
    """These controls synchronously decode a non-whitespace digit in callback one."""
    ids = ref["ids"][:4] if cancelled else ref["ids"]
    require(job["status"] == ("cancelled" if cancelled else "served") and
            type(job["slot"]) is int and job["slot"] == slot and
            job["prompt_sha256"] == ref["prompt_sha256"] and canonical(job["ids"]) == canonical(ids)
            and 15 <= ids[0] <= 24, "control")
    ticks, calls, seen = job["token_times_ns"], job["callback_times_ns"], job["visible_ns"]
    require(type(ticks) is list and type(calls) is list and len(ticks) == len(calls) == len(ids) >= 2,
            "missing_delivery")
    ordered = [job["begin_ns"], *(t for pair in zip(ticks, calls) for t in pair), job["end_ns"]]
    require(all(type(t) is int and t > 0 for t in ordered) and ordered == sorted(ordered) and
            all(a < b for series in (ticks, calls) for a, b in zip(series, series[1:])),
            "delivery_order")
    # Timestamps can coincide on a single tick. Visibility is measured after the
    # observer starts, and cannot follow the next token delivery on this serial lane.
    require(type(seen) is int and calls[0] <= seen <= ticks[1], "outside_first_callback")


def chat_clocks(job, raw, row, sustained):
    """Require the scored duration to use the same visibility instant."""
    if sustained:
        start = raw["submit_ns"]
        due = raw["signal_ns"] if raw["separate"] else start
    else:
        start = raw["submit_ns"]
        due = {"alone": start, "deadline": raw["due_ns"], "decode": raw["signal_ns"]}[raw["mode"]]
    seen, callback, begin = job["visible_ns"], job["callback_times_ns"][0], job["begin_ns"]
    require(type(start) is type(due) is int and 0 < due <= start <= job["received_ns"] <= begin,
            "arrival")
    expected = (dict(visible_ns=seen-due, first_callback_ns=callback-due,
                     private_ns=seen-begin, sender_ns=start-due, queue_ns=begin-start)
                if sustained else
                dict(visible_at_ns=seen, queued_at_ns=start, first_callback_ns=callback-start,
                     intended_ns=seen-due, submit_ns=seen-start, queue_ns=begin-start))
    require(all(type(row[k]) is int and row[k] == v for k, v in expected.items()), "duration_drift")


def review(plan, report, records):
    """Read a registered plan, original replay report and ordered raw envelopes. Never rescore."""
    count, jobs = registration(plan, report)
    sustained = plan["study"] == "sustained-chat"
    summary, rows = report["summary"], report["runs"]
    require(type(records) is list and len(records) <= len(rows) <= count, "inconsistent process count")
    issues = []
    observed = checked = cancelled = deferred = 0
    for i, record in enumerate(records):
        row, command, arm = rows[i], plan["commands"][i], plan["arms"][i]
        require(type(record["index"]) is int and record["index"] == i and
                record["pin"] == report["pin"] and record["arm"] == arm == row["arm"] and
                row["command"] == command and len(record["events"]) == 1, "process identity")
        event = record["events"][0]
        require(event["run"] == command[1] and event["n"] == plan["n"] and
                event["mode"] == command[2], "event identity")
        if sustained:
            require(event["arm"] == arm and len(event["windows"]) == len(row["windows"]) == 4,
                    "window inventory")
            windows = list(zip(event["windows"], row["windows"]))
        else:
            windows = [(event, row)]
        for w, (raw, scored) in enumerate(windows):
            if sustained:
                require(raw["index"] == w == scored["index"], "window order")
                selected = [(2, "chat")] if arm == "idle" else [(w % 2, "agent"), (2, "chat")]
            else:
                selected = [(2, "chat")] if command[2] == "alone" else list(enumerate(SLOTS))
            for slot, field in selected:
                where = dict(index=i, window=w if sustained else None, role=SLOTS[slot])
                try:
                    job = raw[field]
                    require(type(job) is dict, "missing_job")
                    observed += 1
                    if job["status"] == "deferred":
                        deferred += 1
                        raise ValueError("deferred")
                    fault = sustained and arm == "cancel" and w == 1 and slot == 2
                    cancelled += int(job["status"] == "cancelled")
                    first_digit(job, slot, plan["controls"][slot], fault)
                    if slot == 2:
                        chat_clocks(job, raw, scored, sustained)
                    checked += 1
                except (KeyError, IndexError, TypeError, ValueError) as exc:
                    reason = str(exc) if isinstance(exc, ValueError) else "missing_clock_or_job"
                    issues.append(dict(where, reason=reason))
    complete = (len(records) == count and summary["complete"] is True and observed == jobs)
    valid = complete and checked == jobs and not issues
    if sustained:
        parent_ok = summary.get("functional_screen")
    elif plan["profile"] == "screen":
        parent_ok = summary.get("eligible")
    else:
        parent_ok = (summary.get("observations_complete") is True and
                     summary.get("paired_p95_established") is True and
                     type(summary.get("target_met")) is bool)
    return dict(schema=1, pin=report["pin"], study=plan["study"], profile=plan["profile"], n=plan["n"],
                complete=complete, expected_processes=count, observed_processes=len(records),
                pending_indices=list(range(len(records), count)), expected_jobs=jobs,
                observed_jobs=observed, missing_jobs=jobs-observed, checked_jobs=checked,
                cancelled_jobs=cancelled, deferred_jobs=deferred, issues=issues,
                original_target_met=summary.get("target_met"),
                original_functional_screen=summary.get("functional_screen"),
                visibility_valid=valid, latency_usable=valid and parent_ok is True,
                release_qualified=False)
