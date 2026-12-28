"""Replay synthetic dynamic interruption evidence against independent controls."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import runpy

LIVE = runpy.run_path(str(Path(__file__).with_name("check_live.py")))
demand, exact, keys, timeline, unique = (LIVE[k] for k in ("demand", "exact", "keys", "timeline", "unique"))
NATURAL = "f4980c3022142aa2d61951ea275bc0281e4d04ba725a3a8fd955df0667a68a3b"
FIELDS = ("schema run sequence phase owner_denied clock_ns end_ns audited_ns resume_ns before after "
          "agent chat polls actions denied_slots peak_mlx_bytes arrival_ordinal requested_ordinal "
          "requested_ns drained_ordinal drained_ns native_resume_ns native_end_ns")
# Phase, slot, arrival, actual drain, A/B output count, agent status, chat status.
SCHEDULE = (
    ("seed", 0, 4, 5, 64, "served", "served"),
    ("first", 1, 1, 1, 64, "served", "served"),
    ("reference", 0, 4, None, 28, "served", "served"),
    ("pending_stop", 0, 27, 28, 28, "served", "served"),
    ("natural_resume", 0, 4, 5, 28, "served", "served"),
    ("cancel_chat", 1, 4, 5, 64, "served", "cancelled"),
    ("cancel_paused", 0, 4, 5, 5, "cancelled", "served"),
    ("revoke_paused", 1, 4, 5, 5, "denied", "served"),
    ("revoke_chat", 1, 4, 5, 64, "served", "denied"),
    ("at_limit", 1, 63, 64, 64, "served", "served"),
    ("prompt_ready", 0, 0, 64, 64, "served", "served"),
)


def references(folder):
    controls = LIVE["references"](folder)
    raw = (folder / "03.json").read_bytes()
    demand(hashlib.sha256(raw).hexdigest() == NATURAL, "unregistered natural reference")
    ref, = json.loads(raw, object_pairs_hook=unique)["events"]
    demand(ref["case"] == "agent_a" and ref["forced"] is False and ref["slot"] == ref["reused"] == 0
           and ref["active_tokens"] == 8219 and len(ref["ids"]) == 28
           and ref["ids"] == controls[0]["ids"][:28] and ref["prompt_sha256"] == controls[0]["prompt_sha256"]
           and next(i for i, token in enumerate(ref["ids"], 1) if token in (151643, 151645)) == 28,
           "invalid early stop control")
    return controls + [ref]


def check_job(job, i, control, slot, status, count):
    keys(job, LIVE["JOB"])
    child = slot == 2
    expected = dict(slot=slot, status=status, ids=control["ids"][:count],
                    prompt_sha256=control["prompt_sha256"], limit=256 if i == 4 and not child else 64,
                    active_tokens=None, allocated_bytes=None, cache_sha256=None, reused=None,
                    admission=LIVE["ledger"](i, child))
    if status == "served":
        # A chat commits before the new project or private slot becomes visible.
        allocated = [45, 810][i] if child and i < 2 else 810 if i == 0 else 1035
        expected.update(active_tokens=control["active_tokens"], cache_sha256=control["cache_sha256"],
                        allocated_bytes=allocated << 19, reused=0 if child or i == 0 else 6144)
    exact({k: job[k] for k in expected}, expected, "KV plan, token, status or active branch mismatch")
    times = job["token_times_ns"]
    demand(type(times) is list and len(times) == count, "missing or duplicate delivery")
    timeline(*times, strict=True)
    demand((job["gate_ns"] is not None) == (status == "served"), "incorrect publication")
    gate = [job["gate_ns"]] if status == "served" else []
    timeline(job["received_ns"], job["begin_ns"], *times, *gate, job["end_ns"], job["return_ns"])


def ordering(row, i, arrival, drained, count):
    a, c, polls, actions = (row[k] for k in ("agent", "chat", "polls", "actions"))
    tokens, chat = a["token_times_ns"], c["token_times_ns"]
    reference, ready = i == 2, i == 10
    requested = None if reference or ready else arrival
    resumes = drained is not None and drained < count
    exact([row[k] for k in ("arrival_ordinal", "requested_ordinal", "drained_ordinal")],
          [arrival, requested, drained], "wrong request or drain ordinal")
    for field, present in [("requested_ns", requested is not None), ("drained_ns", not reference),
                           ("native_resume_ns", resumes), ("native_end_ns", not reference)]:
        demand((row[field] is not None) == present, "wrong continuation state")
    ends = [2048, 4096, 6144, 8191] if i == 0 else [8191]
    shapes = [(end, layer) for end in ends for layer in range(1, 40)]
    if not reference:
        shapes.append((8192, 40))
    if not ready:
        shapes.append((8192, 0))
    demand(type(polls) is list and len(polls) == len(shapes), "incomplete physical schedule")
    for poll, shape in zip(polls, shapes):
        keys(poll, "rows layer at_ns")
        exact((poll["rows"], poll["layer"]), shape, "invalid layer or row")
    timeline(a["begin_ns"], *(x["at_ns"] for x in polls), strict=True)
    demand(polls[-1]["at_ns"] == c["begin_ns"], "pickup after the eligible boundary")
    labels = ["submit", "full", "closed"]
    if 5 <= i <= 8:
        labels.append(row["phase"])
    demand(type(actions) is list and len(actions) == len(labels), "missing external action")
    previous = a["begin_ns"]
    for action, name in zip(actions, labels):
        keys(action, "event external start_ns end_ns")
        demand(action["external"] is True and action["event"] == name, "unexpected notification")
        timeline(previous, action["start_ns"], action["end_ns"])
        previous = action["end_ns"]
    timeline(actions[0]["start_ns"], c["received_ns"], actions[0]["end_ns"])
    timeline(actions[1]["end_ns"], c["begin_ns"], actions[2]["start_ns"], actions[2]["end_ns"], chat[0])
    timeline(c["return_ns"], row["resume_ns"], a["return_ns"], row["end_ns"])
    if len(labels) == 4:
        victim = c if i in (5, 8) else a
        timeline(chat[3], actions[3]["start_ns"], victim["end_ns"],
                 actions[3]["end_ns"], victim["return_ns"])
        if victim is a:
            timeline(actions[3]["end_ns"], chat[4])
    if ready:
        timeline(polls[-2]["at_ns"], actions[0]["start_ns"], actions[1]["end_ns"], polls[-1]["at_ns"])
        timeline(row["resume_ns"], tokens[0], tokens[-1], row["drained_ns"], row["native_end_ns"])
    else:
        timeline(polls[-2]["at_ns"], tokens[0], tokens[arrival - 1], actions[0]["start_ns"])
        if reference:
            timeline(actions[1]["end_ns"], tokens[arrival], tokens[-1], c["begin_ns"])
            timeline(row["resume_ns"], a["gate_ns"])
        else:
            pending = tokens[arrival:drained]
            timeline(actions[1]["end_ns"], row["requested_ns"], *pending, row["drained_ns"], c["begin_ns"])
            if resumes:
                timeline(row["resume_ns"], row["native_resume_ns"], tokens[drained],
                         tokens[-1], row["native_end_ns"])
            else:
                timeline(row["resume_ns"], row["native_end_ns"])
    if not reference:
        timeline(row["native_end_ns"], a["gate_ns"] if a["status"] == "served" else a["return_ns"])
    return resumes


def verify(rows, refs, run=None):
    demand(len(rows) == len(SCHEDULE), "incomplete dynamic proof")
    final, previous, high, resumed = {}, 1, 0, 0
    for i, (phase, slot, arrival, drain, count, agent_status, chat_status) in enumerate(SCHEDULE):
        row = rows[i]
        keys(row, FIELDS)
        exact([row[k] for k in ("schema", "sequence", "phase", "owner_denied")],
              [1, i, phase, True], "wrong scenario")
        demand(type(row["run"]) is str and re.fullmatch("[A-Za-z0-9_-]{1,64}", row["run"])
               and row["run"] == (rows[0]["run"] if run is None else run), "run mismatch")
        exact(row["denied_slots"], {7: [1], 8: [2]}.get(i, []), "stale grant accepted")
        control = refs[3] if count == 28 else refs[slot]
        check_job(row["agent"], i, control, slot, agent_status, count)
        check_job(row["chat"], i, refs[2], 2, chat_status, 64 if chat_status == "served" else 4)
        resumed += ordering(row, i, arrival, drain, count)
        timeline(previous, row["clock_ns"], row["agent"]["received_ns"], row["end_ns"], row["audited_ns"])
        previous = row["audited_ns"]
        exact(row["before"], final, "committed state changed")
        for j, status, ref in [(slot, agent_status, control), (2, chat_status, refs[2])]:
            if status == "served":
                final[str(j)] = {k: ref[k] for k in ("active_tokens", "cache_sha256")}
        exact(row["after"], final, "lost history or invalid publication")
        demand(type(row["peak_mlx_bytes"]) is int and row["peak_mlx_bytes"] >= high
               and row["peak_mlx_bytes"] > 0, "invalid allocator peak")
        high = row["peak_mlx_bytes"]
    return dict(status="verified", rows=len(rows), native_resumes=resumed, committed_slots=len(final),
                attempted_jobs=2 * len(rows), independent_controls=len(refs),
                delivered_ids=sum(len(r[j]["ids"]) for r in rows for j in ("agent", "chat")),
                peak_mlx_bytes=high, peak_required_kv_bytes=max(r[j]["admission"]["required"]
                                                               for r in rows for j in ("agent", "chat")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path)
    p.add_argument("--refs", type=Path, required=True)
    p.add_argument("--run")
    p.add_argument("--ack", action="store_true", help="Require the final raw ready line")
    args = p.parse_args()
    raw = args.trace.read_bytes()
    lines = raw.splitlines()
    if args.ack:
        demand(lines and lines.pop() == b"ready", "missing final receipt")
    rows = [json.loads(line, object_pairs_hook=unique) for line in lines]
    report = verify(rows, references(args.refs), args.run)
    report["trace_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
