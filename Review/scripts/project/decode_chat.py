"""Two matched 8K decode interruptions and one cancelled ticket with retry.

One fresh process per command. Only 'run' loads the existing campaign runner.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy


ref = runpy.run_path(str(Path(__file__).with_name("chat.py")))
classic, work, verify = (ref[k] for k in ("classic", "work", "verify"))
check, fields, positive, compact = (classic[k] for k in ("check", "fields", "positive", "compact"))
N, CAP, STRIDE = 8192, 6144, classic["ROW"]
SERIAL, INTERRUPT, RETRY = "chat-decode-serial", "chat-decode", "chat-decode-cancel"
SCHEDULE = [
    ["fresh", "agent_a"], ["fresh", "agent_b"], ["chat-control", "ticket"], ["chat-alone", "ticket"],
    [SERIAL, "agent_a", "agent_b", "at-8/ticket"],
    [INTERRUPT, "agent_a", "agent_b", "at-8/ticket"],
    [INTERRUPT, "agent_a", "agent_b", "at-20/ticket"],
    [SERIAL, "agent_a", "agent_b", "at-20/ticket"],
    [RETRY, "agent_a", "agent_b", "cancelled_ticket", "at-8/ticket"],
]
# This is a private runpy namespace. Existing schedules on disk stay frozen.
classic["PHASES"]["decode"] = SCHEDULE
TRACE = set(("attempted binary_sha256 command elapsed_s missed power_end power_start sampled_peak_bytes "
             "samples swapouts wall_s").split())


def first_stop(r):
    return next((i for i, v in enumerate(r["ids"], 1) if v in verify["STOPS"]), None)


def service(rows, route, ordinal):
    a, b, *attempts = rows
    serial = route == SERIAL
    arrival = a[f"ordinal_{ordinal}_s"]
    stop, stop_at = first_stop(a), a["first_stop_s"]
    fields(a, "pause", yielded=not serial, resumed=not serial, paused_bytes=0 if serial else 8704*STRIDE,
           first_stop_ordinal=stop)
    check(stop is not None and ordinal < stop < 64 and positive(stop_at) and positive(arrival)
          and a["first_s"] <= a["visible_s"] < arrival < stop_at < a["last_s"] <= b["started_s"],
          "agent order or post-stop arrival")
    previous = a["last_s"] if serial else arrival
    for t in attempts:
        fields(t, "trigger", arrival_ordinal=ordinal, served_ordinal=64 if serial else ordinal,
               boundary=None, arrived_s=arrival, spawn_visible_s=None,
               entry_from_spawn_s=a["entry_from_spawn_s"], request_from_spawn_s=a["request_from_spawn_s"])
        check(all(positive(t[k]) for k in ("started_s", "first_s", "last_s", "ttft_s", "visible_s", "total_s")),
              "missing ticket event")
        start, first, last = (t[k] for k in ("started_s", "first_s", "last_s"))
        check(previous <= start < first < last and type(t["queue_s"]) in (int, float)
              and t["queue_s"] == start-arrival and t["ttft_s"] == first-arrival
              and t["total_s"] == last-arrival and first-arrival <= t["visible_s"] <= last-arrival,
              "ticket service or time origin")
        previous = last
    resume = a["resume_s"]
    if serial:
        check(resume is None and previous <= b["started_s"], "serial service outside turn boundary")
    else:
        check(positive(resume) and previous <= resume < stop_at, "missing or early resumption")
    info = dict(ordinal=ordinal, arrival_s=arrival, paused_bytes=a["paused_bytes"],
                arrival_to_a_stop_s=stop_at-arrival, a_forced_tail_s=a["last_s"]-stop_at,
                agent_a_last_s=a["last_s"], agent_b_last_s=b["last_s"], finish_s=b["last_s"])
    if serial:
        info["last_to_service_s"] = attempts[0]["started_s"] - a["last_s"]
    if route == RETRY:
        info.update(cancelled_visible_s=attempts[0]["visible_s"], cancelled_total_s=attempts[0]["total_s"])
    return info


def chat(rows, spec, label, index, tok, fresh):
    route, *args = spec
    loaded = len(args) > 1
    ordinal = int(args[-1].split("/")[0][3:]) if loaded else None
    template = ("chat-turn" if route == SERIAL else "chat-yield") if loaded else route
    allocation = ref["allocations"](template, N, CAP)
    for seq, (r, arg) in enumerate(zip(rows, args, strict=True)):
        name = arg.split("/")[-1]
        cancelled = name == "cancelled_ticket"
        ticket = name == "ticket" or cancelled
        keys = ref["ROW_KEYS"].copy()
        if name == "agent_a":
            keys.update({f"ordinal_{ordinal}_s", "yielded", "resumed", "resume_s", "paused_bytes",
                         "first_stop_s", "first_stop_ordinal"})
        if ticket and route != "chat-control":
            keys.add("boundary")
        if ticket and loaded:
            keys.update({"arrival_ordinal", "served_ordinal"})
        if cancelled:
            keys.remove("cache_sha256")
            keys.add("preserved")
        check(set(r) == keys, "unexpected fields " + label)
        fields(r, label, case=name, run=f"{label}-{seq}", sequence=seq, audit=True, cancelled=cancelled,
               route=route, size=N, prompt_sha256=ref["TICKET_PIN"] if ticket else index[N, name]["sha256"],
               reused=CAP if name == "agent_b" else 0, allocated_bytes=0 if cancelled else allocation[name],
               cache_bytes=0 if cancelled else ((41 if ticket else N)+63)*STRIDE)
        if cancelled:
            fields(r, "cancelled prefix", preserved=True, ids=fresh["ticket"]["ids"][:4])
            continue
        if route == "chat-control":
            fresh["ticket"] = r
        ref["ensure_same"](r, fresh[name])
        check(ref["quality"](r, tok, index), "incorrect answer " + label)
        if not (ticket and loaded):
            ref["clock"](r, not loaded, rows[0])
    t = rows[-1]
    if loaded:
        info = service(rows, route, ordinal)
    else:
        ref["ordering"](route, {"ticket": t}, 2048)
        info = dict(finish_s=t["last_s"])
    return dict(info, queue_s=t["queue_s"], visible_s=t["visible_s"], ticket_total_s=t["total_s"])


def replay(folder, binary, tokenizer, pin=None):
    evidence, fresh, trials = {}, {}, []
    n, phase, probe, rows, traces = classic["load_phase"](Path(folder), evidence)
    check((n, phase, probe) == (N, "decode", binary), "wrong plan or probe")
    checksum = sha256((compact(evidence)+"\n").encode()).hexdigest()
    check(pin is None or pin == checksum, "changed measured files")
    tok = work["tokenizer"](tokenizer)
    ticket = tok.encode(ref["TICKET"], add_special_tokens=False).ids
    check(len(ticket) == 41 and sha256(b"".join(v.to_bytes(4, "little") for v in ticket)).hexdigest()
          == ref["TICKET_PIN"], "ticket drift")
    index = verify["fixture"](tok, work["FROZEN"])
    matched = 0
    for i, (spec, trace) in enumerate(zip(SCHEDULE, traces, strict=True)):
        label = f"{N}-decode-{i:02}"
        batch, rows = rows[:len(spec)-1], rows[len(spec)-1:]
        first, route = batch[0], spec[0]
        if route == "fresh":
            last, _ = classic["request"](first, label, 0, spec, N, None, {}, index, tok)
            check(ref["quality"](first, tok, index), "incorrect fresh agent")
            fresh[first["case"]] = first
            info = dict(case=first["case"], visible_s=first["visible_s"], finish_s=first["total_s"])
        else:
            info = chat(batch, spec, label, index, tok, fresh)
            last = first["request_from_spawn_s"] + info["finish_s"]
            if route != "chat-control":
                matched += sum(not r["cancelled"] for r in batch)
        check(set(trace) == TRACE, "unexpected process fields")
        proc = classic["process"](trace, spec, binary, last)
        check(proc["power"] == "AC Power" and proc["samples"], "power or memory evidence missing")
        trials.append(dict(info, **proc))
    check(len({r["cache_sha256"] for r in fresh.values()}) == 3, "cache shared by distinct prompts")
    pairs = []
    for ordinal in (8, 20):
        serial, interrupted = (next(t for t in trials if t["command"][0] == route and t["ordinal"] == ordinal)
                               for route in (SERIAL, INTERRUPT))
        pairs.append(dict(ordinal=ordinal, visible_saved_s=serial["visible_s"]-interrupted["visible_s"],
                          serial_arrival_to_a_stop_s=serial["arrival_to_a_stop_s"],
                          serial_forced_tail_s=serial["a_forced_tail_s"],
                          serial_last_to_service_s=serial["last_to_service_s"],
                          finish_added_s=interrupted["finish_s"]-serial["finish_s"],
                          agent_a_added_s=interrupted["agent_a_last_s"]-serial["agent_a_last_s"]))
    return dict(status="diagnostic", release_qualified=False, size=N, binary_sha256=binary,
                evidence_sha256=checksum, files=evidence, trials=trials, pairs=pairs,
                matched_ids=64*matched, matching_caches=matched, cancelled_prefix_ids=4,
                first_stop_ordinal={case: first_stop(r) for case, r in fresh.items()},
                sampled_below_12_gib=all(t["sampled_below_12_gib"] for t in trials),
                scope="Ticket visible time starts at arrival. Loaded finish ends at agent B's last ID. "
                      "Prior audits count. Retry includes the failed attempt and is excluded from pairs. "
                      "Peaks are sampled. Two paired arrivals cannot estimate p95 or establish isolation.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run, read = actions.add_parser("run"), actions.add_parser("replay")
    run.add_argument("fixtures", type=Path)
    run.add_argument("--binary", type=Path, required=True)
    read.add_argument("--tokenizer", type=Path, required=True)
    read.add_argument("--pin")
    for sub in (run, read):
        sub.add_argument("folder", type=Path)
        sub.add_argument("--binary-sha256", required=True)
    args = parser.parse_args()
    if args.action == "run":
        os.umask(0o077)
        driver = ref["load_driver"]()
        driver.PROBE = args.binary.resolve()
        check(args.folder.resolve().name == "8192-decode" and driver.file_hash(driver.PROBE) == args.binary_sha256,
              "wrong folder or probe")
        driver.SEQUENCES = {"decode": SCHEDULE}
        driver.campaign(args.fixtures.resolve(), args.folder.resolve(), N, "decode")
        check(driver.file_hash(driver.PROBE) == args.binary_sha256, "probe changed")
    else:
        print(json.dumps(replay(args.folder, args.binary_sha256, args.tokenizer, args.pin), indent=2, allow_nan=False))
