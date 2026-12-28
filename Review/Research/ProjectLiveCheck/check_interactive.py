"""Standalone CPU replay of a natural-stop asynchronous chat trial."""
import argparse
import hashlib
import json
from pathlib import Path
import re


PINS = {
    8192: (
        "d6e43f4f8656d671834fa423e79df91fc748c39c74720a81cb3f076356094555",
        "d98255e1648486c29917f6d2cc9f18c55e60c7a6523421aad2fc00f962d656d1",
        "526d4fd52ec2c894fb35ffc1914779e7048a51786b9657dee377d2892f838541",
    ),
    32704: (
        "7a47e01c5198b2fa00ddc6c47374b119edc0c186193588dce2fa1f7ca9a5d68e",
        "b168559c37935cde2c0ccb3c47440bcd9fa2f0bc86fa89b6725579a543d1e698",
        "42fc82e59e18651cff845f9459957424174b3b29943ed075b86d77008285605e",
    ),
}
FIELDS = ("schema run n width mode value owner_denied clock_ns opened_ns signal_ns due_ns trigger "
          "submit_ns received_ns reply_ns outcome_ns disposition route end_ns audited_ns "
          "agent_a agent_b chat final peak_mlx_bytes")
JOB = ("slot prompt_sha256 limit status received_ns begin_ns end_ns gate_ns return_ns ids "
       "token_times_ns admission reused active_tokens allocated_bytes cache_sha256 "
       "enqueued_ns first_ns last_ns first_callback_ns callback_times_ns visible_ns")
AGENT = (" opened_ns polls requested_ordinal requested_ns drained_ordinal drained_ns resume_ns "
         "native_resume_ns native_end_ns")
ROW = 46080
STOPS = (151643, 151645)


def demand(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    demand(len(pairs) == len(dict(pairs)), "duplicate key")
    return dict(pairs)


def keys(row, fields):
    demand(type(row) is dict and set(row) == set(fields.split()), "unexpected fields")


def exact(actual, expected, reason):
    def json_key(item):
        return json.dumps(item, sort_keys=True, allow_nan=False, separators=(",", ":"))
    demand(json_key(actual) == json_key(expected), reason)


def timeline(*times, strict=False):
    demand(all(type(t) is int and t > 0 for t in times), "invalid clock")
    demand(all(a < b if strict else a <= b for a, b in zip(times, times[1:])), "out of order")


def references(folder, n):
    """Pin the three independent unshared controls from stop-N, including 32K A."""
    result = []
    for i, pin in enumerate(PINS[n]):
        raw = (Path(folder) / f"{i + 3:02}.json").read_bytes()
        demand(hashlib.sha256(raw).hexdigest() == pin, "changed natural control")
        ref, = json.loads(raw, object_pairs_hook=unique)["events"]
        demand(ref["case"] == ("agent_a", "agent_b", "chat_short")[i] and ref["slot"] == i
               and ref["forced"] is False and ref["reused"] == 0, "wrong natural control")
        result.append({k: ref[k] for k in ("prompt_sha256", "ids", "active_tokens", "cache_sha256")})
    return result


def ledger(n, cap, route, slot):
    # All measured profiles have 16 KiB host pages. The two BF16 scale
    # values per head determine the alignment of the shared reservation.
    alloc = lambda rows: (rows + 511) // 512 * 512 * ROW
    public, tail, ticket = alloc(cap), alloc(n + 64 - cap), alloc(160 + 64)
    paused, held, candidate, chunk = 0, 0, 0, 0
    if slot == 0:
        candidate, chunk = public, 2048 * ROW
        retained = public + tail + (ticket if route == "agent_a" else 0)
    elif slot == 1:
        held = public + tail + (ticket if route in ("agent_a", "before_b") else 0)
        retained = public + 2 * tail + (0 if route == "after_b" else ticket)
    else:
        if route == "agent_a":
            paused = public + tail
        elif route in ("before_b", "agent_b"):
            held = public + tail
            paused = tail if route == "agent_b" else 0
        elif route == "after_b":
            held = public + 2 * tail
        retained = held + ticket
        tail = ticket
    held += paused
    extra = candidate + max(tail, chunk)
    peak = held + extra
    reserve = 2560 * ROW
    required = peak + (reserve if slot != 2 else 0)
    demand(required <= 2560 << 20, "over KV ceiling")
    return retained, dict(held=held, paused=paused, extra=extra, tail=tail, candidate=candidate,
                          peak=peak, required=required, chunk=chunk, limit=2560 << 20,
                          reserve=reserve, page=16384, shared_rows=0 if slot == 2 else cap, accepted=1)


def check_job(job, slot, ref, n, cap, route):
    keys(job, JOB + (AGENT if slot < 2 else ""))
    ids, times, calls = job["ids"], job["token_times_ns"], job["callback_times_ns"]
    demand(type(ids) is list and type(times) is list and type(calls) is list and
           len(ids) == len(times) == len(calls) and 1 <= len(ids) <= 64 and
           not set(ids[:-1]).intersection(STOPS) and (ids[-1] in STOPS or len(ids) == 64), "bad stop")
    length = n if slot < 2 else (128 if n == 8192 else 160)
    demand(ref["active_tokens"] == length + len(ids) - 1, "bad active rows")
    retained, plan = ledger(n, cap, route, slot)
    target = {k: ref[k] for k in ("prompt_sha256", "ids", "active_tokens", "cache_sha256")}
    target.update(slot=slot, status="served", limit=64, reused=cap if slot == 1 else 0,
                  admission=plan, allocated_bytes=retained, first_ns=times[0], last_ns=times[-1],
                  first_callback_ns=calls[0])
    exact({k: job[k] for k in target}, target, "control, admission or callback mismatch")
    timeline(*times, strict=True)
    timeline(*calls, strict=True)
    timeline(job["enqueued_ns"], job["received_ns"], job["begin_ns"],
             *(t for pair in zip(times, calls) for t in pair),
             job["gate_ns"], job["end_ns"], job["return_ns"])
    timeline(calls[0], job["visible_ns"], calls[-1])
    return {k: ref[k] for k in ("active_tokens", "cache_sha256")}


def check_agent(job, n, cap, width, chat):
    start = cap if job["slot"] == 1 else 0
    ends = [min(n - 1, base + width) for base in range(start, n - 1, width)]
    expected = [(end, layer) for end in ends for layer in range(1, 40)] + [(n, 40), (n, 0)]
    polls = job["polls"]
    demand(type(polls) is list and 1 <= len(polls) <= len(expected), "bad poll count")
    for event, pair in zip(polls, expected):
        keys(event, "at_ns rows layer")
        exact((event["rows"], event["layer"]), pair, "wrong balanced poll")
    timeline(job["begin_ns"], job["opened_ns"], *(e["at_ns"] for e in polls), strict=True)
    last = polls[-1]
    layer = last["layer"]
    times, calls = job["token_times_ns"], job["callback_times_ns"]
    k, drain = job["drained_ordinal"], job["drained_ns"]
    req, detected = job["requested_ordinal"], job["requested_ns"]
    resumed = job["native_resume_ns"]
    demand(type(k) is int and 1 <= k <= len(times), "invalid drain")
    timeline(calls[k-1], drain, job["native_end_ns"], job["gate_ns"])
    timeline(calls[-1], job["native_end_ns"])
    if layer == 0:
        timeline(polls[-2]["at_ns"], times[0])
        timeline(drain, last["at_ns"], job["native_end_ns"])
    if chat is None:
        demand(layer == 0 and job["resume_ns"] is None, "shortened polling without ticket")
    else:
        demand(last["at_ns"] == chat["begin_ns"], "pickup clock differs")
        previous = polls[-2]["at_ns"] if len(polls) > 1 else job["opened_ns"]
        timeline(previous, chat["received_ns"], chat["begin_ns"])
        timeline(chat["return_ns"], job["resume_ns"], job["native_end_ns"])
        if layer != 0:
            timeline(job["resume_ns"], times[0])
    if req is None:
        demand(k == len(times) and detected is None and resumed is None, "unsupported continuation")
        if chat and layer == 0:
            # Every successful nonterminal callback checked for a ticket.
            if k > 1:
                timeline(calls[-2], chat["received_ns"])
            return "terminal"
        return "prompt_ready" if layer == 40 else "prefill" if layer else None
    demand(chat is not None and layer == 0 and type(req) is int and 1 <= req < len(times),
           "spurious dynamic request")
    demand(k == (1 if req == 1 else req + 1), "missing or excessive feedback")
    if req > 1:
        timeline(calls[req-2], chat["received_ns"])
    timeline(chat["received_ns"], detected)
    timeline(calls[req-1], detected, *times[req:k], drain, chat["begin_ns"])
    if k == len(times):
        demand(resumed is None, "resumed past stop")
        return "terminal"
    timeline(job["resume_ns"], resumed, times[k])
    return "decode"


def verify(row, refs, run):
    """Validate a parsed record against trusted [A, B, chat_short] reference dictionaries."""
    keys(row, FIELDS)
    n, mode, value = row["n"], row["mode"], row["value"]
    demand(type(n) is int and n in PINS and type(value) is int and len(refs) == 3, "bad profile")
    width, cap = (2048, 6144) if n == 8192 else (2044, 30660)
    exact([row["schema"], row["owner_denied"], row["width"]], [1, True, width], "bad registration")
    demand(type(run) is str and re.fullmatch("[A-Za-z0-9_-]{1,64}", run) and run == row["run"], "run mismatch")
    demand((mode == "alone" and value == 0) or (mode == "deadline" and 0 <= value <= 120000) or
           (mode == "decode" and 1 <= value <= 64), "bad mode")
    a, b, c = row["agent_a"], row["agent_b"], row["chat"]
    route, outcome = row["route"], row["disposition"]
    start, end, opened = row["clock_ns"], row["end_ns"], row["opened_ns"]
    signal, due, trigger = row["signal_ns"], row["due_ns"], row["trigger"]
    submit, received, reply = row["submit_ns"], row["received_ns"], row["reply_ns"]
    timeline(start, submit, received, reply, end, row["audited_ns"])
    timeline(received, row["outcome_ns"], end)
    timeline(c["return_ns"], end)
    demand(submit == c["enqueued_ns"], "lost original submission")
    singles = mode == "alone"
    slots = [2] if singles else [0, 1, 2]
    jobs = [a, b, c]
    final = {str(i): check_job(jobs[i], i, refs[i], n, cap, route) for i in slots}
    exact(row["final"], final, "committed branch drift")
    demand(type(row["peak_mlx_bytes"]) is int and row["peak_mlx_bytes"] > 0, "bad allocator peak")
    if outcome != "deferred":
        demand(received == c["received_ns"] and row["outcome_ns"] == c["end_ns"], "wrong ticket")
    if singles:
        exact([a, b, opened, signal, due, trigger, route, outcome],
              [None, None, None, None, None, "direct", "alone", "direct"], "unexpected alone state")
        timeline(reply, c["begin_ns"])
        phase = "alone"
    else:
        demand(opened == a["opened_ns"], "wrong admission clock")
        timeline(start, a["enqueued_ns"], b["enqueued_ns"], a["received_ns"], opened, signal, submit)
        timeline(a["return_ns"], b["received_ns"])
        timeline(b["return_ns"], end)
        if mode == "deadline":
            demand(trigger == "deadline" and due == opened + value * 1_000_000, "deadline mismatch")
            timeline(due, submit)
        else:
            demand(due is None, "spurious timer")
            if value <= len(a["ids"]):
                demand(trigger == "token", "lost token signal")
                next_event = a["token_times_ns"][value] if value < len(a["ids"]) else a["native_end_ns"]
                timeline(a["callback_times_ns"][value-1], signal, next_event)
            else:
                demand(trigger == "missed", "unreported missed arrival")
                timeline(a["return_ns"], signal, b["received_ns"])
        service = [check_agent(job, n, cap, width, c if route == name else None)
                   for job, name in ((a, "agent_a"), (b, "agent_b"))]
        if route in ("agent_a", "agent_b"):
            demand(outcome == "served", "missing original ticket")
            phase = service[0 if route == "agent_a" else 1]
        else:
            demand(route in ("before_b", "after_b") and outcome == "deferred", "unknown fallback")
            timeline(received, row["outcome_ns"], reply, c["received_ns"])
            timeline(a["polls"][-1]["at_ns"], received)
            demand(received <= b["opened_ns"] or received >= b["polls"][-1]["at_ns"],
                   "unexplained off-window response")
            if route == "before_b":
                timeline(a["return_ns"], c["received_ns"], c["return_ns"], b["received_ns"])
            else:
                timeline(b["return_ns"], c["received_ns"])
            phase = "deferred"
    return dict(status="verified", route=route, trigger=trigger, disposition=outcome, phase=phase,
                native_resume=phase == "decode", delivered_ids=sum(len(jobs[i]["ids"]) for i in slots),
                peak_required_kv_bytes=max(jobs[i]["admission"]["required"] for i in slots),
                peak_mlx_bytes=row["peak_mlx_bytes"], prior_32k_a_miss=n == 32704 and not singles)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--refs", required=True, type=Path, help="Pinned stop-N folder")
    parser.add_argument("--run", required=True)
    parser.add_argument("--ack", action="store_true")
    args = parser.parse_args()
    raw = args.trace.read_bytes()
    lines = raw.splitlines()
    if args.ack:
        demand(lines and lines.pop() == b"ready", "missing receipt")
    demand(len(lines) == 1, "expected exactly one JSON record")
    row = json.loads(lines[0], object_pairs_hook=unique)
    report = verify(row, references(args.refs, row["n"]), args.run)
    report["trace_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
