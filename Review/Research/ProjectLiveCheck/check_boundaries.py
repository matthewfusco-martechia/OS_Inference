"""Offline replay of equal-warm, first-chunk prompt scheduling trials."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import FunctionType


COMMON = Path(__file__).with_name("check_warm.py")
if sha256(COMMON.read_bytes()).hexdigest() != "39112c576a3025dea325015d400de665ce0ebf75e93d152d199924d7a4d14411":
    raise ValueError("changed warm checker")
W = runpy.run_path(str(COMMON))
I = W["I"]  # check_warm.py also pins check_interactive.py.
references, unique, demand, keys, exact, timeline = (
    W[k] for k in ("references", "unique", "demand", "keys", "exact", "timeline"))
PREFIX = b"PROJECT_BOUNDARIES "
FIRST = [41] + [code for i in range(39) for code in (42 + i, i + 1)]


def parse(raw):
    if isinstance(raw, str):
        raw = raw.encode()
    demand(type(raw) is bytes and raw.startswith(PREFIX) and raw.endswith(b"\n")
           and raw.count(b"\n") == 1, "expected exactly one boundary receipt")
    return json.loads(raw[len(PREFIX):], object_pairs_hook=unique)


def check_agent(job, n, cap, width, chat, witness):
    start = cap if job["slot"] == 1 else 0
    ends = [min(n - 1, i + width) for i in range(start, n - 1, width)]
    plan = [(ends[0], code) for code in FIRST]
    plan.extend((end, layer) for end in ends[1:] for layer in range(1, 40))
    plan.extend([(n, 40), (n, 0)])
    polls = job["polls"]
    demand(type(polls) is list and 1 <= len(polls) <= len(plan), "wrong poll count")
    for observed, pair in zip(polls, plan):
        keys(observed, "rows layer at_ns")
        exact([observed["rows"], observed["layer"]], pair, "missing or reordered opportunity")
    timeline(job["begin_ns"], job["opened_ns"], *(p["at_ns"] for p in polls), strict=True)

    keys(witness, "slot start end captured evaluated stages pickup completed_ns")
    stages = FIRST[:len(polls)]
    early = len(polls) <= len(FIRST)
    claim = stages[-1] if early and chat is not None else None
    target = dict(slot=job["slot"], start=start, end=ends[0], stages=stages,
                  captured=39, evaluated=sum(code >= 42 for code in stages), pickup=claim)
    exact({k: witness[k] for k in target}, target, "wrong gate counts, range or receipt")
    completion = witness["completed_ns"]
    if early:
        demand(chat is not None, "missing continuation or foreground")
        timeline(job["resume_ns"], completion, job["first_ns"])
    else:
        timeline(polls[len(FIRST) - 1]["at_ns"], completion, polls[len(FIRST)]["at_ns"])

    last = polls[-1]
    layer = last["layer"]
    if chat is None:
        demand(len(polls) == len(plan) and job["resume_ns"] is None, "unaccounted interruption")
    else:
        previous = polls[-2]["at_ns"] if len(polls) > 1 else job["opened_ns"]
        timeline(previous, chat["received_ns"], chat["begin_ns"])
        exact(last["at_ns"], chat["begin_ns"], "pickup is not the first eligible poll")
        timeline(chat["return_ns"], job["resume_ns"], job["native_end_ns"])
        if layer != 0:
            timeline(job["resume_ns"], job["first_ns"])

    # The depth-two contract still applies to the entire continuation,
    # including a real terminal stop during drain or a very late pickup.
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
    if req is None:
        demand(k == len(times) and detected is None and resumed is None, "spurious continuation")
        if chat is not None and layer == 0:
            if k > 1:
                timeline(calls[-2], chat["received_ns"])
            return "terminal"
        return "prompt_ready" if layer == 40 else "prefill" if layer else None
    demand(chat is not None and layer == 0 and type(req) is int and 1 <= req < len(times),
           "unproved dynamic request")
    exact(k, 1 if req == 1 else req + 1, "not the ordinary depth-two drain")
    if req > 1:
        timeline(calls[req-2], chat["received_ns"])
    timeline(chat["received_ns"], detected)
    timeline(calls[req-1], detected, *times[req:k], drain, chat["begin_ns"])
    if k == len(times):
        demand(resumed is None, "resume after stop")
        return "terminal"
    timeline(job["resume_ns"], resumed, times[k])
    return "decode"


def verify(event, refs, label, marker, arm):
    """Replay parsed sender_study records using pinned independent natural controls."""
    demand(arm in ("base", "fine"), "invalid arm")
    keys(marker, "schema run n mode value ring preload before after decoders arm boundaries")
    exact([marker["arm"], marker["ring"]], [arm, "two"], "wrong scheduling choice")
    payload = dict(marker)
    frames = payload.pop("boundaries")
    payload.pop("arm")
    active = arm == "fine" and event["mode"] != "alone"
    demand(type(frames) is list and len(frames) == (2 if active else 0), "unexpected boundary evidence")
    validator = W["verify"]
    checked = []
    if active:
        # Preserve every clock, job and output in the original event. Only
        # the two agent poll schedules differ from the pinned warm checker.
        def visit(job, n, cap, width, chat):
            slot = len(checked)
            demand(slot < 2 and job["slot"] == slot, "duplicate poll schedule")
            checked.append(slot)
            return check_agent(job, n, cap, width, chat, frames[slot])

        original = I["verify"]
        complete = FunctionType(original.__code__, dict(original.__globals__, check_agent=visit))
        validator = FunctionType(validator.__code__, dict(validator.__globals__, I=dict(I, verify=complete)))
    report = validator(event, refs, label, payload, "two")
    demand(len(checked) == len(frames), "unverified prompt event")
    claimed = [f["pickup"] for f in frames if f["pickup"] is not None]
    demand(len(claimed) <= 1, "multiple pickups")
    if claimed:
        demand(event["disposition"] == "served" and report["phase"] == "prefill", "replaced receipt")
        exact([event["received_ns"], event["outcome_ns"]],
              [event["chat"]["received_ns"], event["chat"]["end_ns"]], "lost original request")
    code = claimed[0] if claimed else None
    report.update(arm=arm, pickup_layer=code, extra_pickup=code is not None and code >= 41)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path)
    p.add_argument("--stderr", type=Path, required=True)
    p.add_argument("--refs", type=Path, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--arm", choices=("base", "fine"), required=True)
    args = p.parse_args()
    raw = args.trace.read_bytes().splitlines()
    demand(len(raw) == 2 and raw[1] == b"ready", "expected one trace and final ACK")
    event = json.loads(raw[0], object_pairs_hook=unique)
    result = verify(event, references(args.refs, event["n"]), args.run, parse(args.stderr.read_bytes()), args.arm)
    print(json.dumps(result, sort_keys=True))
