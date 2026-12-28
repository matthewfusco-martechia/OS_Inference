"""CPU replay of a warmed interactive run and its post-ACK native receipt."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import runpy


COMMON = Path(__file__).with_name("check_interactive.py")
if hashlib.sha256(COMMON.read_bytes()).hexdigest() != "abd578f87e541e91cf0fad9fc5b2def22e068b735a9ed4884bfa058d9da0576b":
    raise ValueError("wrong interactive verifier")
I = runpy.run_path(str(COMMON))
references, unique, demand, keys, exact, timeline = (
    I[k] for k in ("references", "unique", "demand", "keys", "exact", "timeline"))


def parse(raw):
    """Accept one complete stderr record and no other output."""
    if isinstance(raw, str):
        raw = raw.encode()
    demand(type(raw) is bytes and raw.count(b"\n") == 1 and raw.endswith(b"\n")
           and raw.startswith(b"PROJECT_WARM "), "missing or extra warm receipt")
    return json.loads(raw[len(b"PROJECT_WARM "):], object_pairs_hook=unique)


def single_resume(row, refs, run):
    # Only a depth-one mid-generation pickup has different ordinal semantics
    # from the pinned replay. Validate the original clocks without inserting,
    # reordering or dropping a token to fit a depth-two trace.
    keys(row, I["FIELDS"])
    n, route = row["n"], row["route"]
    width, cap = (2048, 6144) if n == 8192 else (2044, 30660)
    exact([row["schema"], row["width"], row["owner_denied"], row["run"], row["disposition"]],
          [1, width, True, run, "served"], "wrong single-step profile")
    demand(route in ("agent_a", "agent_b"), "continuation outside background")
    jobs = [row[k] for k in ("agent_a", "agent_b", "chat")]
    a, b, chat = jobs
    final = {str(i): I["check_job"](job, i, refs[i], n, cap, route) for i, job in enumerate(jobs)}
    exact(row["final"], final, "wrong resumed state")
    opened, signal, submit, received = (row[k] for k in ("opened_ns", "signal_ns", "submit_ns", "received_ns"))
    exact([opened, submit, received, row["outcome_ns"]],
          [a["opened_ns"], chat["enqueued_ns"], chat["received_ns"], chat["end_ns"]], "ticket substitution")
    timeline(row["clock_ns"], a["enqueued_ns"], b["enqueued_ns"], a["received_ns"], opened,
             signal, submit, received, row["reply_ns"], row["end_ns"], row["audited_ns"])
    timeline(a["return_ns"], b["received_ns"], b["return_ns"], row["end_ns"])
    value, mode = row["value"], row["mode"]
    if mode == "deadline":
        demand(0 <= value <= 120000 and row["trigger"] == "deadline", "bad deadline")
        exact(row["due_ns"], opened + value * 1_000_000, "wrong timer")
        timeline(row["due_ns"], submit)
    else:
        demand(mode == "decode" and 1 <= value <= 64 and row["due_ns"] is None, "wrong trigger")
        if value > len(a["ids"]):
            demand(row["trigger"] == "missed", "missing late signal")
            timeline(a["return_ns"], signal, b["received_ns"])
        else:
            demand(row["trigger"] == "token", "lost token signal")
            following = (a["token_times_ns"] + [a["native_end_ns"]])[value]
            timeline(a["callback_times_ns"][value - 1], signal, following)

    slot = 0 if route == "agent_a" else 1
    I["check_agent"](jobs[1 - slot], n, cap, width, None)
    agent = jobs[slot]
    polls = agent["polls"]
    expected = [(min(i + width, n - 1), j) for i in range(cap if slot else 0, n - 1, width)
                for j in range(1, 40)] + [(n, 40), (n, 0)]
    demand(type(polls) is list and len(polls) == len(expected), "missing poll")
    for event, shape in zip(polls, expected):
        keys(event, "rows layer at_ns")
        exact([event["rows"], event["layer"]], shape, "incorrect poll geometry")
    timeline(agent["begin_ns"], agent["opened_ns"], *(p["at_ns"] for p in polls[:-1]),
             agent["first_ns"], strict=True)
    k = agent["requested_ordinal"]
    demand(type(k) is int and 1 <= k < len(agent["ids"]), "resume outside generation")
    exact([agent["drained_ordinal"], polls[-1]["at_ns"]], [k, chat["begin_ns"]], "wrong pickup")
    timeline(agent["callback_times_ns"][k - 1], agent["requested_ns"], agent["drained_ns"],
             chat["begin_ns"], chat["return_ns"], agent["resume_ns"], agent["native_resume_ns"],
             agent["token_times_ns"][k], agent["callback_times_ns"][-1], agent["native_end_ns"], agent["gate_ns"])
    previous = polls[-2]["at_ns"] if k == 1 else agent["callback_times_ns"][k - 2]
    timeline(previous, received, agent["requested_ns"])
    return dict(status="verified", route=route, trigger=row["trigger"], disposition="served",
                phase="decode", native_resume=True, delivered_ids=sum(len(job["ids"]) for job in jobs),
                peak_required_kv_bytes=max(job["admission"]["required"] for job in jobs),
                peak_mlx_bytes=row["peak_mlx_bytes"], prior_32k_a_miss=n == 32704)


def decoder(job, ring):
    # A foreground claim in prompt processing already closed the window.
    # Each continuing segment starts with the previous segment's final ID.
    accepting = job["polls"][-1]["layer"] == 0
    depth = 1 if ring == "one" and accepting else 2
    delivered, drain = len(job["ids"]), job["drained_ordinal"]
    has_request = job["requested_ordinal"] is not None

    def section(waited, capacity, terminal):
        # A natural stop can discard one already-submitted output only when
        # there was spare room in the limit and a two-entry feedback ring.
        submitted = waited + int(waited > 0 and terminal and capacity == 2 and delivered < job["limit"])
        return dict(submitted=submitted, waited=waited, max_inflight=min(submitted, capacity))

    return dict(slot=job["slot"], accepting=accepting, depth=depth,
                initial=section(drain - 1, depth, not has_request),
                resumed=section(delivered - drain, 2, True))


def verify(row, refs, run, warm, ring):
    """row and warm are parsed objects. refs are the three registered natural controls."""
    keys(row, I["FIELDS"])
    keys(warm, "schema run n mode value ring preload before after decoders")
    n = row["n"]
    demand(type(n) is int and n in I["PINS"] and len(refs) == 3 and type(row["value"]) is int and
           type(run) is str and re.fullmatch("[A-Za-z0-9_-]{1,64}", run) and ring in ("one", "two"),
           "unregistered warm run")
    exact([warm[k] for k in ("schema", "run", "n", "mode", "value", "ring")],
          [1, run, n, row["mode"], row["value"], ring], "wrong receipt binding")
    agents = [] if row["mode"] == "alone" else [row["agent_a"], row["agent_b"]]
    demand(all(type(a) is dict for a in agents), "missing background jobs")
    if ring == "one" and any(job.get("requested_ordinal") is not None for job in agents):
        report = single_resume(row, refs, run)
    else:
        report = I["verify"](row, refs, run)
    exact(warm["decoders"], [decoder(job, ring) for job in agents], "native window accounting mismatch")

    preload = warm["preload"]
    keys(preload, "start_ns first_ns last_ns end_ns reset_ns prompt_sha256 ids active_tokens "
                  "cache_sha256 reused allocated_bytes retained_bytes")
    control = {k: refs[2][k] for k in ("prompt_sha256", "ids", "active_tokens", "cache_sha256")}
    control.update(reused=0, allocated_bytes=512 * 46080, retained_bytes=0)
    exact({k: preload[k] for k in control}, control, "preload parity or reset failed")
    first_job = agents[0] if agents else row["chat"]
    exact(first_job["admission"]["held"], preload["retained_bytes"], "unexpected warm state")
    before, after = warm["before"], warm["after"]
    for snapshot in (before, after):
        keys(snapshot, "at_ns peak_mlx_bytes active_mlx_bytes cache_mlx_bytes footprint_bytes "
                       "peak_footprint_bytes resident_bytes peak_resident_bytes")
        for key, value in snapshot.items():
            demand(type(value) is int and value >= (0 if key == "cache_mlx_bytes" else 1), "invalid bytes or clock")
        for name in ("resident", "footprint"):
            demand(snapshot["peak_" + name + "_bytes"] >= snapshot[name + "_bytes"], "peak below current")
        demand(snapshot["peak_mlx_bytes"] >= snapshot["active_mlx_bytes"], "MLX peak below active")
    for field in ("peak_resident_bytes", "peak_footprint_bytes"):
        demand(after[field] >= before[field], "watermark moved backwards")
    exact(row["peak_mlx_bytes"], after["peak_mlx_bytes"], "inconsistent measured allocator peak")
    timeline(*(preload[k] for k in ("start_ns", "first_ns", "last_ns", "end_ns", "reset_ns")),
             before["at_ns"], row["clock_ns"], strict=True)
    timeline(row["audited_ns"], after["at_ns"])
    report.update(ring=ring, peak_resident_bytes=after["peak_resident_bytes"],
                  peak_footprint_bytes=after["peak_footprint_bytes"], retained_bytes=preload["retained_bytes"])
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path)
    p.add_argument("--warm", type=Path, required=True, help="complete stderr from a successful run")
    p.add_argument("--ring", choices=("one", "two"), required=True)
    p.add_argument("--refs", type=Path, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--ack", action="store_true", help="raw stdout includes ready line")
    args = p.parse_args()
    raw, stderr = args.trace.read_bytes(), args.warm.read_bytes()
    lines = raw.splitlines()
    if args.ack:
        demand(lines and lines.pop() == b"ready", "missing final receipt")
    demand(len(lines) == 1, "expected a single trace")
    row = json.loads(lines[0], object_pairs_hook=unique)
    warm = parse(stderr)
    report = verify(row, references(args.refs, row["n"]), args.run, warm, args.ring)
    report.update(trace_sha256=hashlib.sha256(raw).hexdigest(), warm_sha256=hashlib.sha256(stderr).hexdigest())
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
