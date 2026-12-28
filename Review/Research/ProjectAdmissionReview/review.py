"""Read only the two sealed combined smoke studies. No engine, weights or tokenizer."""
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2] / "docs/prefill/project-cycle2/evidence"
SEALS = {
    8192: "c637d3765b8ee196ee8a838a1431ee1439499c410db15d327117e437f57f5516",
    32704: "1b664e8e77a9711f4393c59761f037bf63887ed9b365628a9af52cf5d3cf61c5",
}
MIB, GIB = 1 << 20, 1 << 30
ROW = 40 * 8 * 2 * (64 + 4 + 4)
LIMIT, RESERVE = 2560 * MIB, 2560 * ROW
PUBLIC = {8192: 6144, 32704: 30660}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(root, name, expected):
    path = root / name
    require(path.resolve() == path and path.is_file(), "unrecognized input")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, "changed " + name)
    return json.loads(raw)


def evidence(n):
    root = ROOT / f"c-smoke-{n}-01/data"
    registry = read(root, "registry.json", SEALS[n])
    plan = read(root, "plan.json", registry["pin"])
    report = read(root, "verified.json", registry["report_sha256"])
    require(plan["source_revision"] == "17f588fd5390862e688b91859d83eeaf2ef7096e" and
            plan["n"] == report["n"] == n and plan["limit"] == LIMIT and plan["reserve"] == RESERVE
            and plan["max_tokens"] == 64 and report["pin"] == registry["pin"] and
            report["profile"] == "smoke" and report["complete"] and report["verified"] == 14,
            "wrong study")
    rows = []
    for i in range(14):
        name = f"{i:02}.json"
        row = read(root, name, registry["files"][name])
        require(row["index"] == i and row["pin"] == registry["pin"] and
                row["trace"]["command"] == plan["commands"][i], "wrong receipt")
        rows.append(row)
    return rows, report["runs"]


def alloc(rows):
    # 16 KiB pages / (8 heads * 4 scale bytes) = 512 public rows.
    # Private tensors use the same row alignment in this host.
    return ((rows + 511) // 512) * 512 * ROW


def claim(count, held, shared=0, create=False, chat=False, paused=0):
    prefix = alloc(shared) if create else 0
    chunk = 2048 * ROW if create else 0
    tail = alloc(count + 64 - shared)
    extra = prefix + max(chunk, tail)
    peak = held + paused + extra
    return dict(candidate=prefix, chunk=chunk, tail=tail, extra=extra, held=held+paused,
                paused=paused, peak=peak, required=peak + (0 if chat else RESERVE),
                limit=LIMIT, reserve=RESERVE, page=16384, shared_rows=shared)


def samples(row):
    trace = row["trace"]
    require(not trace["missed"] and row["swap_before"] == row["swap_after"] and
            trace["swapouts"] == 0, "incomplete memory observations")
    series = []
    for sample in trace["samples"]:
        total, mapped = (sample["rows"][k] for k in ("TOTAL", "mapped file"))
        for c in (total, mapped):
            require(c["resident_bytes"] == c["dirty_bytes"] - c["swapped_or_compressed_bytes"]
                    + c["clean_bytes"] + c["reclaimable_bytes"], "resident columns differ")
        adjusted = total["resident_bytes"] + max(0, mapped["wired_bytes"]-mapped["resident_bytes"])
        series.append((round(sample["seconds"]*1e9), max(adjusted, total["wired_bytes"]),
                       mapped["wired_bytes"]))
    require(max(v for _, v, _ in series) == trace["sampled_peak_bytes"], "wrong sampled peak")
    return series


def analyze(n, rows, reports, i):
    row, checked = rows[i], reports[i]
    a, b, chat = events = row["events"]
    priority, reuse = a["priority"], a["share"]
    shared = PUBLIC[n] if reuse else 0
    ticket = alloc(chat["length"] + 64)
    qa = claim(n, 0, shared, create=reuse)
    seed = qa["candidate"] + qa["tail"]
    prior_ticket = ticket if priority else 0
    qb = claim(n, seed + prior_ticket, shared)
    denied = qb["required"] > LIMIT
    defer = a["deferral"]
    require(denied == (defer is not None) == checked["deferred"], "unexpected deferral")
    series = samples(row)

    def count(start, end):
        return sum(start <= t <= end for t, _, _ in series)

    def phase(t):
        for j in (chat, a, b):
            if j["start_ns"] <= t <= j["end_ns"]:
                return j["case"]
        return "outside_turn"

    def state(r):
        return dict(active_tokens=r["active_tokens"], cache_sha256=r["cache_sha256"])

    prior = {"0": state(a), **({"2": state(chat)} if priority else {})}
    refusal = None
    if denied:
        require(not reuse and defer["admission"] == qb and defer["callbacks"] == 0 and
                defer["before"] == defer["after"] == prior, "denial mutated state")
        prior.pop("0")
        require(defer["retained"] == prior and a["end_ns"] <= defer["start_ns"] <=
                defer["end_ns"] <= defer["release_ns"] <= defer["released_ns"] <= b["start_ns"],
                "wrong release or retry")
        prior_sample = max(x for x in series if x[0] < defer["release_ns"])
        next_sample = min(x for x in series if x[0] > defer["released_ns"])
        refusal = dict(required_mib=qb["required"]/MIB, released_capacity_mib=seed/MIB,
                       still_held_mib=prior_ticket/MIB, callbacks=defer["callbacks"],
                       release_ms=(defer["released_ns"]-defer["release_ns"])/1e6,
                       between_agents_ms=(b["start_ns"]-a["end_ns"])/1e6,
                       samples_during_release=count(defer["release_ns"], defer["released_ns"]),
                       samples_after_release_before_retry=count(defer["released_ns"], b["start_ns"]),
                       neighboring_samples=[dict(phase=phase(t), estimated_gib=v/GIB,
                           mapped_wired_gib=w/GIB, relative_to_release_ms=(t-defer["release_ns"])/1e6)
                           for t, v, w in (prior_sample, next_sample)])
        qb = claim(n, prior_ticket)

    b_kept = qb["held"] + qb["tail"]
    qt = claim(chat["length"], 0 if priority else b_kept, chat=True,
               paused=qa["extra"] if priority else 0)
    keep = (seed + prior_ticket, b_kept, ticket if priority else b_kept + ticket)
    final = dict(prior, **{"1": state(b), "2": state(chat)})
    for slot, (turn, q, allocated) in enumerate(zip(events, (qa, qb, qt), keep, strict=True)):
        original, = rows[slot + (0 if a["forced"] else 3)]["events"]
        require(turn["slot"] == slot and turn["final"] == final and turn["deferral"] == defer and
                turn["reused"] == (shared if slot == 1 else 0) and
                turn["ids"] == original["ids"] and state(turn) == state(original) and
                turn["active_tokens"] == turn["length"] + len(turn["ids"]) - 1,
                "private state mismatch")
        require(turn["admission"] == q and q["required"] <= LIMIT and
                turn["allocated_bytes"] == allocated, "wrong reservation or committed capacity")
    if a["contract"]:
        tx = a["contract"]
        require(tx["before"] == tx["after"] == prior and tx["ids"] == b["ids"][:4] and
                tx["removals"] == 1 and tx["revoked_calls"] == 3, "rollback or revocation failed")
    capacity = keep[1 if priority else 2]
    unique = (sum(x["active_tokens"] for x in final.values()) - shared) * ROW
    required = max(q["required"] for q in (qa, qb, qt))
    visible = chat["visible_ns"] - chat["arrival_ns"]
    peak_time, peak, _ = max(series, key=lambda x: x[1])
    require(unique <= capacity == checked["retained"] and required == checked["required"] and
            visible == checked["ticket_ns"] and peak == checked["sampled_peak_bytes"], "report drift")
    return dict(index=i, trigger=a["trigger"], forced=a["forced"], sharing=reuse, priority=priority,
                visible_chat_ms=visible/1e6, chat_samples=count(chat["start_ns"], chat["end_ns"]),
                sampled_peak_gib=peak/GIB, sampled_peak_phase=phase(peak_time),
                mlx_peak_gib=max(t["peak_mlx_bytes"] for t in events)/GIB,
                audited_slots=sorted(final), revoked_after_audit=bool(a["contract"]),
                active_unique_mib=unique/MIB, capacity_at_audit_mib=capacity/MIB,
                prefix_mib=qa["candidate"]/MIB, creation_chunk_mib=qa["chunk"]/MIB,
                agent_tail_mib=qa["tail"]/MIB, paused_for_chat_mib=qt["paused"]/MIB,
                chat_required_mib=qt["required"]/MIB, chat_tail_mib=ticket/MIB,
                max_admitted_kv_mib=max(q["peak"] for q in (qa, qb, qt))/MIB,
                max_admitted_with_reserve_mib=required/MIB, refusal=refusal)


def saving(own, shared):
    require(not own["sharing"] and shared["sharing"] and all(
        own[k] == shared[k] for k in ("priority", "forced", "trigger")), "unmatched service")
    if own["audited_slots"] != shared["audited_slots"] or own["refusal"] or shared["refusal"]:
        return None
    return own["capacity_at_audit_mib"] - shared["capacity_at_audit_mib"]


def third(n, shared):
    """One additional serial agent. No new prefix or private history reuse."""
    require(shared["sharing"] and shared["audited_slots"] == ["0", "1", "2"] and
            not shared["revoked_after_audit"], "expected live A, B and ticket")
    held = int(shared["capacity_at_audit_mib"] * MIB)
    incoming = claim(n, held, PUBLIC[n])
    full = incoming["peak"]
    replace = claim(n, full, PUBLIC[n])
    largest_chat = replace["required"] + RESERVE - int(shared["chat_tail_mib"] * MIB)
    return dict(matching_add_mib=incoming["required"]/MIB,
                retained_three_plus_chat_mib=full/MIB,
                replacing_one_mib=replace["required"]/MIB,
                replacement_with_max_old_chat_mib=largest_chat/MIB,
                unmatched_add_mib=claim(n, held)["required"]/MIB,
                process_peak_known=False, host_supports_three_agents=False)


def review(n):
    rows, reports = evidence(n)
    loaded = [analyze(n, rows, reports, i) for i in range(6, 14)]
    _, _, _, fifo, both, share, priority, _ = loaded
    return dict(n=n, limit_mib=LIMIT/MIB, reserve_mib=RESERVE/MIB, loaded=loaded,
                same_slots_saving_mib=dict(fifo=saving(fifo, share), priority=saving(priority, both)),
                third_agent_plan_only=third(n, both))


if __name__ == "__main__":
    print(json.dumps([review(n) for n in SEALS], indent=2, allow_nan=False))
