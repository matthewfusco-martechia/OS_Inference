"""Read-only validator for normalized sender_study records. No launch or advancement API."""
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
BUDGET = HERE
VARIANTS = ("baseline", "moved", "bounded")
N = 24
CAP = 192 << 20
MAXIMUM = 12 << 30
MARKER = b"PROJECT_SERVICE_BUDGET "
FAILURES = ("preflight", "launch", "orphan", "cancelled", "interrupted", "rejected", "postflight")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(raw):
    return sha256(raw).hexdigest()


def source(name, pin):
    file = BUDGET / name
    need(file.resolve() == file and sha(file.read_bytes()) == pin, "source drift")
    return runpy.run_path(str(file))


A = source("audit.py", "5f5a3ee8cd623d50f121ef75a18d8379440ea8345026b72069868ed0e9a8b4f1")
S = source("stage.py", "3152589354f1a164f0407bc85bf7b24bacb6430ec00d5935a0d264fb8935a848")
V = A["pinned"]("Research/ProjectPathCheck/veto.py",
                "1d3bc2baab79bc8a58af58a6def43f2ba41c6bced3e07d39dd0e3f9a43889848")
VIS = A["pinned"]("Research/ProjectVisibleCallback/review.py",
                  "463d47882bc0fb764679a3dc709d97fced781812e687e13eb0ed075fb0e36901")
REG = A["pinned"]("scripts/project/registration.py",
                  "e09097d6a27af97a0d775d0d2e27ab06fe36458e798ee0970708f0b0455516e5")
L, encode, parse = V["L"], V["encode"], REG["parse"]
SELF = sha(Path(__file__).read_bytes())


def command(i):
    """Return (original command tail, outer variant), in preregistered order."""
    need(type(i) is int and 0 <= i < N, "invalid index")
    block, step = divmod(i, 6)
    idle = step // 3 == block % 2
    variant = (VARIANTS if block < 2 else VARIANTS[::-1])[step % 3]
    return (["interactive", f"service32-{i:02}", "alone" if idle else "decode",
             "0" if idle else str((8, 16, 16, 8)[block])], variant)


def options(variant):
    need(variant in VARIANTS, "unknown mode")
    return dict(V["Veto"].options("old" if variant == "baseline" else "recheck"),
                OS_CHAT_SERVICE_BUDGET=variant, OS_PROJECT_COMBINED_ACK="1")


def normalize_marker(raw, spawn_ns):
    """One complete stderr line. The event uses this same monotonic origin."""
    need(type(raw) is bytes and 0 < len(raw) < 1 << 20 and raw.startswith(MARKER) and
         raw.endswith(b"\n") and raw.count(b"\n") == 1 and b"\r" not in raw and
         type(spawn_ns) is int and spawn_ns > 0, "bad marker framing")
    obj = parse(raw[len(MARKER):])
    need(type(obj) is dict, "invalid marker")
    return L["C"]["relative"](obj, spawn_ns)


@lru_cache(maxsize=1)
def parent():
    S["render"]()
    a = A["audit"]()
    need(a["a_wrong_loaded"] == 108 and not a["historical_target_met"] and
         not a["veto_advanced"], "changed historical failures")
    return V["read"](A["EVIDENCE"] / "v-screen-32704-01/data", "plan.json", A["VPLAN"])


def plan(binary):
    p = parse(parent())
    lease = REG["registration"](binary)
    need(p["binary"] != binary and p["inputs"] == lease["inputs_sha256"] and
         p["checkpoint"] == lease["checkpoint_sha256"], "old binary or changed inputs")
    commands, arms = zip(*(command(i) for i in range(N)))
    p.update(study="service-budget", profile="screen", revision=S["NATIVE"], sources=S["OUTPUT"],
             commands=list(commands), arms=list(arms), options={a: options(a) for a in VARIANTS},
             binary=binary, marker=MARKER.decode(), validator=SELF, cache_limit_bytes=CAP,
             parent_plan=A["VPLAN"], parent_registry=A["VSTAMP"],
             purpose="32K one-hint and receiver-cache diagnostics only. Preserve incorrect A.")
    return p


def _registered(binary, pin):
    p = plan(binary)
    need(pin == sha(encode(p)), "wrong registration")
    return p


def _ints(*values):
    return all(type(x) is int and 0 <= x < 1 << 63 for x in values)


def receiver(event, joined, marks, variant):
    """Require marks exactly where the native service joins and resumes on A."""
    need(type(joined) is bool and type(marks) is list, "receiver fields")
    route = event["route"]
    if route in ("alone", "agent_b", "after_b"):
        need(not joined, "invalid producer join")
    if route == "before_b":
        need(joined, "missing early disposition")
    a, b = event["agent_a"], event["agent_b"]
    if joined:
        need(event["reply_ns"] <= b["received_ns"], "join before reply")
    applicable = joined and route == "agent_a" and a["native_resume_ns"] is not None
    if not applicable:
        need(not marks, "unauthorized limit window")
        return None
    need(event["disposition"] == "served" and event["chat"]["reused"] == 0 and
         b["reused"] == 30660 and len(marks) == 6, "receiver exposure")
    original = marks[0]["limit"]
    selected = min(CAP, original) if variant == "bounded" else original
    peak = 0
    for m, phase in zip(marks, (0, 1, 30, 39, 40, 41), strict=True):
        need(set(m) == {"phase", "at_ns", "limit", "active", "cached", "peak"}
             and _ints(*m.values()) and m["phase"] == phase and
             m["limit"] == (original if phase in (0, 41) else selected) and
             0 < m["active"] <= m["peak"] <= event["peak_mlx_bytes"] and
             m["peak"] >= peak, "limit, phase or allocator drift")
        peak = m["peak"]
    start, set_at, p30, p39, end, restored = (m["at_ns"] for m in marks)
    polls = {p["layer"]: p["at_ns"] for p in b["polls"]}
    need(max(event["reply_ns"], a["return_ns"], event["chat"]["return_ns"]) <= start
         < set_at <= b["received_ns"] < polls[30] <= p30 < polls[31] < polls[39] <= p39
         < polls[40] < b["return_ns"] <= end < restored <= event["end_ns"],
         "receiver clock order")
    # No threshold on cached bytes. The allocator can defer reuse-limit enforcement.
    return dict(original=original, selected=selected, exposure=original > selected,
                cached_at_30=marks[2]["cached"], cached_at_39=marks[3]["cached"])


def moved_a(event, decoder, log):
    """A-specific changed mask. Reconstruct from verified deliveries, never from alleged counts."""
    a = event["agent_a"]
    k = a["drained_ordinal"]
    requested = a["requested_ordinal"]
    drop = requested is not None
    need(decoder["depth"] == 1 and decoder["accepting"] is True and
         (not drop or (event["route"] == "agent_a" and requested == k >= event["value"]
                       and a["native_resume_ns"] is not None)), "unexpected A route")
    initial, resumed = (decoder[s]["submitted"] for s in ("initial", "resumed"))
    count = initial + resumed + int(drop)
    need(set(log) == {"attempted", "committed", "discarded", "steps"} and
         encode([log[k] for k in ("attempted", "committed", "discarded")]) ==
         encode([count, count-int(drop), int(drop)]) and type(log["steps"]) is list and
         len(log["steps"]) == count <= a["limit"], "command counts")
    previous, discarded = 0, None
    for i, step in enumerate(log["steps"]):
        lost = i == initial and drop
        resumed_step = i >= initial + int(drop)
        local = i - initial - int(drop) if resumed_step else i
        ordinal = (k if resumed_step else 1) + local
        delivered = k + max(0, local-1) if resumed_step else ordinal
        gate = not resumed_step and ordinal > 1
        end_key = "discarded_ns" if lost else "committed_ns"
        identity = ("ordinal", "step", "resumed", "rechecked")
        need(set(step) == set(identity + ("attempt_ns", "encoded_ns", end_key)) and
             encode([step[k] for k in identity]) == encode([ordinal, local, resumed_step, gate]),
             "wrong prediction cursor or hint mask")
        start, ready, end = (step[key] for key in ("attempt_ns", "encoded_ns", end_key))
        need(_ints(start, ready, end) and
             max(previous, a["callback_times_ns"][delivered-1]) <= start < ready <= end and
             (not resumed_step or a["native_resume_ns"] <= start), "command chronology")
        if lost:
            need(gate and event["received_ns"] <= a["requested_ns"] and
                 ready <= a["requested_ns"] <= end <= a["drained_ns"], "false discard")
            discarded = step
        else:
            need(delivered < len(a["ids"]) and end <= a["token_times_ns"][delivered] and
                 (not gate or event["received_ns"] >= ready), "commit across pending receipt")
        previous = end
    return discarded


def turn(p, event, marker, cmd, arm, ack):
    warm = deepcopy(marker)
    need(warm.pop("variant") == arm and warm.pop("arm") == options(arm)["OS_PROJECT_VETO"],
         "wrong variant")
    joined, marks = warm.pop("joined_before_b"), warm.pop("receiver")
    logs = [(d.pop("veto"), d.pop("hints")) for d in warm["decoders"]]
    row = V["Warm"].verify((REG,), p, event, warm, cmd, "one", ack)
    for i, name in enumerate(("agent_a", "agent_b", "chat")):
        job = event[name]
        if job is not None:
            VIS["first_digit"](job, i, p["controls"][i], False)
    VIS["chat_clocks"](event["chat"], event, row, False)
    window = receiver(event, joined, marks, arm)
    dropped = None
    for d, (log, hints) in zip(warm["decoders"], logs, strict=True):
        slot = d["slot"]
        j = event[("agent_a", "agent_b")[slot]]
        need(_ints(hints) and hints == (j["requested_ordinal"] or len(j["ids"])-1), "hint count")
        if slot == 0 and arm != "baseline":
            dropped = moved_a(event, d, log)
        else:
            V["validate_steps"](event, d, log, "old")
    hit = bool(dropped and dropped["ordinal"] == event["value"] and
               dropped["attempt_ns"] <= event["received_ns"] <= dropped["encoded_ns"])
    a, b = event["agent_a"], event["agent_b"]
    loaded = row["mode"] == "decode"
    timing = dict(pickup_to_visible_ns=event["chat"]["visible_ns"]-event["chat"]["begin_ns"])
    need(row["submit_ns"] == row["queue_ns"] + timing["pickup_to_visible_ns"] and
         row["intended_ns"] == row["overshoot_ns"] + row["submit_ns"], "user wait drift")
    if loaded and a["requested_ns"] is not None:
        spans = [event["submit_ns"], event["received_ns"], a["requested_ns"],
                 a["drained_ns"], event["chat"]["begin_ns"]]
        need(spans == sorted(spans) and spans[-1]-spans[0] == row["queue_ns"], "bad drain")
        timing["queue_parts_ns"] = [y-x for x, y in zip(spans, spans[1:])]
    counts = {k: sum(log[k] for log, _ in logs) for k in ("attempted", "committed", "discarded")}
    need(row["task_exact"] == ({"agent_a": False, "agent_b": True, "chat": True}
                               if loaded else {"chat": True}), "quality drift")
    return dict(row, receiver=window, joined=joined, hit=hit, timing=timing, counts=counts,
                hints=[n for _, n in logs],
                detected=a["requested_ordinal"] if loaded else None,
                a_latency_ns=a["return_ns"]-a["enqueued_ns"] if loaded else None,
                b_work_ns=b["return_ns"]-b["begin_ns"] if loaded else None)


def _one(i, item, p, pin):
    cmd, arm = command(i)
    t = item["trace"]
    need(set(item) == L["BRANCH_FIELDS"] and set(t) == L["H"]["TRACE"] and
         _ints(item["index"]) and item["index"] == i and item["arm"] == arm and item["pin"] == pin,
         "launch mismatch")
    event, = item["events"]
    start, end, ack, elapsed, before, after = (item[k] for k in
        ("started_ns", "ended_ns", "ack_ns", "elapsed_ns", "swap_before", "swap_after"))
    need(_ints(start, end, ack, elapsed, before, after) and before == after and
         0 < start < end and 0 < event["audited_ns"] <= ack < elapsed <= 640 * 10**9 and
         t["power_start"] == t["power_end"] == "AC Power" and t["elapsed_s"] == elapsed*1e-9 and
         t["wall_s"] == (end-start)*1e-9 and not t["missed"], "coverage, clock or swap")
    proc = REG["classic"]["process"](t, cmd, p["binary"], event["audited_ns"]*1e-9)
    L["R"]["check_held"](t, event["audited_ns"], ack)
    proc.update(L["R"]["coverage"](t, event, ack))
    task = turn(p, event, item["marker"], cmd, arm, ack)
    row = dict(proc, **task, arm=arm)
    need(all(_ints(row[k]) and 0 < row[k] < MAXIMUM for k in V["PEAKS"]), "peak breach")
    return row


def verify_one(index, normalized_item, *, binary, pin):
    return _one(index, normalized_item, _registered(binary, pin), pin)


def comparison(rows):
    """Called only after all 24 records passed the per-request and registration checks."""
    def panel(arm, mode):
        a = [r for r in rows if r["arm"] == arm and r["mode"] == mode]
        need(len(a) == 4, "unmatched arms")
        return a

    def differences(ref, trial):
        diff = {}
        for mode in ("alone", "decode"):
            x, y = (panel(a, mode) for a in (ref, trial))
            diff[mode] = {k: max(r[k] for r in y)-max(r[k] for r in x) for k in V["PEAKS"]}
        return diff

    keys = ("queue_ns", "intended_ns", "submit_ns")
    def compare(ref, trial):
        base, test = (panel(a, "decode") for a in (ref, trial))
        pairs = list(zip(base, test, strict=True))
        wins = [i for i, (x, y) in enumerate(pairs) if y["hit"] and x["detected"] is not None
                and x["detected"] > y["value"] and all(x[k] > y[k] for k in keys)]
        net = {k: sum(x[k]-y[k] for x, y in pairs) for k in keys}
        overhead = ("a_latency_ns", "b_work_ns", "background_ns", "finish_ns", "service_ns")
        progress = all(y[k]*100 <= x[k]*103 for x, y in pairs for k in overhead)
        idle = all(sum(r[k] for r in panel(trial, "alone"))*100 <=
                   sum(r[k] for r in panel(ref, "alone"))*101
                   for k in ("submit_ns", "intended_ns", "finish_ns", "service_ns"))
        changes = differences(ref, trial)
        safe = all(d <= 0 for scope in changes.values() for d in scope.values())
        order = [max(r["sampled_peak_bytes"] for r in test[i:i+2]) -
                 max(r["sampled_peak_bytes"] for r in base[i:i+2]) for i in (0, 2)]
        eligible = all(r["on_time_service"] and r["phase"] == "decode" and r["native_resumed"]
                       and r["receiver"] is not None for r in base+test)
        timing = (len(wins) >= 3 and {i//2 for i in wins} == {0, 1} and
                  {test[i]["value"] for i in wins} == {8, 16} and min(net.values()) >= 80_000_000
                  and all(r["queue_ns"] <= A["GOAL"] for r in test))
        return dict(peak_delta_bytes=changes, ordered_loaded_delta_bytes=order,
                    no_rise=safe, progress=progress, idle=idle, fully_exposed=eligible,
                    genuine_wins=wins, total_savings_ns=net, timing=timing)

    result = dict(moved_vs_baseline=compare("baseline", "moved"),
                  bounded_vs_baseline=compare("baseline", "bounded"),
                  bounded_vs_moved=compare("moved", "bounded"))
    loaded = [r for r in rows if r["mode"] == "decode"]
    windows = [r["receiver"] for r in loaded]
    comparable = (all(w is not None for w in windows) and
                  len({w["original"] for w in windows}) == 1 and
                  all(r["receiver"]["exposure"] == (r["arm"] == "bounded") for r in loaded))
    guard = all(all(d[k] for k in ("no_rise", "idle", "progress", "fully_exposed"))
                for d in result.values())
    timing = all(result[k]["timing"] for k in ("moved_vs_baseline", "bounded_vs_baseline"))
    reduced = all(max(result[k]["ordered_loaded_delta_bytes"]) < 0
                  for k in ("bounded_vs_baseline", "bounded_vs_moved"))
    return dict(contrasts=result, applied_and_matched=comparable,
                descriptive_guards=guard and timing and reduced and comparable)


def review(items, *, binary, pin, terminal_failure=None):
    p = _registered(binary, pin)
    need(type(items) is list and len(items) <= N, "invalid run count")
    if terminal_failure is not None:
        f = terminal_failure
        need(type(f) is dict and set(f) == {"index", "status", "receipt_sha256"} and
             _ints(f["index"]) and f["index"] == len(items) < N and f["status"] in FAILURES and
             L["H"]["receipt"](f["receipt_sha256"]), "wrong terminal")
    rows, seen, prior, swaps = [], set(), 0, None
    for i, item in enumerate(items):
        row = _one(i, item, p, pin)
        sig = sha(encode(item["trace"]["samples"]))
        need(sig not in seen and item["started_ns"] > prior and
             (swaps is None or item["swap_before"] == swaps), "duplicate, overlap or swap gap")
        seen.add(sig)
        rows.append(row)
        prior, swaps = item["ended_ns"], item["swap_after"]
    status = "stopped" if terminal_failure else "complete" if len(rows) == N else "prefix"
    # A safety failure is never sorted out of the cohort. A historical quality miss
    # remains charged even when the entire matched timing comparison is successful.
    summary = L["summary_common"](rows, 32704, "screen") if rows else dict(processes=0)
    summary.pop("eligible", None)
    summary.update(advance=False, release_qualified=False, paired_p95_established=False,
                   all_correct_gate=False, agent_a_wrong=sum(r["mode"] == "decode" for r in rows),
                   warmup_ids=sum(r["warmup_ids"] for r in rows), outstanding=N-len(rows))
    if status == "complete":
        need((summary["loaded"], summary["standalone"], summary["matched_active_states"],
              summary["correct_chats"], summary["delivered_ids"], summary["warmup_ids"],
              summary["all_correct"]) == (12, 12, 48, 24, 756, 168, 36), "incorrect totals")
        summary.update(comparison(rows))
    return dict(schema=1, pin=pin, status=status, failure=terminal_failure, summary=summary, runs=rows)


def package(items, *, binary, pin, terminal_failure=None):
    """Return canonical files in memory only. The supervisor must retain raw failures separately."""
    result = review(items, binary=binary, pin=pin, terminal_failure=terminal_failure)
    need(result["status"] != "prefix", "cannot seal an open prefix")
    payload = {f"{i:02}.json": encode(r) for i, r in enumerate(items)}
    if terminal_failure:
        payload["stop.json"] = encode(terminal_failure)
    proof = encode(result)
    registry = dict(schema=1, pin=pin, files={k: sha(v) for k, v in payload.items()},
                    report_sha256=sha(proof))
    return {**payload, "plan.json": encode(plan(binary)), "verified.json": proof,
            "registry.json": encode(registry)}


def replay(folder, *, binary, pin, stamp):
    """Explicit pinned sealed input only. No live attestation or dispatch."""
    d = Path(folder).absolute()
    need(d.resolve() == d and d.is_dir(), "not a physical evidence directory")
    files = {}
    for path in d.iterdir():
        name = path.name
        need(re.fullmatch(r"(plan|verified|registry|stop|0[0-9]|1[0-9]|2[0-3])\.json", name) and
             not path.is_symlink() and path.is_file() and path.stat().st_nlink == 1 and
             path.stat().st_size <= 2**22, "unexpected evidence entry")
        files[name] = path.read_bytes()
    need(sha(files["registry.json"]) == stamp and sha(files["plan.json"]) == pin and
         files["plan.json"] == encode(_registered(binary, pin)), "external pin mismatch")
    index = parse(files["registry.json"])
    need(set(files) == set(index["files"]) | {"registry.json", "verified.json", "plan.json"} and
         all(sha(files[key]) == digest for key, digest in index["files"].items()) and
         sha(files["verified.json"]) == index["report_sha256"], "file digest mismatch")
    rows = [parse(files[k]) for k in sorted(files) if k[0].isdigit()]
    failure = parse(files["stop.json"]) if "stop.json" in files else None
    need(files == package(rows, binary=binary, pin=pin, terminal_failure=failure), "noncanonical replay")
    return parse(files["verified.json"])
