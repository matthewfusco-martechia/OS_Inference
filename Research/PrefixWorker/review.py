"""Frozen public synthetic generator and independent worker response verifier."""
from hashlib import sha256
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
C = runpy.run_path(str(HERE.parent/"PrefixComparison/collect.py"))
V = runpy.run_path(str(ROOT/"scripts/project/verify.py"))
W = V["workload"]
ROLES = [(8192, "agent_b")]*4 + [(8192, "edit_before"), (8192, "foreign_scope"),
                                  (32704, "foreign_scope"), (8192, "agent_b")]


def need(test, reason):
    if not test:
        raise ValueError(reason)


def prepare(tokenizer, folder):
    tok = W["tokenizer"](tokenizer)
    manifest, files = W["generate"](tok)
    raw = W["manifest_bytes"](manifest)
    need(sha256(raw).hexdigest() == V["MANIFEST_PIN"] and raw == W["FROZEN"].read_bytes(), "manifest")
    folder.mkdir(mode=0o700)
    for n, name in sorted(set(ROLES) | {(8192, "baseline"), (8192, "chat_short")}):
        path = f"{n}/{name}.json"
        (folder/path).parent.mkdir(mode=0o700, exist_ok=True)
        with (folder/path).open("xb") as sink:
            sink.write(files[path])
    with (folder/"manifest.json").open("xb") as sink:
        sink.write(raw)


def digest(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) and value != "0"*64


def assess(event, case, tok):
    ids = event["ids"]
    need(type(ids) is list and 1 <= len(ids) <= 64
         and all(type(x) is int and 0 <= x < 151936 for x in ids)
         and event["case"] == case["name"] and event["length"] == case["length"]
         and event["prompt_sha256"] == case["sha256"] and event["forced"] is False
         and event["selected_bytes"] == 46080*event["reused"]
         and event["active_tokens"] == case["length"]+len(ids)-1 and digest(event["cache_sha256"]),
         "fixture or active history")
    score = V["score"](tok, ids, case)
    ok = (score["exact"] and score["visible"] and not score["foreign_anywhere"]
          and ids[-1] in V["STOPS"] and not V["STOPS"].intersection(ids[:-1]))
    return dict(event, exact=ok, score=score)


def review(slot, raw, tok, samples, origin, guards):
    need(type(slot) is int and 0 <= slot < len(ROLES) and raw["index"] == slot
         and guards is True and type(origin) is int and origin > 0, "registration")
    n, role = ROLES[slot]
    spec = C["P"]["plan"](n)
    manifest = C["P"]["checked"](W["FROZEN"], V["MANIFEST_PIN"])
    index = {(e["size"], e["name"]): e for e in V["parse"](manifest)["cases"]}
    names = [role, "chat_short"] if role == "agent_b" else [role]
    need(len(raw["events"]) == len(names) and raw["checkpoint"] == spec["checkpoint"], "coverage")
    events = [assess(e, index[n, name], tok) for e, name in zip(raw["events"], names)]
    b = events[0]
    peaks = [raw["memory"][k] for k in ("peak_footprint_bytes", "peak_resident_bytes", "peak_mlx_bytes")]
    need(all(type(x) is int and 0 < x < spec["ceiling"] for x in peaks), "high water")
    start, ready, done = (raw[k] for k in ("setup_begin_ns", "setup_end_ns", "done_ns"))
    need(origin < start < ready <= b["arrival_ns"] < b["end_ns"] <= done, "timeline")
    observed = [C["G"]["observe"](s, C["G"]["independent"]) for s in samples]
    ts = [s["seconds"] for s in samples]
    need(len(ts) >= 2 and ts[0] <= 1.5 and origin + ts[0]*1e9 <= start
         and origin + ts[-1]*1e9 >= done
         and all(0 < y-x <= 1.5 for x, y in zip(ts, ts[1:])), "coverage")
    result = dict(raw, events=events, samples=samples, lifetime_peak=max(peaks[:2]),
                  setup_ns=ready-start, sampled_peak=max(observed), guards=True)
    if role != "agent_b":
        need("donor" not in raw and b["reused"] == 0 and b["reuse_enabled"] is False
             and b["processed"] == n and b["tail_bytes"] == ((n+575)//512)*512*46080
             and b["tail_bytes"] + spec["reserve"] <= spec["limit"], "fresh only")
        if b["exact"]:
            C["clocks"](b, b)
        return result
    auto = slot in (1, 2, 7)
    donor = raw["donor"]
    hit = 6144 if auto else 0
    chat = events[1]
    for event, i in zip(events, (6, 7)):
        C["clocks"](event, C["control"](i))
    need(donor["prompt"] == spec["donor"] and donor["bytes"] == C["DONOR"]
         and digest(donor["digest"]) and ready <= donor["begin_ns"] < donor["end_ns"]
         <= donor["checked_ns"] <= b["arrival_ns"], "donor")
    need(raw["mode"] == ("auto" if auto else "fresh") and raw["grant"] == 6144
         and b["reuse_enabled"] is auto and b["reused"] == hit and b["processed"] == n-hit
         and b["tail_bytes"] == (8704-hit)*46080
         and raw["reserved"] == C["DONOR"]+b["tail_bytes"]+spec["reserve"]
         and raw["boundary"] in ([8191] if auto else [2048, 4096, 6144, 8191])
         and chat["arrival_ns"] == b["arrival_ns"]+250_000_000 and chat["reused"] == 0
         and chat["processed"] == 128 and chat["reuse_enabled"] is False
         and chat["tail_bytes"] == 512*46080 and chat["end_ns"] <= b["first_ns"], "service")
    need(raw.get("cancelled") == (b["ids"][:4] if slot == 7 else None), "cancel")
    for event in events:
        for k in ("arrival_ns", "first_ns", "last_ns", "visible_ns", "end_ns"):
            event[k] -= origin
        event["token_times_ns"] = [t-origin for t in event["token_times_ns"]]
    result["donor"] = dict(donor, verified=True)
    for k in ("begin_ns", "end_ns", "checked_ns"):
        result["donor"][k] -= origin
    result["isolated"] = True
    return result


def fifo_anchors():
    """Archived A then B controls only. Their chat wait includes both agents."""
    result = []
    for i in (10, 12):
        p = C["P"]
        name, pin = p["PINS"][8192]
        root = p["REVIEW"]/"docs/prefill/project-cycle2/evidence"/name
        hashes = V["parse"](p["checked"](root/"index.json", pin))["files"]
        key = f"{i}.json"
        _, b, chat = V["parse"](p["checked"](root/"data"/key, hashes[key]))["events"]
        need(b["service"] == chat["service"] == "fifo" and b["reused"] == (0 if i == 10 else 6144)
             and b["end_ns"] <= chat["first_ns"], "FIFO")
        for e, j in zip((b, chat), (6, 7)):
            ref = C["control"](j)
            need(e["ids"] == ref["ids"] and e["cache_sha256"] == ref["cache_sha256"], "FIFO drift")
        result.append(i)
    return result
