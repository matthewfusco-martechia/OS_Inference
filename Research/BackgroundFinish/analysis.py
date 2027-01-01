"""Locate background delays in the two archived combined screens. Offline only."""
from hashlib import sha256
import json
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parents[2]/"Review/docs/prefill/project-cycle2/evidence"
SCREENS = {
    8192: ("c-screen-8192-02", "a561472a7f4b894825c6bf0a6a72b280bab48e1ddfeb8d964e422163e0c876d2"),
    32704: ("c-screen-32704-01", "a2b954d21de9656d00bcdb38a4b188d308161f3f722478ce4c563706d5cd46d9"),
}
STOPS = {151643, 151645}
PARTS = ("before_ticket", "a_after_ticket", "handoff", "second_to_first",
         "second_generation", "remaining_output")


def check(value, message):
    if not value:
        raise ValueError(message)


def checked(path, digest):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == digest, "aggregate drift")
    return json.loads(raw)


def inventory(n):
    name, digest = SCREENS[n]
    root = EVIDENCE/name
    pins = checked(root/"index.json", digest)["files"]

    def get(key):
        return checked(root/"data"/key, pins[key])

    data = get("verified.json")
    check(data["verified"] == 42 and data["complete"] is True and data["n"] == n and
          data["profile"] == "screen" and len(data["runs"]) == 42, "incomplete screen")
    runs = data["runs"]
    events = {}
    for index, run in enumerate(runs):
        row = get(f"{index:02}.json")
        trace = row["trace"]
        check(row["index"] == index and trace["command"] == run["command"], "registration")
        samples = trace["samples"]
        combined = [t["rows"]["TOTAL"]["swapped_or_compressed_bytes"] for t in samples]
        check(len(combined) == run["samples"] > 0 and all(type(x) is int and x >= 0 for x in combined)
              and max(combined) == run["peak_swapped_or_compressed_bytes"]
              and trace["swapouts"] == run["swapouts"] == 0, "sample record")
        events[index] = row["events"]
    return runs, events


def controls(runs, events):
    refs = {}
    for i in range(5, 10):
        item, = events[i]
        key = item["case"]
        check(runs[i]["command"][2:] == ["natural", "0", "0", "alone", key]
              and item["reused"] == 0 and key not in refs, "wrong solo")
        refs[key] = item, runs[i]["tasks"][key]["score"]
    return refs


def split(n, i, run, events, refs):
    a, b, c = events
    switch = run["switches"]
    priority = switch == "11"
    trigger = run["trigger"]
    names = ["agent_a", run["b"], run["chat"]]
    check(switch in ("10", "11") and [x["case"] for x in events] == names and
          run["command"][2:] == ["natural", "1", switch[1], trigger, *names], "scenario")
    expected = (6144 if n == 8192 else 30660) if b["case"] == "agent_b" else 0
    check([e["reused"] for e in events] == [0, expected, 0], "actual reuse")
    failures = []
    for e in events:
        role = e["case"]
        ref, score = refs[role]
        check(e["forced"] is False and e["priority"] is priority and e["size"] == n
              and all(e[k] == ref[k] for k in ("prompt_sha256", "length", "ids",
                                                 "active_tokens", "cache_sha256")), "solo mismatch")
        ids, ticks = e["ids"], e["token_times_ns"]
        check(ids[-1] in STOPS and not STOPS.intersection(ids[:-1])
              and len(ticks) == len(ids) and ticks[0] == e["first_ns"] and ticks[-1] == e["last_ns"]
              and e["active_tokens"] == e["length"]+len(ids)-1, "stop or state")
        check(score == run["tasks"][role]["score"] and not score["foreign_anywhere"]
              and not score["foreign_visible"], "score drift")
        if score["exact"] is not True:
            failures.append(role)
    check(run["exact"] == 3-len(failures), "score count")
    origin = a["arrival_ns"]
    kind, value = trigger.split("-")
    check(kind in ("read", "decode") and a["arrival_ns"] == b["arrival_ns"], "arrival")
    due = origin + int(value)*1_000_000 if kind == "read" else a["token_times_ns"][int(value)-1]
    check(due == c["arrival_ns"] and c["visible_ns"]-due == run["ticket_ns"], "ticket clock")
    if priority:
        check(due <= c["begin_ns"] <= c["end_ns"] <= a["resume_ns"] < a["last_ns"],
              "interruption")
    else:
        check(c["begin_ns"] >= b["end_ns"] and a["resume_ns"] is None, "serial")
    # Finish follows the final output, including a queued chat. Preserve the original endpoint.
    edges = [origin, due, a["last_ns"], b["begin_ns"], b["first_ns"], b["last_ns"],
             max(b["last_ns"], c["last_ns"])]
    check(all(type(t) is int for t in edges) and all(x <= y for x, y in zip(edges, edges[1:]))
          and a["last_ns"] <= a["end_ns"] <= b["begin_ns"]
          and edges[-1]-origin == run["finish_ns"], "finish clock")
    parts = dict(zip(PARTS, (y-x for x, y in zip(edges, edges[1:]))))
    return dict(index=i, finish_ns=run["finish_ns"], segments_ns=parts,
                chat_visible_ns=run["ticket_ns"], wrong=failures, reused=expected,
                deferred=run["deferred"], combined_bytes=run["peak_swapped_or_compressed_bytes"])


def compare(fifo, priority):
    check(fifo["wrong"] == priority["wrong"] and fifo["reused"] == priority["reused"], "pair")
    delta = {k: priority["segments_ns"][k]-fifo["segments_ns"][k] for k in PARTS}
    elapsed = priority["finish_ns"]-fifo["finish_ns"]
    check(sum(delta.values()) == elapsed, "unaccounted duration")
    return dict(sharing=fifo, priority=priority, delta_ns=delta, finish_delta_ns=elapsed,
                over_limit=10*priority["finish_ns"] > 11*fifo["finish_ns"])


def analyze(n):
    runs, events = inventory(n)
    refs = controls(runs, events)
    groups = {}
    for i in range(10, len(runs)):
        run = runs[i]
        switches = run["switches"]
        if switches not in ("10", "11"):
            continue
        key = tuple(run["command"][5:])
        pair = groups.setdefault(key, {})
        check(switches not in pair, "duplicate treatment")
        pair[switches] = split(n, i, run, events[i], refs)
    check(len(groups) == 8 and all(set(x) == {"10", "11"} for x in groups.values()), "coverage")
    pairs = [dict(scenario=list(key), **compare(pair["10"], pair["11"]))
             for key, pair in groups.items()]
    return dict(length=n, pairs=pairs, all_nonzero_combined=[
        i for i, r in enumerate(runs) if r["peak_swapped_or_compressed_bytes"]],
        qualified=False, launch=False)


if __name__ == "__main__":
    print(json.dumps([analyze(n) for n in SCREENS], indent=2, sort_keys=True))
