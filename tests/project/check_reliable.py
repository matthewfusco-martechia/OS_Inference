"""Offline replay of the failure-only contract against natural controls."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

COMMON = Path(__file__).with_name("check_interactive.py")
if hashlib.sha256(COMMON.read_bytes()).hexdigest() != "abd578f87e541e91cf0fad9fc5b2def22e068b735a9ed4884bfa058d9da0576b":
    raise ValueError("wrong control verifier")
I = runpy.run_path(str(COMMON))
references, unique, demand, keys, exact, timeline = (
    I[k] for k in ("references", "unique", "demand", "keys", "exact", "timeline"))
CASES = [
    ("observer", "failed", "failed"),
    ("cancel_parent", "cancelled", "failed"),
    ("cancel_both", "cancelled", "cancelled"),
    ("revoke_chat", "failed", "denied"),
]


def budget(index):
    # Frozen half-MiB units for A, B, chat, then the deliberately
    # unshared B after A. Keep the failed proposal in the evidence.
    held = (0, 765, 990, 765)[index]
    extra = (765, 225, 45, 765)[index]
    required = (990, 1215, 1035, 1755)[index]
    fields = dict(held=held, paused=0, candidate=540 if index == 0 else 0,
                  chunk=180 if index == 0 else 0, extra=extra, tail=(225, 225, 45, 765)[index],
                  required=required, peak=held + extra, limit=1280, reserve=225)
    return dict({k: v << 19 for k, v in fields.items()}, shared_rows=6144 if index < 2 else 0,
                page=16384, accepted=int(index != 3))


def verify(row, refs, run):
    keys(row, "schema run n ceiling_bytes owner_denied clock_ns end_ns audited_ns controls "
              "denials interruptions final peak_mlx_bytes")
    demand(len(refs) == 3 and type(run) is str and 0 < len(run) <= 64, "invalid registration")
    exact([row[k] for k in ("schema", "n", "ceiling_bytes", "run", "owner_denied")],
          [1, 8192, 640 << 20, run, True], "wrong contract")
    controls, denials, faults = row["controls"], row["denials"], row["interruptions"]
    demand(all(type(x) is list for x in [controls, denials, faults])
           and (len(controls), len(denials), len(faults)) == (3, 2, 4), "incomplete proof")
    final = {}
    for i, (job, reference) in enumerate(zip(controls, refs)):
        keys(job, "slot prompt_sha256 limit status received_ns begin_ns end_ns gate_ns return_ns "
                  "ids token_times_ns admission reused active_tokens allocated_bytes cache_sha256")
        expected = {k: reference[k] for k in ("prompt_sha256", "ids", "active_tokens", "cache_sha256")}
        expected.update(slot=i, limit=64, status="served", reused=6144 if i == 1 else 0,
                        admission=budget(i), allocated_bytes=(765, 990, 1035)[i] << 19)
        exact({k: job[k] for k in expected}, expected, "incorrect retry or control parity")
        times = job["token_times_ns"]
        demand(type(times) is list and len(times) == len(reference["ids"]), "missing or duplicated IDs")
        timeline(*times, strict=True)
        timeline(job["received_ns"], job["begin_ns"], *times, job["gate_ns"], job["end_ns"], job["return_ns"])
        final[str(i)] = {k: reference[k] for k in ("active_tokens", "cache_sha256")}
    exact(row["final"], final, "lost or unexpected final state")
    timeline(row["clock_ns"], controls[0]["received_ns"])
    a = {"0": final["0"]}
    previous = controls[0]["return_ns"]
    for result, mode in zip(denials, ("deadline", "decode")):
        keys(result, "mode start_ns end_ns return_ns joined_ns status admission callbacks opened submitted idle after")
        exact([result[k] for k in ("mode", "status", "admission", "callbacks", "opened", "submitted", "idle", "after")],
              [mode, "deferred", budget(3), 0, False, False, True, a], "producer or denial mismatch")
        timeline(previous, result["start_ns"], result["end_ns"], result["return_ns"], result["joined_ns"])
        previous = result["joined_ns"]
    for result, (label, parent, child) in zip(faults, CASES):
        keys(result, "case start_ns claimed_ns return_ns parent_end_ns child_end_ns layers parent child "
                     "delivered stale_denied idle after")
        exact([result[k] for k in ("case", "layers", "parent", "child", "delivered", "stale_denied", "idle", "after")],
              [label, [1, 2], parent, child, 0, label == "revoke_chat", True, a], "poll failure was unsafe")
        timeline(previous, result["start_ns"], result["claimed_ns"])
        for event in ("parent_end_ns", "child_end_ns"):
            timeline(result["claimed_ns"], result[event], result["return_ns"])
        previous = result["return_ns"]
    timeline(previous, controls[1]["received_ns"], controls[1]["return_ns"],
             controls[2]["received_ns"], controls[2]["return_ns"], row["end_ns"], row["audited_ns"])
    demand(type(row["peak_mlx_bytes"]) is int and row["peak_mlx_bytes"] > 0, "invalid allocator peak")
    return dict(status="verified", producers_stopped=2, faults=4, independent_matches=len(final),
                delivered_ids=sum(len(ref["ids"]) for ref in refs), peak_mlx_bytes=row["peak_mlx_bytes"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--refs", type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--ack", action="store_true")
    args = parser.parse_args()
    raw = args.trace.read_bytes()
    lines = raw.splitlines()
    if args.ack:
        demand(lines and lines.pop() == b"ready", "missing final receipt")
    demand(len(lines) == 1, "one recovery proof required")
    row = json.loads(lines[0], object_pairs_hook=unique)
    report = verify(row, references(args.refs, 8192), args.run)
    report["trace_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
