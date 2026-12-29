"""Supplement the existing replay of one externally sealed 32K cap panel."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import runpy

PIN = "dd3ff30752c55c6cfa1bd6b0347f5146a3a009fb99eb4805762fa5fd9a4cb8c6"
SEAL = "84cb8cb93d7a6d824d5d987d26e605300ab581534a7db8eef88ff9c68b602d72"
BASE = Path(__file__).resolve().parent.parent / "ProjectRestoreOverlap"
for name, expected in (
    ("review.py", "8d05bb63d31f30df53d7579fd138be7c33bfa538bbd1b4249fd153609086d96e"),
    ("stage.py", "6d38b0515542dd574dd9a328f5cefc066dfbfa03ab2f2f23049ebdebf73e226e"),
):
    path = BASE / name
    if path.resolve() != path or sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("changed overlap checker")
M = runpy.run_path(str(BASE / "review.py"))
C = M["CAP"]["C"]
require, same = M["require"], C["same"]


def window(samples, lo, hi):
    """Tick in a strict interval. A sampler sweep has nonzero duration."""
    require(0 <= lo < hi and samples, "empty or reversed clock")
    peak = max(b for _, b in samples)
    hits = [t for t, b in samples if b == peak]
    inside = [b for t, b in samples if lo < t < hi]
    outside = [b for t, b in samples if not lo < t < hi]
    return dict(samples=len(inside), peak_bytes=max(inside, default=None),
                covers_all_maxima=all(lo < t < hi for t in hits),
                outside_peak_bytes=max(outside, default=None))


def live(i, r, case):
    row, marks = r["row"], r["phases"]["marks"]
    calls, disk, roles, boundary = C["expected"](32704, i)
    turns = {t["role"]: t for t in row["turns"]}
    same([row["admissions"], row["disk"], [t["role"] for t in row["turns"]], row["boundary"]],
         [calls, disk, roles, boundary], "admission or storage mismatch")
    _, a, ticket, b, *replacement = row["admissions"]
    chat = turns["chat"]
    require(ticket["in_flight_bytes"] == a["tail_bytes"] and
            ticket["required_bytes"] == a["required_bytes"] == ticket["peak_bytes"] and
            b["held_private_bytes"] == a["tail_bytes"] + ticket["tail_bytes"] and
            b["required_bytes"] == b["peak_bytes"] + M["FOREGROUND"], "overlap")
    require(turns["a"]["start_ns"] < chat["start_ns"] < chat["end_ns"] <
            turns["a"]["first_ns"] < turns["a"]["end_ns"] < turns["b"]["start_ns"], "nesting")
    snap = {}
    expected = [{}]
    for t in row["turns"]:
        served = t["role"] != "replace-a" and (t["role"] != "b" or b["accepted"])
        require(t["status"] == ("served" if served else "deferred") and
                len(t["ids"]) == (t["limit"] if served else 0), "outcome")
        if served:
            snap[str(t["slot"])] = t["usage"]["cache_sha256"]
        else:
            require("usage" not in t, "refusal with output")
        if t["role"] != "chat":
            expected.append(snap.copy())
    same(row["snapshots"], expected, "unexpected branch replacement")

    samples = [(round(s["seconds"]*1e9)-row["entry_offset_ns"], M["estimate"](s))
               for s in r["trace"]["samples"]]
    peak = max(v for _, v in samples)
    peak_times = [t for t, v in samples if v == peak]
    early = window(samples, chat["start_ns"], chat["first_ns"])
    late = window(samples, chat["end_ns"], turns["a"]["first_ns"])
    if b["accepted"]:
        receiver = window(samples, turns["b"]["start_ns"], turns["b"]["first_ns"])
        require(receiver["covers_all_maxima"] is case["process"]["all_maxima_before_first"],
                "changed B bracket")
    else:
        receiver = None
    scopes = [k for k, w in (("chat", early), ("a_after_chat", late), ("b", receiver))
              if w and w["covers_all_maxima"]]
    require(len(scopes) == 1, "ambiguous maximum")
    return dict(index=i, peak_bytes=peak, peak_occurrences=len(peak_times),
                scope=scopes[0], peak_to_first_ns=sorted(
                    turns["a" if scopes[0] == "a_after_chat" else scopes[0]]["first_ns"]-t
                    for t in peak_times),
                chat=early, a_after_chat=late, b=receiver,
                mlx_peak_bytes=case["mlx_peak_bytes"], mlx_peak_first_seen=case["mlx_peak_first_seen"],
                cache_at_marks_max_bytes=case["max_cache_at_marks_bytes"],
                kv_bytes=dict(mapping=b["held_prefix_bytes"], paused_a=ticket["in_flight_bytes"],
                              chat=ticket["tail_bytes"], nested_required=ticket["required_bytes"],
                              b_tail=b["tail_bytes"], b_required=b["required_bytes"],
                              retained=case["geometry"]["retained_kv_bytes"],
                              future_reserve=b["chat_reserve_bytes"],
                              replacement_required=replacement[0]["required_bytes"] if replacement else None),
                b_admitted=b["accepted"], rss_high_bytes=max(m["rss_high"] for m in marks))


def check(folder):
    """Aggregate diagnostics after the original tokenized replay. No new grade or authorization."""
    source = M["review"]((folder, PIN, SEAL))
    plan, terminal, records = M["sealed"](folder, PIN, SEAL)
    require(source["long_status"] == "complete" and terminal["verified"] == len(records) == 10 and
            plan["cap_at_indices"] == [6, 7, 8, 9] and plan["stock_stop_preserved"], "completion")
    for i, r in enumerate(records):
        row, trace = r["row"], r["trace"]
        end = (row["entry_offset_ns"]+row["done_ns"])/1e9
        proc = M["CAP"]["A"]["api"]["process"](trace, ["service", plan["jobs"][i]],
                                                 plan["build"]["binary"], end)
        require(proc["power"] == "AC Power" and proc["sampled_below_12_gib"] and
                not proc["swapouts"] and not proc["missed_polls"] and not r["exit_poll"], "guard")
    long = source["cap_32k"]
    jobs = [live(case["index"], records[case["index"]], case) for case in long["cases"]]
    require([x["index"] for x in jobs] == [6, 7, 8, 9], "unexpected schedule")
    for case in long["cases"]:
        require(case["difference_from_standalone_chat_bytes"] == 0, "chat high changed")
    return dict(schema=1, pin=PIN, evidence=SEAL, jobs=jobs, kv_limit_bytes=M["KV_LIMIT"],
                unchanged_b_peak_hits=sum(x["scope"] == "b" for x in jobs[:2]),
                peak_limit_bytes=M["HARD"], observed_overshoot_original_bytes=source["original_32k"]["excess_bytes"],
                forced_ids=sum(len(t["ids"]) for r in records for t in r["row"]["turns"]),
                agent_failures=long["original_agent_failures"], chat_quality_assessed=False,
                chat_high_minus_entry_active_bytes=long["standalone_chat_delta_bytes"],
                nominal_bytes_only=dict(full_head=2048*151936*2, last_tile_head=64*151936*2,
                                        last_b_dense_pair=32703*4096, half_heads_dense_pair=32703*2048,
                                        last_b_packed_pair=32703*1152, half_heads_packed_pair=32703*576,
                                        last_b_join_writes=39*2043*5120*2),
                release_qualified=False, allocation_credit=False)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    print(json.dumps(check(cli.parse_args().folder), sort_keys=True, indent=2, allow_nan=False))
