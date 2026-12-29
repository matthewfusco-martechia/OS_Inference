"""Reproduce the two AC-02 research observations without loading a model."""
import argparse
from decimal import Decimal
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
HEADER = HERE/"Evidence.h"
LATENCY = HERE.parent/"ProjectCorrectLatency/latency.py"
SOURCE = "c7f64c51e95d3e8a07092cfe6f098f6bb2064090553b3719352160ed68a4fcff"
PLAN = "4807d7a5e5fdde634b44b98bc7e18cfc9f606ad1c7fdbfad8fe4fc6ac31ec440"
GIB = 1 << 30


def check(ok, message):
    if not ok:
        raise ValueError(message)


check(sha256(LATENCY.read_bytes()).hexdigest() == SOURCE, "changed latency reader")
L = runpy.run_path(str(LATENCY))


def route(spec):
    raw = json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return spec["build"], spec["binary"], sha256(raw).hexdigest()


def ns(seconds):
    value = Decimal(str(seconds))*1_000_000_000
    check(value.is_finite() and 0 < value == int(value), "invalid nanosecond clock")
    return int(value)


def profiles(plan, ref, entries, v, score):
    data = (json.dumps(plan, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    check(sha256(data).hexdigest() == ref["plan"] == PLAN, "AC-02 plan")
    analyzed = L["analyze"](plan, ref, entries, v, score)
    c = plan["checkpoint"]
    frames = b"".join((32).to_bytes(4, "big") + bytes.fromhex(c["inputs_sha256"][name])
                      for name in c["order"])
    check(sha256(frames).hexdigest() == c["checkpoint_sha256"], "checkpoint framing")
    rows = []
    for size in ("8192", "32704"):
        n = int(size)
        variants = plan["variants"][size]
        original, current = (analyzed["lengths"][size][a] for a in L["ARMS"])
        check(variants["original"]["binary"] == c["binary_sha256"], "control")
        # Same timed binary and prompt within each arm and document. Audits
        # have distinct binaries and contribute neither timings nor peaks.
        for key in (k for k in plan["schedule"] if k.split("-")[2] == size):
            row = entries[key]["row"]
            v["fields"](row, key, ram_bytes=48*GIB, prefill_step=2048, grouped_prefill=False,
                        split_projections=0, overlapped_attention=0, rope_scaling=v["helpers"]["YARN"])
            load = row["before"]
            check(0 <= load["gpu_busy_pct"] <= 15 and len(load["cpu_idle_pct"]) == 2
                  and min(load["cpu_idle_pct"]) >= 65, "preflight")
        allocated = (9728 if n == 8192 else 33792)*46080
        check(all(entries[key]["row"]["cache_allocated_bytes"]==allocated
                  for key in plan["schedule"] if key.split("-")[2]==size), "AC reader KV capacity")
        left, right = [], []
        markers, witnesses = set(), {}
        for doc in L["TASKS"]:
            for rep in (1, 2):
                a, b = (entries[f"{doc}-{arm}-{size}-{rep}"]["row"] for arm in L["ARMS"])
                check(a["token_ids"] == b["token_ids"] and (a["correct_positions"], a["exact_answer"])
                      == (b["correct_positions"], b["exact_answer"]), "paired outputs")
                check(not a["marker"] and b["marker"], "execution marker")
                marker=json.dumps(b["marker"],separators=(",",":"),allow_nan=False).encode()
                markers.add(sha256(marker).hexdigest())
                receipt=a["prompt_sha256"],a["tokens_sha256"]
                check(witnesses.setdefault(doc,receipt)==receipt, "document drift")
                left.append(ns(a["ttft_s"]))
                right.append(ns(b["ttft_s"]))
        wins = sum(b < a for a, b in zip(left, right, strict=True))
        check(wins == ref["lengths"][size]["paired_wins"], "paired count")
        check(len(markers)==1 and set(witnesses)=={"dictionary","logbook"} and
              witnesses["dictionary"][0]!=witnesses["logbook"][0], "execution receipts")
        def sampled_peak(arm):
            peak = ceil(arm["sampled_peak_gib"]*GIB)
            samples = [s for r in arm["records"] for s in entries[r["name"]]["samples"]]
            check(peak == max(map(v["memory"]["estimated_bytes"], samples)), "sample peak")
            return peak
        # Balanced chunking reserves one final prompt ID for a separate call.
        width = ceil((n-1)/ceil((n-1)/2048))
        rows.append(dict(host=plan["host"], power=plan["power"], ramBytes=48*GIB,
                         n=n, width=width, outputLimit=plan["gates"]["all_predictions"],
                         checkpoint=c["checkpoint_sha256"], tokenizer=c["inputs_sha256"]["tokenizer.json"],
                         execution=c["execution"], plan=PLAN, original=route(variants["original"]),
                         current=route(variants["current"]), marker=next(iter(markers)),
                         dictionary=witnesses["dictionary"], logbook=witnesses["logbook"],
                         originalNs=sum(left), currentNs=sum(right),
                         peakBytes=sampled_peak(current), originalPeakBytes=sampled_peak(original),
                         allocatedKV=allocated, points=len(L["TASKS"]), pairs=len(left), wins=wins,
                         originalSamples=original["samples"], currentSamples=current["samples"],
                         correctFields=current["fields_per_panel"], totalFields=8*len(L["TASKS"]),
                         correctAnswers=current["correct"], truncated=current["truncated"],
                         idsEqual=True, dictionaryCacheEqual=True, samplesVerified=True, scoresEqual=True,
                         zeroReuse=True, noSwapouts=True, hostAttested=False, researchOnly=True))
    return rows


DECL = """// Generated from AC-02 for research only. Host identity is declared.
#pragma once
#include <array>
#include <cstdint>
#include <string_view>

namespace osc::evidence {
struct Route {
    std::string_view build, binary, config;
};
struct Workload {
    std::string_view prompt, predictions;
};
struct Profile {
    std::string_view host, power;
    std::uint64_t ramBytes;
    std::uint32_t n, width, outputLimit;
    std::string_view checkpoint, tokenizer, execution, plan;
    Route original, current;
    std::string_view marker;
    Workload dictionary, logbook;
    std::uint64_t originalNs, currentNs, peakBytes, originalPeakBytes, allocatedKV;
    std::uint32_t points, pairs, wins, originalSamples, currentSamples,
                  correctFields, totalFields, correctAnswers, truncated;
    bool idsEqual, dictionaryCacheEqual, samplesVerified, scoresEqual,
         zeroReuse, noSwapouts, hostAttested, researchOnly;
};

inline constexpr std::array<Profile, 2> profiles{{
"""


def render(rows):
    # Emit values in declaration order even if Python input keys are reordered.
    groups = ("host power ramBytes", "n width outputLimit", "checkpoint", "tokenizer",
              "execution", "plan", "original", "current", "marker", "dictionary", "logbook",
              "originalNs currentNs peakBytes", "originalPeakBytes allocatedKV",
              "points pairs wins originalSamples currentSamples", "correctFields totalFields correctAnswers truncated",
              "idsEqual dictionaryCacheEqual samplesVerified scoresEqual zeroReuse noSwapouts",
              "hostAttested researchOnly")
    check([r["n"] for r in rows] == [8192, 32704], "profile order")
    lines = [DECL]
    for r in rows:
        check(set(r) == set(" ".join(groups).split()), "profile fields")
        check(r["ramBytes"] == 48*GIB and r["hostAttested"] is False and r["researchOnly"] is True, "scope")
        values = {k:json.dumps(v) for k,v in r.items()}
        values["ramBytes"] = "48ULL << 30"
        for k in ("original", "current"):
            values[k] = "Route{" + ", ".join(map(json.dumps, r[k])) + "}"
        for k in ("dictionary", "logbook"):
            values[k] = "Workload{" + ", ".join(map(json.dumps, r[k])) + "}"
        for k in ("originalNs", "currentNs", "peakBytes", "originalPeakBytes", "allocatedKV"):
            values[k] += "ULL"
        lines.append("    Profile{\n")
        for g in groups:
            lines.append("        " + ", ".join(values[k] for k in g.split()) + ",\n")
        lines.append("    },\n")
    return ("".join(lines)+"}};\n} // namespace osc::evidence\n").encode("ascii")


def generate():
    return render(profiles(*L["inputs"]()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare to the existing header")
    args = parser.parse_args()
    data = generate()
    check(not HEADER.is_symlink(), "redirected header")
    if args.check:
        check(HEADER.read_bytes() == data, "stale header")
    else:
        HEADER.write_bytes(data)
    print(sha256(data).hexdigest())
