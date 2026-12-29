"""Read-only decomposition of the sealed 32K depth-one G64 generation panel."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import mean, median

RESEARCH = Path(__file__).resolve().parent.parent
ROOT = RESEARCH.parent
SCREEN = ROOT / "docs/prefill/project-cycle2/evidence/w-screen-32704-01/data"
PINS = dict(
    screen_pin="8901db4f5e1448c775d6dc962e2a3c2371134186dbc74909f46aa6cc05d26f4f",
    screen_stamp="681290a37af501cf0627142fbaf3c021f048c5af0ad0b0c1cf992efbed27a3d9",
    tail_pin="f724fd1f198b8582ca203bad707732a173e538b17463d01e09622645d08aa0e2",
    tail_stamp="4164cbb501d5a2770c0e42b3d2ceb68aefab62df51dec97ce334ca1f7ff9baf8",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source(name, pin):
    file = RESEARCH / name
    require(file.resolve() == file and sha256(file.read_bytes()).hexdigest() == pin,
            "review helper changed")
    return runpy.run_path(str(file))


def replay(screen, tail):
    review = source("ProjectWarmReview/review.py",
                    "027dd360c4be8e954ecebfa3a5d90ffc4c581b34d945524eab870a10314c79a4")
    visible = source("ProjectVisibleCallback/review.py",
                     "463d47882bc0fb764679a3dc709d97fced781812e687e13eb0ed075fb0e36901")
    lib, warm = review["L"], review["E"]["Warm"]
    tools = lib["P"]
    tools["sources"](ROOT, tools["DEPS"], tools["LIB"])
    reg = runpy.run_path(str(ROOT / "scripts/project/registration.py"))

    class Registered(lib["Study"]):
        # Only replace the tokenizer-dependent fixture generation with the two
        # exact, externally pinned plans. Study.replay recomputes each result.
        def load(self, root, pin):
            profile = "screen" if root == screen else "generation"
            require(pin == PINS["screen_pin" if root == screen else "tail_pin"], "plan identity")
            raw = lib["read"](root, "plan.json", pin)
            p = self.parse(raw)
            identity = reg["registration"](p["binary"])
            require(raw == lib["encode"](p) and p["profile"] == profile and
                    p["n"] == 32704 and p["revision"] == warm.revision and
                    p["sources"] == warm.source and p["additional"] == warm.files() and
                    (p["commands"], p["arms"]) == warm.schedule(32704, profile) and
                    p["inputs"] == identity["inputs_sha256"] and
                    p["checkpoint"] == identity["checkpoint_sha256"], "control identity")
            return p

    study = Registered((reg,), warm)
    panel = review["_review"](study, screen, tail, stage="generation", include_pairs=True, **PINS)
    plan = study.load(tail, PINS["tail_pin"])
    seal = study.parse(lib["read"](tail, "registry.json", PINS["tail_stamp"]))
    report = study.parse(lib["read"](tail, "verified.json", seal["report_sha256"]))
    items = [study.parse(lib["read"](tail, name, seal["files"][name]))
             for name in (f"{i:02}.json" for i in range(200))]
    vision = visible["review"](plan, report, items)
    require(vision["latency_usable"] is True and vision["checked_jobs"] == 400,
            "first digit unverified")
    return panel, plan, report, items, vision


def rank95(values):
    return sorted(values)[(95 * len(values) + 99) // 100 - 1]


def reduction(waits, reducible, ceiling):
    """Hold all other clocks fixed and cap savings by this row's real interval."""
    require(type(ceiling) is int and ceiling > 0 and len(waits) == len(reducible) > 0,
            "unmatched clock inventory")
    possible, fractions, residual = [], [], []
    for w, room in zip(waits, reducible, strict=True):
        require(type(w) is type(room) is int and 0 <= room <= w, "invalid component")
        deficit = max(0, w - ceiling)
        residual.append(w - room)
        if deficit <= room:
            possible.append(deficit)
            fractions.append(Fraction(deficit, room) if deficit else Fraction(0))
    k = (95 * len(waits) + 99) // 100
    enough = len(possible) >= k
    cut = sorted(possible)[k - 1] if enough else None
    # Exact integer test: a common allowance of cut ns, capped by each trace.
    if enough:
        def passes(n):
            return rank95([w - min(n, x) for w, x in zip(waits, reducible)]) <= ceiling
        require(passes(cut) and (cut == 0 or not passes(cut - 1)), "nonminimal cut")
    return dict(zero_interval_p95_ns=rank95(residual),
                remaining_above_limit=len(waits)-len(possible),
                minimum_common_cut_ns=cut,
                minimum_common_fraction=float(sorted(fractions)[k - 1]) if enough else None)


def components(event, marker):
    """Span the producer receipt and the next observed callback on the same clock."""
    a, c, v = event["agent_a"], event["chat"], event["value"]
    d = marker["decoders"][0]
    require(type(v) is int and v in (8, 16) and event["route"] == "agent_a" and
            event["trigger"] == "token" and event["disposition"] == "served" and
            a["drained_ordinal"] == a["requested_ordinal"] == v+1 and
            d["slot"] == 0 and d["depth"] == 1 and
            d["initial"]["submitted"] == d["initial"]["waited"] == v and
            d["resumed"]["waited"] == len(a["ids"]) - v - 1 > 0, "changed drain")
    times = [a["callback_times_ns"][v-1], event["signal_ns"], event["submit_ns"],
             event["received_ns"], event["reply_ns"], a["token_times_ns"][v],
             a["callback_times_ns"][v], a["requested_ns"], a["drained_ns"],
             c["begin_ns"], c["visible_ns"], c["return_ns"], a["native_resume_ns"],
             a["token_times_ns"][v+1], a["return_ns"], event["agent_b"]["begin_ns"]]
    require(all(type(t) is int and t > 0 for t in times) and times == sorted(times),
            "unexpected sender or resume order")
    # The queue excludes sender scheduling. These five intervals partition it.
    points = [event["submit_ns"], event["received_ns"], a["callback_times_ns"][v],
              a["requested_ns"], a["drained_ns"], c["begin_ns"]]
    return dict(zip(("submit_to_receipt", "receipt_to_next_callback", "callback_to_request",
                     "request_to_drain", "drain_to_pickup"),
                    [y-x for x, y in zip(points, points[1:])], strict=True))


def timing(pairs, detail, clock):
    require(len(pairs) == len(detail) == 100 and clock in ("intended", "submitted"),
            "incomplete timing or unknown origin")
    busy = [p["busy"]["ns"][clock] for p in pairs]
    idle = [p["idle"]["ns"][clock] for p in pairs]
    ceiling = 11 * rank95(idle) // 10
    intervals = {"queue": [p["busy"]["ns"]["queue"] for p in pairs]}
    for key in ("receipt_to_next_callback", "request_to_drain", "drain_to_pickup"):
        intervals[key] = [x[key] for x in detail]
    if clock == "intended":
        intervals["sender"] = [p["busy"]["ns"]["submission"] for p in pairs]
    exceeds = sum(x > ceiling for x in busy)
    return dict(idle_p95_ns=rank95(idle), loaded_p95_ns=rank95(busy),
                ratio=rank95(busy)/rank95(idle), ceiling_ns=ceiling,
                required_p95_drop_ns=max(0, rank95(busy)-ceiling),
                loaded_over_ceiling=exceeds, minimum_rows_to_improve=max(0, exceeds-5),
                paired_over_110pct=sum(10*b > 11*i for b, i in zip(busy, idle, strict=True)),
                sensitivity={k: reduction(busy, v, ceiling) for k, v in intervals.items()})


def gaps(items):
    """Wall gaps are descriptive only and never used to adjust host waits."""
    times = [y["started_ns"] - x["ended_ns"] for x, y in zip(items, items[1:])]
    counts = [y["swap_before"] - x["swap_after"] for x, y in zip(items, items[1:])]
    require(min(times) > 0 and min(counts) >= 0, "overlap or counter reset")
    out = {}
    for k, name in enumerate(("within_pair", "between_pairs")):
        values, changes = times[k::2], counts[k::2]
        out[name] = dict(n=len(values), median_s=median(values)/1e9, max_s=max(values)/1e9,
                         above_300s=sum(i > 300_000_000_000 for i in values),
                         swap_counter_increase=sum(changes),
                         changes=sum(v > 0 for v in changes))
    return out


def audit(tail, screen=None):
    panel, plan, report, items, vision = replay(Path(screen or SCREEN), Path(tail))
    pairs, rows, summary = panel["pairs"], report["runs"], report["summary"]
    detail, ledgers, crossings = [], [], Counter()
    groups = {}
    for pair in pairs:
        raw = items[pair["busy"]["index"]]
        event, = raw["events"]
        split = components(event, raw["marker"])
        require(sum(split.values()) == pair["busy"]["ns"]["queue"], "queue disagreement")
        detail.append(split)
        crossings[pair["order"], event["value"]] += 1
        ledgers.extend(event[k]["admission"] for k in ("agent_a", "agent_b", "chat"))
    require(len(crossings) == 4 and set(crossings.values()) == {25}, "unbalanced orders")
    times = {k: timing(pairs, detail, k) for k in ("intended", "submitted")}
    require(all(t["ratio"] == panel["p95"][k]["ratio"] for k, t in times.items()) and
            summary["target_met"] is (summary["observations_complete"] and
                not summary["missed_target_arrivals"] and
                all(t["required_p95_drop_ns"] == 0 for t in times.values())), "gate disagreement")
    for name in ("idle", "busy"):
        selected = [rows[p[name]["index"]] for p in pairs]
        intervals = [p[name]["ns"] for p in pairs]
        totals = {k: sum(x[k] for x in intervals) for k in ("submission", "queue", "service")}
        groups[name] = dict(n=len(selected), means_ms={k: s/(1e6*len(selected)) for k, s in totals.items()},
            share_pct={k: 100*s/sum(totals.values()) for k, s in totals.items()},
            at_least_300ms=sum(x["intended"] >= 300_000_000 for x in intervals),
            no_in_service_sample=sum(r["in_service_samples"] == 0 for r in selected),
            maxima_bytes={k: max(r[k] for r in selected) for k in (
                "sampled_peak_bytes", "lifetime_rss_bytes", "lifetime_footprint_bytes",
                "peak_mlx_bytes", "retention_bytes")})
    swap_overlap = sum(items[2*i+1]["swap_before"] > items[2*i]["swap_after"] and
                       min(p[k]["ns"]["intended"] for k in ("idle", "busy")) >= 300_000_000
                       for i, p in enumerate(pairs))
    queues = sum(sum(s.values()) for s in detail)
    split = {k: dict(mean_ms=mean(x[k] for x in detail)/1e6,
                     share_pct=100*sum(x[k] for x in detail)/queues) for k in detail[0]}
    counts = {k: {key: v[key] for key in ("jobs", "exact", "delivered_ids")}
              for k, v in panel["work"]["busy"]["roles"].items()}
    return dict(schema=1, pins=PINS, target_met=summary["target_met"], release_qualified=False,
                clocks=times, by_order={k: v["p95"] for k, v in panel["by_order"].items()},
                by_signal={k: v["p95"] for k, v in panel["by_signal_ordinal"].items()},
                delete_ten_ratio_range=panel["delete_ten_ratio_range"], groups=groups,
                loaded_queue=split, gaps=gaps(items), within_run_swapouts=summary["swapouts"],
                pairs_both_at_least_300ms_with_counter_change=swap_overlap,
                peak_required_kv_bytes=max(s["required"] for s in ledgers), kv_cap_bytes=plan["cap_bytes"],
                matched_states=summary["matched_active_states"], first_digits=vision["checked_jobs"],
                visibility_failures=len(vision["issues"]), cancellations=vision["cancelled_jobs"],
                deferrals=vision["deferred_jobs"], missed_arrivals=summary["missed_target_arrivals"],
                resumed=summary["resumed"], loaded=counts,
                preload_id_count=summary["warmup_ids"], measured_id_count=summary["delivered_ids"],
                loaded_agents_completed=sum(counts[k]["jobs"] for k in ("agent_a", "agent_b")),
                signal_to_detection_ordinal={f"{v}_to_{v+1}": sum(p["busy"]["value"] == v for p in pairs)
                                             for v in (8, 16)},
                loaded_all_exact=panel["work"]["busy"]["all_jobs_exact_panels"],
                loaded_seconds=panel["work"]["busy"]["panel_seconds"],
                correct_per_loaded_minute=summary["correct_per_minute"],
                idle_chat_exact=summary["exact_direct"],
                failed_fields_per_response={k: sum(not ok for ok in v["correct"].values())
                                            for k, v in plan["scores"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tail", type=Path, help="sealed w-generation-32704-01 directory")
    parser.add_argument("--screen", type=Path, default=SCREEN)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, sort_keys=True, allow_nan=False))
