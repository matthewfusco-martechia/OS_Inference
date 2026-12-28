"""Invented clocks and memory figures for the pinned or synthetic natural controls."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import runpy


TESTS = Path(__file__).parent
W = runpy.run_path(str(TESTS / "check_warm.py"))
example = runpy.run_path(str(TESTS / "check_interactive_test.py"))["example"]


def fixture(n, route, phase, trigger, ring, refs):
    row, made = example(n, route, phase, trigger)
    refs = refs or made
    preload = dict(**refs[2], reused=0, allocated_bytes=23592960, retained_bytes=0,
                   start_ns=10, first_ns=20, last_ns=30, end_ns=40, reset_ns=50)
    before = dict(at_ns=60, peak_mlx_bytes=12000, active_mlx_bytes=7000, cache_mlx_bytes=0,
                  footprint_bytes=500, peak_footprint_bytes=600, resident_bytes=15100, peak_resident_bytes=16100)
    after = dict(before, at_ns=row["audited_ns"] + 1, peak_mlx_bytes=row["peak_mlx_bytes"], cache_mlx_bytes=200)
    warm = dict(schema=1, n=n, run="p", mode=row["mode"], value=row["value"], ring=ring,
                preload=preload, before=before, after=after, decoders=[])
    for slot, name in enumerate(("agent_a", "agent_b", "chat")):
        job = row[name]
        if not job:
            continue
        assert len(refs[slot]["ids"]) == len(job["ids"])
        job.update(refs[slot])
        row["final"][str(slot)] = {k: job[k] for k in ("active_tokens", "cache_sha256")}
        if slot == 2:
            continue
        listening = not (route == name and phase in ("prefill", "prompt_ready"))
        single = ring == "one" and listening
        first = job["drained_ordinal"] - 1
        rest = len(job["ids"]) - first - 1
        if rest and single:
            # The producer submitted at the end of callback 4, missed that
            # poll and was seen immediately after callback 5.
            job.update(requested_ordinal=5, requested_ns=job["callback_times_ns"][4] + 1)
        warm["decoders"].append(dict(
            slot=slot, accepting=listening, depth=1 if single else 2,
            initial=dict(submitted=first + int(not rest and not single), waited=first,
                         max_inflight=1 if single else 2),
            resumed=dict(submitted=rest + int(rest > 0), waited=rest, max_inflight=2 if rest else 0)))
    return row, refs, warm


def reject(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError("accepted corruption")


def test(n, refs):
    for ring in ("one", "two"):
        for route, phase, trigger in [
            ("alone", "alone", "direct"), ("agent_a", "prefill", "deadline"),
            ("agent_a", "prompt_ready", "deadline"), ("agent_a", "decode", "token"),
            ("agent_a", "terminal", "token"), ("agent_b", "prefill", "missed"),
            ("agent_b", "decode", "deadline"), ("agent_b", "terminal", "deadline"),
            ("before_b", "deferred", "deadline"), ("after_b", "deferred", "missed"),
        ]:
            row, control, warm = fixture(n, route, phase, trigger, ring, refs)
            wire = b"PROJECT_WARM " + json.dumps(warm).encode() + b"\n"
            result = W["verify"](row, control, "p", W["parse"](wire), ring)
            assert result["phase"] == phase and result["ring"] == ring
            assert result["prior_32k_a_miss"] == (n == 32704 and route != "alone")
    for bad in [b"", b"PROJECT_WARM {}\nPROJECT_WARM {}\n", b"PROJECT_WARM {}", b"x\n",
                b'PROJECT_WARM {"schema":1,"schema":1}\n']:
        reject(lambda: W["parse"](bad))
    original, controls, proof = fixture(n, "agent_a", "decode", "token", "one", refs)
    mutations = [
        lambda r,w: w.update(ring="two"),
        lambda r,w: w.update(value=6),
        lambda r,w: w["preload"].update(ids=[1]),
        lambda r,w: w["preload"].update(cache_sha256="x"),
        lambda r,w: w["preload"].update(reset_ns=r["clock_ns"]),
        lambda r,w: w["preload"].update(retained_bytes=23592960),
        lambda r,w: w["after"].update(peak_footprint_bytes=590),
        lambda r,w: w["after"].update(peak_resident_bytes=15000),
        lambda r,w: w["before"].update(at_ns=r["clock_ns"]),
        lambda r,w: w["after"].update(at_ns=r["clock_ns"]),
        lambda r,w: w["after"].update(peak_mlx_bytes=12000),
        lambda r,w: w["decoders"][0]["initial"].update(submitted=5),
        lambda r,w: w["decoders"][0]["resumed"].update(max_inflight=1),
        lambda r,w: w["decoders"][0].update(depth=2),
        lambda r,w: w["decoders"][1].update(accepting=False),
        lambda r,w: w["decoders"].pop(),
        lambda r,w: r["agent_a"].update(requested_ordinal=4),
        lambda r,w: r["agent_a"].update(native_resume_ns=r["chat"]["end_ns"]),
        lambda r,w: r["agent_a"]["polls"].pop(12),
        lambda r,w: r["agent_b"].update(cache_sha256="z"),
        lambda r,w: r["agent_b"].update(reused=0),
        lambda r,w: r["agent_a"]["admission"].update(held=23592960),
        lambda r,w: r["chat"].update(ids=[42]),
        lambda r,w: r["chat"].update(begin_ns=r["agent_a"]["requested_ns"]),
        lambda r,w: r["final"].pop("2"),
    ]
    for mutate in mutations:
        row, warm = deepcopy(original), deepcopy(proof)
        mutate(row, warm)
        reject(lambda: W["verify"](row, controls, "p", warm, "one"))
    print(f"PASS {n} two ring modes × ten routes and {len(mutations) + 5} corruptions")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--evidence", type=Path, help="parent containing stop-8192 and stop-32704")
    args = p.parse_args()
    for n in [8192, 32704]:
        refs = W["references"](args.evidence / f"stop-{n}", n) if args.evidence else None
        test(n, refs)
