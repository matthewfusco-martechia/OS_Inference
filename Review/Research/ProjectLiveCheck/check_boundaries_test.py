"""Synthetic clocks and allocations. Optional historical parity controls only."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import runpy

HERE = Path(__file__).parent
C = runpy.run_path(str(HERE / "check_boundaries.py"))
W = runpy.run_path(str(HERE / "check_warm_test.py"))
verify, reject = C["verify"], W["reject"]


def sample(n, route, phase, trigger, arm, refs, index=1):
    row, controls, warm = W["fixture"](n, route, phase, trigger, "two", refs)
    marker = dict(warm, arm=arm, boundaries=[])
    if arm == "base" or route == "alone":
        return row, controls, marker
    for slot, key in enumerate(["agent_a", "agent_b"]):
        agent = row[key]
        original = agent["polls"]
        start = 0 if not slot else n - row["width"]
        end = min(start + row["width"], n - 1)
        steps = [dict(at_ns=original[0]["at_ns"] - 50, layer=41, rows=end)]
        early = key == route and phase == "prefill"
        if early:
            for i in range(39):
                for stage in [42 + i, 1 + i]:
                    steps.append(dict(at_ns=agent["opened_ns"] + len(steps) + 1, layer=stage, rows=end))
            steps[0]["at_ns"] = agent["opened_ns"] + 1
            steps = steps[:index + 1]
            steps[-1]["at_ns"] = row["chat"]["begin_ns"]
            agent["polls"] = steps
            completion = agent["resume_ns"] + 1
        else:
            for i, poll in enumerate(original[:39]):
                steps.extend([dict(poll, layer=42 + i, at_ns=poll["at_ns"] - 20), poll])
            agent["polls"] = steps + original[39:]
            completion = steps[-1]["at_ns"] + 1
        labels = [step["layer"] for step in steps]
        marker["boundaries"].append(dict(
            slot=slot, start=start, end=end, stages=labels, captured=39,
            evaluated=len(labels) // 2, completed_ns=completion,
            pickup=labels[-1] if early else None))
    return row, controls, marker


def test(n, refs):
    for arm in ["fine", "base"]:
        for route, phase, trigger in [
            ("alone", "alone", "direct"), ("agent_a", "prefill", "deadline"),
            ("agent_a", "prompt_ready", "deadline"), ("agent_a", "decode", "token"),
            ("agent_a", "terminal", "token"), ("agent_b", "prefill", "missed"),
            ("agent_b", "decode", "deadline"), ("agent_b", "terminal", "deadline"),
            ("before_b", "deferred", "deadline"), ("after_b", "deferred", "missed")
        ]:
            row, controls, marker = sample(n, route, phase, trigger, arm, refs)
            wire = b"PROJECT_BOUNDARIES " + json.dumps(marker).encode() + b"\n"
            result = verify(row, controls, "p", C["parse"](wire), arm)
            assert result["phase"] == phase and result["ring"] == "two"
            assert result["extra_pickup"] == (phase == "prefill" and arm == "fine")
            assert result["prior_32k_a_miss"] == (n == 32704 and route != "alone")
    for i in range(79):
        for route in ("agent_a", "agent_b"):
            row, controls, marker = sample(n, route, "prefill", "deadline", "fine", refs, i)
            result = verify(row, controls, "p", marker, "fine")
            assert result["pickup_layer"] == row[route]["polls"][-1]["layer"]
            assert result["extra_pickup"] == (i == 0 or i % 2 == 1)

    bad_lines = [b"", b"PROJECT_WARM {}\n", b"PROJECT_BOUNDARIES {}", b"PROJECT_BOUNDARIES {}\n\n",
                 b'PROJECT_BOUNDARIES {"arm":"base","arm":"fine"}\n']
    for bad in bad_lines:
        reject(lambda: C["parse"](bad))
    event, control, proof = sample(n, "agent_b", "prefill", "deadline", "fine", refs, 3)
    mutations = [
        lambda e, m: m.update(arm="base"),
        lambda e, m: m.update(ring="one"),
        lambda e, m: m["preload"].update(retained_bytes=1),
        lambda e, m: m["decoders"][1]["initial"].update(waited=0),
        lambda e, m: m["boundaries"].pop(),
        lambda e, m: m["boundaries"].reverse(),
        lambda e, m: m["boundaries"][1].update(captured=38),
        lambda e, m: m["boundaries"][1].update(evaluated=1),
        lambda e, m: m["boundaries"][1].update(pickup=None),
        lambda e, m: m["boundaries"][1].update(pickup=42),
        lambda e, m: m["boundaries"][0].update(pickup=39),
        lambda e, m: m["boundaries"][0].update(start=1),
        lambda e, m: m["boundaries"][1].update(end=n),
        lambda e, m: m["boundaries"][0]["stages"].pop(3),
        lambda e, m: m["boundaries"][0].update(completed_ns=e["agent_a"]["first_ns"]),
        lambda e, m: m["boundaries"][1].update(completed_ns=e["chat"]["end_ns"]),
        lambda e, m: e["agent_a"]["polls"].pop(3),
        lambda e, m: e["agent_a"]["polls"][79].update(layer=41),
        lambda e, m: e["agent_a"]["polls"][79].update(rows=n),
        lambda e, m: e["agent_b"]["polls"][1].update(layer=43),
        lambda e, m: e["agent_b"]["polls"][2].update(at_ns=e["received_ns"] + 1),
        lambda e, m: e["agent_b"]["polls"][-1].update(at_ns=e["chat"]["begin_ns"] + 1),
        lambda e, m: e["agent_b"]["polls"].append(dict(e["agent_b"]["polls"][-1])),
        lambda e, m: e["chat"].update(received_ns=e["received_ns"] + 1),
        lambda e, m: e.update(outcome_ns=e["reply_ns"]),
        lambda e, m: e["agent_b"].update(cache_sha256="x"),
        lambda e, m: e["agent_b"].update(resume_ns=e["chat"]["first_ns"]),
        lambda e, m: e["agent_b"].update(reused=0),
        lambda e, m: e["agent_b"]["token_times_ns"].pop(),
        lambda e, m: e["final"].pop("1"),
        lambda e, m: e["chat"].update(ids=[1])
    ]
    for change in mutations:
        e, m = deepcopy(event), deepcopy(proof)
        change(e, m)
        reject(lambda: verify(e, control, "p", m, "fine"))
    reject(lambda: verify(event, control, "p", proof, "base"))
    print(f"PASS {n} two arms × ten routes, 158 pickups, {len(mutations) + len(bad_lines) + 1} rejections")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--evidence", type=Path, help="parent of both pinned stop-N folders")
    opts = p.parse_args()
    for size in (8192, 32704):
        controls = C["references"](opts.evidence / f"stop-{size}", size) if opts.evidence else None
        test(size, controls)
