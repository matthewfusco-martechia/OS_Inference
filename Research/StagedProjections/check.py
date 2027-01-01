"""Public arithmetic surface for 2,048-row staged Metal observations."""
from __future__ import annotations
from hashlib import sha256
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROLES = (("query",5120,5120), ("key",1024,5120), ("value",1024,5120),
         ("output",5120,5120), ("gate",17408,5120),
         ("up",17408,5120), ("down",5120,17408))
M = 2048


def layout():
    """Reconstruct the planned observer coverage from the actual layer shapes."""
    jobs = []
    for seed, (role, n, k) in enumerate(ROLES, 1):
        cols = [0, 32 * (1 + 37 * seed % (n // 32 - 2)), n - 32]
        jobs.append(dict(role=role, width=n, reduction=k,
                         entry="plain" if seed == 1 else "local",
                         starts=cols, coefficients=len(cols)*32*k,
                         fp32_carries=M*len(cols)*32*(k//16),
                         bf16_outputs=M*n, traced_outputs=M*n*len(cols)))
    return jobs


def same(x, y):
    return json.dumps(x, sort_keys=True, allow_nan=False) == json.dumps(y, sort_keys=True, allow_nan=False)


def require(value, reason):
    if not value:
        raise ValueError(reason)


def lineage(jobs):
    """Each tap in a role must have a unique address and reference commitment."""
    require(type(jobs) is list and len(jobs) == 7, "role count")
    seen = set()
    for job, expected in zip(jobs, layout()):
        require(set(job) == set(expected) | {"reference_sha256"}, "unexpected field")
        require(same({k: job[k] for k in expected}, expected), "job identity")
        a = job["reference_sha256"]
        require(type(a) is list and len(a) == len(expected["starts"]), "stripe count")
        for digest in a:
            require(type(digest) is str and re.fullmatch("[a-f0-9]{64}", digest)
                    and digest not in seen and digest != "0"*64, "reference digest")
            seen.add(digest)
    return {key: sum(job[key] for job in jobs)
            for key in ("coefficients", "fp32_carries", "bf16_outputs", "traced_outputs")}

def resources(samples):
    """Recompute the process estimate from independent resident and wired pairs."""
    require(type(samples) is list and len(samples) >= 2, "startup and final samples")
    prior = 0
    estimates = []
    for row in samples:
        require(type(row) is list and len(row) == 5 and all(type(x) is int and x >= 0 for x in row), "sample")
        stamp, resident, wired, mapped, mapped_wired = row
        require(0 < stamp-prior <= 1_500_000_000 and stamp < 60_000_000_000, "coverage")
        require(mapped <= resident and mapped_wired <= wired, "mapped bounds")
        n = max(wired, resident + max(0, mapped_wired-mapped))
        require(0 < n < 12 << 30, "memory ceiling")
        estimates.append(n)
        prior = stamp
    return max(estimates)


def conditions(record):
    require(same(record["compile"], dict(commands=8, completed=8, guards=37,
            flags=["-std=metal4.0", "-fno-fast-math", "-mmacosx-version-min=26.2"],
            warnings={"unused QUAD_SIZE":4}, system_swap_delta=[0,0])), "assembly")
    require(same(record["refusal"], dict(stage="verified", system_swap_delta=[4,0], child=False,
            supervisor=1, wrapper=1, elapsed_ns=14641415000, arithmetic=None)), "lost refusal")
    require(same(record["flags"], dict(model=False,service=False,timing=False,
            attention=False,stock_acceptance=False)), "scope")
    load = record["load"]
    require(set(load)=={"idle","gpu","system_swap_delta"} and same(load["system_swap_delta"],[0,0]),
            "paging")
    require(len(load["idle"]) == len(load["gpu"]) == 4, "admission window")
    for pair, busy in zip(load["idle"],load["gpu"]):
        require(len(pair)==2 and all(type(x) is int and 65<=x<=100 for x in pair)
                and type(busy) is int and 0<=busy<=15, "load")


def digest(item):
    return sha256(json.dumps(item, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def buffer_peak():
    peaks = []
    for role, n, k in ROLES:
        # Three activation planes, reference weights, packed codes, scales, biases,
        # control and staged outputs, uniform data and guards on each allocation.
        base = [M*17408*2]*3 + [2*n*k, n*k//2, n*k//32, n*k//32, M*n*4, M*n*2, 256, M*n*2]
        reference = [M*32*(k//16)*4, M*32*4, M*32*2]
        observed = [reference[0], 32*k*4, 4, M*n*2]
        for extra in (reference+observed, [M*17408*2]*3 if role=="up" else []):
            planes = base+extra
            peaks.append(sum(planes)+512*len(planes))
    return max(peaks)


def review(doc):
    conditions(doc)
    require(doc["profile"] == "M5 Pro AC 48 GiB macOS 27.2", "platform")
    require(digest(doc["source"]) == "13f9a8c626a2cbc4c999a361dec9ec8ac9e4dddd08c85410108833a72c082b1c", "source map")
    require(doc["device_build"] == "858414d4243ba9a12f09f5e1d076f8431899ee6570231fb4da208ba8b9349cff", "library")
    require(same(doc["exits"],dict(child=0, reap=0, supervisor=0, wrapper=0)), "exits")
    counts = lineage(doc["roles"])
    taps = [h for x in doc["roles"] for h in x["reference_sha256"]]
    require(digest(taps) == "71fde980568ee519034e5c5367a3acf9e046af6fd166388f9cc16aaefd049c34", "ordered stripes")
    expected = dict(ok=True, roles=len(ROLES), rows=M, reference_columns=3*32,
                    reference_prefixes=counts["fp32_carries"], signed_and_tie_words=M*(5120+1024),
                    full_words=counts["bf16_outputs"], activation_words=M*17408*2,
                    peak_buffer_bytes=buffer_peak(), dispatches=63, frozen_words=M*17408,
                    activation_ids_sha256="7b5c2426fee8e5b72095426e17c1d6e96b3c18e31b7fb27dae247cf15487b7ca",
                    trace_coefficients=counts["coefficients"], trace_final_words=counts["traced_outputs"])
    require(same(doc["totals"],expected), "summary")
    raw = doc["observation_ns_resident_wired_mappedResident_mappedWired"]
    peak = resources(raw)
    require(len(raw)==11 and same(peak,doc["process_peak"]), "sampled peak")
    require(doc["decision"]=="pass_sampled_intermediates_and_full_output", "decision")
    return dict(counts, peak_bytes=peak, credit_for_speed=False)


def read():
    raw = (HERE / "observed.json").read_bytes()
    require(sha256(raw).hexdigest()=="7f25d55777e5689adabcd7309b1481dd94460d6d1dc3d9fd4d35d2f2873ef558", "record identity")
    return json.loads(raw)


if __name__ == "__main__":
    print(json.dumps(review(read()), sort_keys=True))
