"""Standalone CPU replay of matrix and attention probes.

    python3 -I -B -S m5_next_verify.py --matrix PATH --phase screen
    python3 -I -B -S m5_next_verify.py --attention PATH --phase full --device 'Apple M4'

Numerical eligibility requires every method to match the finite BF16 reference.
Positive savings indicate shorter isolated timings. Each shape contributes its
median once to the sum. MLX growth includes output storage and allocator padding.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys


M5, M4 = "Apple M5 Pro", "Apple M4"
RAM = {M5: 48 * 2**30, M4: 24 * 2**30}
MATRIX = ("mlx", "fused", "reuse2", "reuse8")
ATTENTION = {M5: ("mlx", "token", "vector", "resident"), M4: ("mlx", "token", "vector", "tile")}
ORDER = (0, 1, 3, 2, 1, 2, 0, 3, 2, 3, 1, 0, 3, 0, 2, 1,
         0, 2, 3, 1, 2, 1, 0, 3, 1, 3, 2, 0, 3, 0, 1, 2)
# Gate and up projection SHA-256 values from packed/naxlocal64-full.jsonl.
# Each digest includes the packed codes, scales and biases in that order.
WEIGHTS = {
    0: ["d5e08e970bfa56e8a72ca37d9bbe64e310219dc0dc439b52cad1c476dededfaa",
        "1df69aaa7c426eabbbdb98a7a804c5b988f1b9c916e1931f050e5dcce385ec56"],
    19: ["cd0fecfdead17ec68e1a2ee0a1b44c08305797750fd096c617524564d72370bb",
         "b81e67855841b7a9d33b668c0ca33f832e5bc6eeca893c76ebbee531a27ac3fb"],
    38: ["007c9aa9d2093aa539e3ab4160739f1a816afd71537ead2ac1a63331d325288b",
         "23d149d189e379ecf58c4819a5923db355d5b8cef4f19ea471c04b95b289383d"],
}
WARM = ("warmup_bf16_diff_count", "warmup_nonfinite_count")
SERIES = ("trials", "mlx_active_before", "mlx_peak_active")


class Invalid(ValueError):
    pass


def check(ok, reason):
    if not ok:
        raise Invalid(reason)


def parse(raw):
    def unique(pairs):
        obj = dict(pairs)
        check(len(obj) == len(pairs), "duplicate JSON field")
        return obj

    def finite(text):
        number = float(text)
        check(math.isfinite(number), "nonfinite JSON number")
        return number

    return json.loads(raw, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)


def fields(row, label, varying, **expected):
    check(type(row) is dict and set(row) == set(expected) | set(varying), label + " wrong fields")
    for key, value in expected.items():
        check(type(row[key]) is type(value) and row[key] == value, label + " wrong " + key)


def matrix_cases(screen):
    for layer in ((0,) if screen else (0, 19, 38)):
        for m in ((2048, 2043) if screen else (2048, 2047, 2044, 2043)):
            yield dict(layer=layer, m=m), dict(projections=["gate_proj", "up_proj"],
                                              weights_sha256=WEIGHTS[layer], k=5120, n=17408, seed=5137+m,
                                              values=m*17408, input="normal_bf16")


def attention_cases(screen):
    # The first chunk has no compressed history. One token is held for logits.
    for n, width in ((8192, 2048), (32704, 2044)):
        starts = range(width, n-1, width)
        for start in ((starts[0], starts[-1]) if screen else starts):
            m = min(width, n-1-start)
            yield dict(n=n, start=start, m=m), dict(capacity=((n+64+1024+511)//512)*512,
                                                   seed=27+start+n, values=5120*m)


def inspect(row, position, geometry, phase, device, methods, failures):
    label = " ".join(f"{k}={v}" for k, v in position.items())
    fields(row, label, WARM + SERIES, phase=phase, device=device, ram_bytes=RAM[device],
           methods=list(methods), **position, **geometry)
    for key in WARM:
        check(type(row[key]) is dict and set(row[key]) == set(methods), label + " wrong " + key)
    for key in SERIES:
        check(type(row[key]) is list and len(row[key]) == len(ORDER), label + " incomplete " + key)
    exact = dict.fromkeys(methods, True)

    def parity(method, trial, diff, bad):
        check(all(type(x) is int and 0 <= x <= geometry["values"] for x in (diff, bad)),
              label + " invalid output counts")
        if diff or bad:
            exact[method] = False
            failures.append(dict(**position, method=method, trial=trial,
                                 bf16_diff_count=diff, nonfinite_count=bad))

    for method in methods:
        parity(method, "warmup", row[WARM[0]][method], row[WARM[1]][method])
    times = {k: [] for k in methods}
    peaks = dict.fromkeys(methods, 0)
    for i, index in enumerate(ORDER):
        method, where = methods[index], f"{label} trial {i}"
        sample = row["trials"][i]
        fields(sample, where, ("ns", "bf16_diff_count", "nonfinite_count", "mlx_peak_growth_bytes"),
               method=method)
        ns, growth = sample["ns"], sample["mlx_peak_growth_bytes"]
        before, peak = row["mlx_active_before"][i], row["mlx_peak_active"][i]
        check(type(ns) is int and 0 < ns < 2**64, where + " invalid duration")
        check(all(type(b) is int for b in (before, peak, growth))
              and 0 <= before <= peak <= RAM[device] and peak-before == growth,
              where + " inconsistent MLX memory counters")
        parity(method, i, sample["bf16_diff_count"], sample["nonfinite_count"])
        times[method].append(ns)
        peaks[method] = max(peaks[method], growth)
    return dict(**position, values=geometry["values"], exact_by_method=exact, exact=all(exact.values()),
                times=times, median_ns={k: median(v) for k, v in times.items()}, peak_growth_bytes=peaks)


def savings(before, after):
    return 100 * (before-after) / before


def summarize(rows, methods):
    total = {k: sum(r["median_ns"][k] for r in rows) for k in methods}
    result = dict(shapes=len(rows), rounds=8*len(rows),
                  exact_by_method={k: all(r["exact_by_method"][k] for r in rows) for k in methods},
                  median_us={k: median(r["median_ns"][k] for r in rows)/1000 for k in methods},
                  sum_median_ms={k: total[k]/1e6 for k in methods},
                  max_growth_bytes={k: max(r["peak_growth_bytes"][k] for r in rows) for k in methods},
                  max_excess_over_output_bytes={
                      k: max(0, max(r["peak_growth_bytes"][k] - 2*r["values"] for r in rows)) for k in methods})
    for ref in methods[:2]:
        comparisons = {}
        for method in methods:
            if method == ref:
                continue
            pct = [savings(r["median_ns"][ref], r["median_ns"][method]) for r in rows]
            faster = sum(a < b for r in rows for a, b in zip(r["times"][method], r["times"][ref]))
            comparisons[method] = dict(saved_pct=savings(total[ref], total[method]),
                                       median_saved_pct=median(pct), worst_saved_pct=min(pct),
                                       faster_shapes=sum(x > 0 for x in pct), faster_rounds=faster)
        result["vs_" + ref] = comparisons
    result["faster_than_both"] = {
        k: sum(r["median_ns"][k] < min(r["median_ns"][ref] for ref in methods[:2]) for r in rows)
        for k in methods[2:]}
    return result


def replay(path, phase, device, benchmark, methods, cases):
    check(phase in ("screen", "full"), "expected screen or full")
    expected = list(cases(phase == "screen"))
    raw = Path(path).read_bytes()
    lines = raw.splitlines()
    check(len(lines) == len(expected), f"expected exactly {len(expected)} {phase} records")
    failures = []
    rows = [inspect(parse(line), pos, geo, phase, device, methods, failures)
            for line, (pos, geo) in zip(lines, expected)]
    summary = summarize(rows, methods)
    report = dict(benchmark=benchmark, phase=phase, sha256=sha256(raw).hexdigest(),
                  device=device, ram_bytes=RAM[device], methods=list(methods),
                  shapes=len(rows), trials=len(rows)*len(ORDER), values_per_pass=sum(r["values"] for r in rows),
                  exact_shapes=sum(r["exact"] for r in rows), exact=not failures, eligible=not failures,
                  failures=failures, summary=summary)
    if benchmark == "attention":
        report["lengths"] = {str(n): summarize([r for r in rows if r["n"] == n], methods) for n in (8192, 32704)}
    report["by_shape"] = [{k: v for k, v in row.items() if k != "times"} for row in rows]
    return report


def matrix(path, phase):
    return replay(path, phase, M5, "matrix", MATRIX, matrix_cases)


def attention(path, phase, device=M5):
    check(device in ATTENTION, "unexpected attention device")
    return replay(path, phase, device, "attention", ATTENTION[device], attention_cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument("--matrix", type=Path)
    kind.add_argument("--attention", type=Path)
    parser.add_argument("--phase", required=True, choices=("screen", "full"))
    parser.add_argument("--device", choices=RAM, default=M5)
    args = parser.parse_args()
    if args.matrix and args.device != M5:
        parser.error("the matrix probe requires Apple M5 Pro")
    try:
        result = (matrix(args.matrix, args.phase) if args.matrix else
                  attention(args.attention, args.phase, args.device))
        print(json.dumps(result, indent=2, allow_nan=False))
        if not result["exact"]:
            sys.exit("DISQUALIFIED   BF16 mismatch or nonfinite output")
    except Invalid as exc:
        sys.exit("INVALID   " + str(exc))
    except (OSError, LookupError, ArithmeticError, ValueError, TypeError, AttributeError) as exc:
        sys.exit("INVALID   malformed input (" + type(exc).__name__ + ")")
