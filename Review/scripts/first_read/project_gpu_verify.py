"""Offline replay of paired unmodified/Metal prompt diagnostics.

    python3 -I -B -S project_gpu_verify.py OUT/records --pin PLAN_SHA256

Each GPU interval is one captured command, not a kernel count. Clocks
have independent origins. Gaps can include other, unobserved commands.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
v = runpy.run_path(str(HERE/"schedule_verify.py"))
p = runpy.run_path(str(HERE/"project_gpu_run.py"))
check, fields, parse, digest, pinned = (v[k] for k in ("check", "fields", "parse", "digest", "pinned"))
LABELS = ("input", "qkv", "cacheWrite", "expansion", "attention", "output", "post",
          "gateUp", "activation", "down")
GIB = 2**30
S = 10**9
GOALS = HERE.parents[1]/"docs/prefill/scheduling/m5/summary.json"
GOAL_PIN = "1c876ecbe89226a2047ed96dda7349f52f42d0416aa08e958f9ef2c696c9f8a0"


def expected(n, cache):
    width = 2048 if n == 8192 else 2044
    for chunk in range(n//width):
        start = chunk * width
        m = min(width, n - 1 - start)
        hidden, ff, kv = m*5120*2, m*17408*2, m*1024*4
        sizes = (hidden, hidden + kv, cache//40 + kv + (hidden if n == 32704 and chunk else 0),
                 4096*(start+m), hidden, hidden, hidden,
                 ff*(2 if n == 8192 else 1), ff, hidden)
        for layer in range(39):
            for index, logical in enumerate(sizes):
                if (index == 3 and not chunk) or (index == 8 and n == 32704):
                    continue
                yield [chunk, layer, index, m, logical]


def intervals(windows):
    end = union = largest_gap = gaps = 0
    for a, b in sorted(windows):
        largest_gap = max(largest_gap, a-end)
        gaps += max(0, a-end)
        union += max(0, b-max(a, end))
        end = max(end, b)
    return dict(covered_s=union/S, gaps_s=gaps/S, largest_gap_ms=largest_gap/1e6, span_s=end/S)


def trace_summary(data, trial, clean):
    counters = ("counter_sets", "dispatch_sampling", "stage_sampling", "traffic_counter_names")
    sizes = ("window_ns", "initial_active", "peak_active")
    n, cache = trial["n"], trial["cache_allocated_bytes"]
    check(type(data) is dict and set(data) == {"n", "max_pending", "rows", *counters, *sizes},
          "bad profile fields")
    fields(data, "profile", n=n, max_pending=6)
    check(n in (8192, 32704) and all(type(data[k]) is int and data[k] > 0 for k in sizes)
          and all(type(data[k]) is bool for k in counters[1:3])
          and all(type(data[k]) is int and data[k] >= 0 for k in counters[::3]), "bad profile counters")
    window, peak, ram = data["window_ns"], data["peak_active"], trial["ram_bytes"]
    check(window <= trial["ttft_s"]*S and data["initial_active"] <= peak <= ram, "invalid profile bounds")
    rows = data["rows"]
    check(type(rows) is list and len(rows) == (1521 if n == 8192 else 5577), "missing Metal command")
    host, gpu, stages = [], [], {}
    previous = throttle = gpu_ns = active = cached = device = 0
    for row, spec in zip(rows, expected(n, cache), strict=True):
        check(type(row) is list and len(row) == 13 and all(type(t) is int and t >= 0 for t in row)
              and row[:5] == spec, "unexpected command for " + str(spec))
        stage, size = LABELS[spec[2]], spec[4]
        t0, t1, a, b, use, free, alloc, pause = row[5:]
        check(previous + pause <= t0 < t1 <= window and a < b <= window, "invalid command timing")
        check(0 < use <= peak and free <= ram and 0 < alloc <= ram, "invalid memory reading")
        previous = t1
        host.append((t0, t1))
        gpu.append((a, b))
        active, cached, device = max(active, use), max(cached, free), max(device, alloc)
        throttle += pause
        gpu_ns += b-a
        s = stages.setdefault(stage, dict(count=0, gpu_ns=0, submit_ns=0, logical_output_bytes=0))
        s["count"] += 1
        s["gpu_ns"] += b-a
        s["submit_ns"] += t1-t0
        s["logical_output_bytes"] += size
    check(min(a for a,b in gpu) == 0, "unanchored GPU clock")
    for s in stages.values():
        s["command_share_pct"] = 100*s["gpu_ns"]/gpu_ns
    host, gpu = intervals(host), intervals(gpu)
    host["trailing_s"] = (window-previous)/S
    host["open_including_throttle_s"] = throttle/S
    gpu["sum_s"] = gpu_ns/S
    gpu["overlap_s"] = (gpu_ns-round(gpu["covered_s"]*S))/S
    parts = {k: s["gpu_ns"] for k,s in stages.items()}
    parts["projections"] = sum(parts[k] for k in ("qkv", "output", "gateUp", "down"))
    parts["ffn"] = parts["gateUp"] + parts.get("activation", 0) + parts["down"]
    parts["input_post"] = parts["input"] + parts["post"]
    goal = parse(pinned(GOALS, GOAL_PIN))["lengths"][str(n)]["target_s"]
    return dict(clean_s=clean["ttft_s"], profile_s=trial["ttft_s"], prompt_window_s=window/S,
                clean_peak_gib=clean["peak_gib"], profile_peak_gib=trial["peak_gib"],
                instrumented_delta_pct=100*(trial["ttft_s"]/clean["ttft_s"]-1),
                prior_goal_s=goal, required_vs_clean_pct=100*(1-goal/clean["ttft_s"]),
                commands=len(rows), matched_predictions=v["matches"](trial, clean),
                peak_bytes=dict(initial_mlx=data["initial_active"], mlx=peak, observed_active=active,
                                observed_cached=cached, observed_device_allocated=device),
                host=host, gpu=gpu, public_counters={k:data[k] for k in counters},
                stages=stages, command_shares_pct={k:100*x/gpu_ns for k,x in parts.items()})


def verify(folder, pin):
    old, controls = v["archive"]()
    plan = parse(pinned(folder/"plan.json", pin))
    check(type(plan) is dict and set(plan) == {"builds", "stage_sha256", "scripts", "schedule"},
          "unexpected registration")
    fields(plan, "plan", schedule=p["ORDER"], stage_sha256=p["RECEIPT"],
           scripts={k:sha256((HERE/k).read_bytes()).hexdigest()
                    for k in ("project_gpu_run.py", "schedule_run.py", "low_run.py")})
    builds, used = plan["builds"], set(v["DIAGS"].values()) | {
        spec["binary"] for specs in old.values() for spec in specs.values()}
    check(type(builds) is dict and set(builds) == {"8192", "32704"}, "unexpected lengths")
    for n, binary in p["base"]["NAMES"].items():
        size, spec = str(n), builds[str(n)]
        ref = old[size]["reference"]
        check(type(spec) is dict and set(spec) == {"current", "gpu"} and spec["current"] == ref,
              "changed installed control")
        ch = spec["gpu"]["binary"]
        check(digest(ch) and ch not in used and spec["gpu"] == dict(ref, binary=ch, build=binary),
              "unexpected diagnostic")
        used.add(ch)
    schedule = plan["schedule"]
    actual = {f.name for f in folder.iterdir() if f.name.startswith(("audit-", "dictionary-", "logbook-"))}
    check(actual == {name+ext for name in schedule for ext in (".json", ".clock.json")}
          | {name+".metal.json" for name in schedule if "-gpu-" in name}, "unexpected trial files")
    traces = v["load_traces"](folder, schedule)
    last, summary = (0,0), {}
    for name in schedule:
        _, arm, n = name.split("-")
        row = parse((folder/(name+".json")).read_bytes())
        clock = parse((folder/(name+".clock.json")).read_bytes())
        reference = controls[n,"dictionary"]
        v["observation"](row, name, builds[n][arm], reference)
        fields(row, name, token_ids=reference["token_ids"])
        last, power, gap = v["clocks"](clock, row, name, last)
        interval = v["trace"](traces[name], row, name)
        if arm == "current":
            clean, src, interruption, sampling = row, power, gap, interval
        else:
            check(power == src, "power changed between trials")
            data = parse((folder/(name+".metal.json")).read_bytes())
            summary[n] = dict(trace_summary(data, row, clean), power=src,
                              max_abs_clock_gap_s=max(interruption, gap),
                              max_sampling_interval_s=max(interval, sampling))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--pin", required=True)
    args = ap.parse_args()
    print(json.dumps(verify(args.folder, args.pin), indent=2, allow_nan=False))
