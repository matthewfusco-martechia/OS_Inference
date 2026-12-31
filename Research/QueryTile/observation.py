"""Replay the public aggregates and reproduce the exact scalar answer. No dispatch."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
T = runpy.run_path(str(HERE / "tile.py"))
need = T["need"]
GAP = 1_500_000_000


def load():
    raw = (HERE / "observed.json").read_bytes()
    need(sha256(raw).hexdigest() == "6f3d9c08b82be07b74719928ad43cd4ec55d9188e24b6e40b450fc1aec40d51a",
         "redacted record changed")
    return json.loads(raw)


def check_stage(stage):
    need(stage["external_ac"] is True and stage["group_empty"] is True, "power or group")
    for k in ("charge", "memory_free"):
        need(type(stage[k]) is int and 32 <= stage[k] <= 100, "reserve")
    cpu, gpu = stage["cpu_idle"], stage["gpu_busy"]
    need(len(cpu) == len(gpu) == 4 and all(len(pair) == 2 for pair in cpu), "samples")
    need(all(type(v) is int and 65 <= v <= 100 for pair in cpu for v in pair)
         and all(type(v) is int and 0 <= v <= 15 for v in gpu), "load")
    exits = stage["exits"]
    need(set(exits) == {"child", "wrapper", "supervisor", "reap"}, "status coverage")
    need(all(type(v) is int and v == 0 for v in
             [*exits.values(), stage["swap_in_delta"], stage["swap_out_delta"]]), "exit or swap")


def coverage(data):
    phases = "ready startup grant poll done final release eof reap".split()
    records = data["events_ns"]
    need([r[0] for r in records] == phases, "event sequence")
    stops = dict(records)
    times = [0] + list(stops.values())
    need(all(type(v) is int for v in times) and all(a < b for a, b in zip(times, times[1:]))
         and stops["ready"] <= 10**9 and stops["reap"] < 20 * 10**9
         and stops["reap"] - stops["release"] <= 10**9, "child clock")
    need(stops["grant"] - stops["ready"] <= GAP and stops["release"] - stops["done"] <= GAP,
         "acknowledgments")
    ages, peak = [0], 0
    need(len(data["samples"]) == 3, "missing observation")
    for row, before, after in zip(data["samples"], ("ready", "grant", "done"),
                                   ("startup", "poll", "final")):
        need(len(row) == 5 and all(type(v) is int and v >= 0 for v in row), "memory fields")
        us, resident, wired, mapped, mapped_wired = row
        age = us * 1000
        need(stops[before] < age <= stops[after], "barrier order")
        need(mapped <= resident and mapped_wired <= wired, "mapped bounds")
        estimate = max(wired, resident + max(0, mapped_wired - mapped))
        need(0 < estimate < 12 << 30, "process estimate")
        peak = max(peak, estimate)
        ages.append(age)
    ages.append(stops["reap"])
    gaps = [b - a for a, b in zip(ages, ages[1:])]
    need(min(gaps) > 0 and max(gaps) <= GAP, "coverage")
    return peak, max(gaps)


def analyze(data):
    history = data["predecessors"]
    need(history["transport"] == "passed" and history["first_build"] == "refused_before_compiler"
         and history["first_guard"] == "swap" and history["terminal_pages"] is None
         and all(type(history[k]) is int and history[k] == 1 for k in ("first_wrapper", "first_supervisor"))
         and history["stability_changes"] == 0 and history["stability_samples"] == 61
         and history["stability_seconds"] >= 300, "historical decisions")
    for key in ("build", "observation"):
        check_stage(data[key])
    host = data["host"]
    need(host["gpu"] == "Apple M5 Pro" and host["memory_gib"] == 48
         and host["math"] == "runtime_default" and host["metal"] == "4.0", "scope")
    original = T["report"]()
    raw = T["original_tile"]()
    tile, _ = T["scalar"](raw)
    inp = data["inputs"]
    need(inp["tile_sha256"] == T["digest"](raw) and inp["tile_bytes"] == len(raw) and
         type(inp["panels"]) is int and inp["panels"] == 1 and
         inp["shader_sha256"] == original["capture_shader_sha256"], "input")
    observed = data["observed"]
    need(observed["bytes"] == len(tile) and observed["sha256"] == T["digest"](tile) and
         observed["first_fp32"] == tile[:4][::-1].hex() and
         type(observed["different_words"]) is int and observed["different_words"] == 0 and
         observed["first_mismatch"] is None, "signed words")
    need(data["role"] == "retired" and data["timing"] is data["service"] is False, "scope creep")
    peak, gap = coverage(data)
    return dict(helper_matching_words=len(tile)//4, first=observed["first_fp32"],
                earlier_low_bytes=original["observed_low_byte"], earlier_full_words=None,
                sampled_bytes=peak, largest_gap_ns=gap, timing_eligible=False, role="retired")


if __name__ == "__main__":
    print(json.dumps(analyze(load()), sort_keys=True))
