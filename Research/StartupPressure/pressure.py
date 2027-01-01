"""Read only the two pinned, public verified summaries. All sizes in bytes."""
import hashlib
import json
from pathlib import Path

PINS = {
    "footprint-02": "6068ebf87c0afb25dbebcd9695b73cc965a4b31d511a1ccc3be5f016cf83b57e",
    "tight-01": "1a3c09f2f648af2c820febfa35d11cf6316b874f4d41247c20be90a970db6537",
}
PHASES = ("entry setup tokenizer opened wrapped loaded ready reserved prepared "
          "prefilled drained audited serialized scope_exit").split()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(root=Path(".")):
    evidence = root / "Review/docs/prefill/project-cycle2/evidence"
    result = []
    for name, pin in PINS.items():
        data = (evidence / name / "verified.json").read_bytes()
        require(hashlib.sha256(data).hexdigest() == pin, name + " digest")
        result.append(json.loads(data))
    return result


def preparation(row):
    memory = row["memory"]
    phases = memory["phase_counters"]
    require(sorted(phases, key=lambda k: phases[k]["start_ns"]) == PHASES, "phase order")
    points = [phases[k] for k in PHASES]
    peaks = [p["footprint_peak"] for p in points]
    require(peaks == sorted(peaks) and PHASES[peaks.index(peaks[-1])] == "prepared"
            and peaks[-1] == memory["timed_state_footprint_peak"], "footprint peak")
    require(all(0 <= p["footprint"] <= p["footprint_peak"] for p in points), "footprint")
    ready, reserve, end = points[6:9]
    require(ready["allocated"] == 0 and reserve["allocated"] == end["allocated"]
            == row["allocated_bytes"], "logical reserve")
    later = max(PHASES[9:], key=lambda k: phases[k]["footprint"])
    high = max(reserve["active"], end["active"], end["high"])
    transient = high - max(reserve["active"], end["active"])
    interval = memory["intervals"]["multirow"]
    require(transient == interval["mlx_above_endpoints"] and
            high == interval["mlx_peak_observed"], "MLX interval")
    return dict(first_rss_peak=memory["final_task_peak_first_seen"]["rss_peak"],
                reserve_peak_rise=reserve["footprint_peak"] - ready["footprint_peak"],
                preparation_peak_rise=peaks[-1] - reserve["footprint_peak"],
                footprint_peak=peaks[-1], end_gap=peaks[-1] - end["footprint"],
                later_phase=later, later_floor=phases[later]["footprint"],
                conditional_ceiling=peaks[-1] - max(reserve["footprint_peak"],
                                                    phases[later]["footprint"]),
                mlx_above_endpoints=transient, mlx_cached_at_end=end["cached"],
                sampled_peak=row["process"]["sampled_peak_bytes"])


def analyze(foot, tight):
    for panel in (foot, tight):
        require(panel["complete"] and panel["failure"] is None and
                panel["verified"] == len(panel["rows"]) == 8, "incomplete")
        for i, row in enumerate(panel["rows"]):
            require(row["index"] == i and row["matched_ids"] == 64 and not row["issues"]
                    and row["process"]["missed_polls"] == 0, "invalid row")
    results = []
    for n, rep in [(8192, 1), (32704, 2)]:
        for doc in ("dictionary", "logbook"):
            job = f"{doc}-current-{n}-{rep}"
            old, new = ([r for r in foot["rows"] if r["job"] == name]
                        for name in (job.replace("current", "original"), job))
            arms = [r for r in tight["rows"] if r["job"] == job]
            require(len(old) == len(new) == 1 and len(arms) == 2 and
                    sorted(r["tight_request"] for r in arms) == [0, 1], "pair")
            old, new = old[0], new[0]
            stock, small = sorted(arms, key=lambda r: r["tight_request"])
            require(new["route"] == stock["route"] == small["route"] and
                    all(r["tight_request"] == r["tight_decision"] for r in arms), "route")
            for key in ("active_bytes", "active_sha256", "prompt_after_sha256",
                        "correct_positions", "exact_answer"):
                require(len({r[key] for r in (old, new, stock, small)}) == 1, key)
            pitch = ((n + 64 + 511) // 512) * 512
            require(stock["pitch"] == pitch + 1024 and small["pitch"] == pitch and
                    old["allocated_bytes"] == new["allocated_bytes"] == stock["allocated_bytes"]
                    and all(r["allocated_bytes"] == r["pitch"] * 46080 and
                            r["active_bytes"] == (n + 63) * 46080 for r in arms), "capacity")
            original, current = preparation(old), preparation(new)
            delta = {k: current[k] - original[k] for k in
                     ("footprint_peak", "sampled_peak", "mlx_above_endpoints", "mlx_cached_at_end")}
            reduction = {k: small[k] - stock[k] for k in
                         ("allocated_bytes", "sampled_peak_bytes", "reported_footprint_peak", "lifetime_rss")}
            results.append(dict(job=job, correct_fields=new["correct_positions"],
                                original_first=old["index"] < new["index"],
                                stock_first=stock["index"] < small["index"],
                                stock_capacity=stock["allocated_bytes"], active=new["active_bytes"],
                                original=original, current=current, current_minus_original=delta,
                                tight_minus_stock=reduction))
    return results


if __name__ == "__main__":
    print(json.dumps(analyze(*load()), indent=2))
