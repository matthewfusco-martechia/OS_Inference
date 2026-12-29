"""Describe observable memory in frozen warm and combined panels. Never issue bounds."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
BANK = HERE.parents[1] / "docs/prefill/project-cycle2/evidence"
WARM = {
    8192: ("w-screen-8192-02", "26719f9bed368621de5cae62b1a763bf8c4433cd163da7ce1202735cdfa10016"),
    32704: ("w-screen-32704-01", "681290a37af501cf0627142fbaf3c021f048c5af0ad0b0c1cf992efbed27a3d9"),
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def helper(name, pin):
    path = HERE.parent / name
    check(path.resolve() == path and sha256(path.read_bytes()).hexdigest() == pin, "changed audit dependency")
    return runpy.run_path(str(path))


BASE = helper("ProjectAdmissionReview/review.py", "9f44e1daec63aa39815dfc9b59532e6558e091387f090da22ff79bb37508eb3e")
LIVE = helper("ProjectLiveCheck/check_warm.py", "39112c576a3025dea325015d400de665ce0ebf75e93d152d199924d7a4d14411")


def observe(row, plan, run, i):
    event, = row["events"]
    marker = row["marker"]
    cmd = plan["commands"][i]
    check(row["index"] == i and row["arm"] == plan["arms"][i] == run["arm"]
          and row["trace"]["command"] == cmd == run["command"]
          and row["trace"]["binary_sha256"] == plan["binary"]
          and row["ack_ns"] >= marker["after"]["at_ns"], "command mismatch")
    proof = LIVE["verify"](event, plan["controls"], cmd[1], marker, row["arm"])
    samples = BASE["samples"](row)
    peak = max(point[1] for point in samples)
    before, after = marker["before"], marker["after"]
    check(peak == run["sampled_peak_bytes"] and after["peak_mlx_bytes"] == run["peak_mlx_bytes"]
          and after["peak_resident_bytes"] == run["lifetime_rss_bytes"]
          and after["peak_footprint_bytes"] == run["lifetime_footprint_bytes"]
          and before["cache_mlx_bytes"] == 0, "memory summary mismatch")
    chat = event["chat"]
    jobs = [chat] if event["mode"] == "alone" else [event["agent_a"], event["agent_b"], chat]
    private = sum(job["admission"]["tail"] for job in jobs)
    public = sum(job["admission"]["candidate"] for job in jobs)
    delta = after["active_mlx_bytes"] - before["active_mlx_bytes"]
    check(private + public == run["retention_bytes"] and delta == private,
          "archived end-of-run allocation relation changed")
    return dict(mode=event["mode"], active_before_bytes=before["active_mlx_bytes"],
                active_change_bytes=delta, retained_private_bytes=private, retained_prefix_bytes=public,
                retained_total_bytes=run["retention_bytes"], cache_after_bytes=after["cache_mlx_bytes"],
                sampled_peak_bytes=peak, peak_mlx_bytes=after["peak_mlx_bytes"],
                rss_high_water_bytes=after["peak_resident_bytes"],
                footprint_high_water_bytes=after["peak_footprint_bytes"],
                required_kv_bytes=proof["peak_required_kv_bytes"],
                chat_samples=sum(chat["begin_ns"] <= t <= chat["return_ns"] for t, _, _ in samples))


def summarize(rows):
    def one(key):
        values = {r[key] for r in rows}
        check(len(values) == 1, "incomparable series for " + key)
        return values.pop()
    def maximum(key):
        return max(r[key] for r in rows)
    return dict(processes=len(rows), no_sample_during_chat=sum(r["chat_samples"] == 0 for r in rows),
                **{key:one(key) for key in ("active_before_bytes", "active_change_bytes",
                     "retained_private_bytes", "retained_prefix_bytes", "retained_total_bytes")},
                **{key:maximum(key) for key in ("sampled_peak_bytes", "peak_mlx_bytes",
                     "rss_high_water_bytes", "footprint_high_water_bytes", "required_kv_bytes")},
                max_cache_after_bytes=maximum("cache_after_bytes"))


def review(n):
    original, reports = BASE["evidence"](n)
    # The combined reader and the warm reader have separate execution identities.
    combined = {}
    for i in range(9, 13):
        BASE["analyze"](n, original, reports, i)
        run = reports[i]
        combined[run["switches"]] = {k:run[k] for k in
            ("required", "retained", "deferred", "peak_mlx_bytes", "sampled_peak_bytes")}

    name, stamp = WARM[n]
    data = BANK / name / "data"
    read = BASE["read"]
    registry = read(data, "registry.json", stamp)
    plan = read(data, "plan.json", registry["pin"])
    report = read(data, "verified.json", registry["report_sha256"])
    check(plan["study"] == "warm" and plan["profile"] == "screen" and plan["n"] == n
          and plan["cap_bytes"] == BASE["LIMIT"] and report["pin"] == registry["pin"]
          and report["summary"]["complete"] is True and len(report["runs"]) == 16
          and set(registry["files"]) == {f"{i:02}.json" for i in range(16)}, "wrong warm screen")
    for i, control in enumerate(plan["controls"]):
        check(control == {k:original[i + 3]["events"][0][k] for k in control}, "changed reference")
    cases = []
    for i, run in enumerate(report["runs"]):
        key = f"{i:02}.json"
        row = read(data, key, registry["files"][key])
        check(row["pin"] == registry["pin"], "different plan")
        cases.append(observe(row, plan, run, i))
    warm = {mode:summarize([r for r in cases if r["mode"] == mode]) for mode in ("alone","deadline","decode")}
    return dict(n=n, combined_registry=BASE["SEALS"][n], combined=combined,
                warm_registry=stamp, warm=warm, adapter_status="OSC_METRIC_MISSING", bounds=None,
                absent=["current device, request, route, lease and ledger generations",
                        "canonical mapping, KV and workspace allocation identities",
                        "fixed resident upper bound, outstanding and protected reservations",
                        "route-specific scratch bound, generation and validity window"])


if __name__ == "__main__":
    print(json.dumps([review(n) for n in WARM], indent=2, sort_keys=True, allow_nan=False))
