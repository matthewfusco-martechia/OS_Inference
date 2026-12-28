"""Offline research comparison. Reads pinned JSON only. Never dispatches a workload."""
import argparse
from decimal import Decimal as D
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
INDEX = "e4be312953bed9cd79838c2fa1bb79358e4751273cf81b13ed735db59bdca7e2"
PRIOR = "f00d709deaa8706401529fdce26e18aec89fdb4e"
M4, M5 = "Apple M4", "Apple M5 Pro"
WIDTH = {8192: 2048, 32704: 2044}
TASKS = ("dictionary", "logbook")
EV = "project-cycle/evidence/"
FALLBACK = "unmodified_reference"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def encoded(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def read(path, expected):
    check(path.is_file() and not path.is_symlink() and path.stat().st_size <= 65536, "input file")
    blob = path.read_bytes()
    check(digest(blob) == expected, "changed evidence " + path.name)
    return json.loads(blob, parse_float=D)


def inputs(repo):
    registry = read(HERE/"inputs.json", INDEX)
    data, pins = {}, {}
    for name, pin in registry.items():
        key = name.removeprefix("docs/prefill/").removesuffix(".json")
        path = Path(repo)/name
        check(path.resolve().is_relative_to(Path(repo).resolve()), "input outside evidence root")
        data[key] = read(path, pin)
        pins[key] = pin
    return data, pins


def sec(x):
    return format(D(x).normalize(), "f")


def mean_s(x):
    # Two integer-nanosecond samples imply a half-ns grid. A few archived
    # means contain binary floating point noise much smaller than one ps.
    check(type(x) in (D, int) and 0 < x < 1000, "wait")
    value = (x*D(2_000_000_000)).to_integral_value()/D(2_000_000_000)
    check(abs(value-x) < D("1e-12"), "unexpected clock precision")
    return value


def pct(a, b):
    return sec(((a-b)*100/a).quantize(D("0.000001")))


def goals(original, current):
    original, current = D(original), D(current)
    result = dict(original_s=sec(original), current_s=sec(current), saved_pct=pct(original,current))
    for percent in (30, 60):
        target = original*(100-percent)/100
        result[str(percent)] = dict(max_s=sec(target), gap_s=sec(current-target), met=current<=target)
    return result


def pair_mean(rows):
    check(set(rows) == set(TASKS), "two documents required")
    for t in TASKS:
        x = mean_s(rows[t])
        check(x*10**9 == (x*10**9).to_integral_value(), "expected integer ns")
    return sum(rows.values(), D(0))/2


def comparison(control, new, wins):
    a, b = pair_mean(control), pair_mean(new)
    saved = {k:sec(control[k]-new[k]) for k in TASKS}
    count = sum(new[k] < control[k] for k in TASKS)
    check(type(wins) is int and wins == count, "paired wins")
    return dict(control_s=sec(a), candidate_s=sec(b), saved_pct=pct(a,b), saved_s=saved, wins=count)


def split(rows, arm):
    return {doc:rows[doc][arm+"_s"] for doc in TASKS}


def validate_m5_pair(row, n):
    proof = row["audit"]
    check(proof["active_bytes"] == n*46080 and proof["cache_match"] is True and
          proof["archived_sha256"] == proof["candidate_sha256"] == proof["current_sha256"]
          and proof["matched_predictions"] == proof["archived_matches"] == 64, "dictionary cache")
    check(row["cache_match"] is row["fidelity"] is True and row["matched_predictions"] == 128
          and 0 < row["peak_gib"] < 12 and row["eligible"] is False, "M5 screen")
    for r in row["pairs"].values():
        check(r["matched_predictions"] == r["archived_matches"] == r["current_archived_matches"] == 64,
              "timed parity")
    pair = comparison(split(row["pairs"], "current"), split(row["pairs"], "candidate"), row["faster_on"])
    check(pair["wins"] < 2 and sec(mean_s(row["candidate_s"])) == pair["candidate_s"]
          and sec(mean_s(row["current_s"])) == pair["control_s"], "unreviewed M5 pair")
    return pair


def profile(manifest, device, n, build):
    # A lookup is an identification of archived controls only. Bind all
    # five checkpoint files and the full settings/header/binary combination.
    files = manifest["profile_sha256"]
    check(len(files) == 5 and manifest["prefill_step"] == 2048 and manifest["row_bytes"] == 46080
          and manifest["cache_bits"] == 4 and manifest["generation_limit"] == 64, "profile")
    return dict(device=device, ram_gib=48 if device==M5 else 24, tokens=n, width=WIDTH[n],
                power="Battery Power" if device==M5 else "prior AWS M4, power unrecorded",
                workload="dictionary + logbook at f00d709", checkpoint="Qwen3-14B affine4",
                model_sha256=digest(encoded({k:v for k,v in files.items() if k!="tokenizer.json"})),
                tokenizer_sha256=files["tokenizer.json"], rope_type="yarn", yarn_factor=4, original_positions=32768,
                kv_format="affine", kv_bits=4, kv_group=64, current="BF16", reused_tokens=0, greedy_ids=64,
                grouped_prefill=device==M4, build_sha256=digest(encoded(build)))


def m5(data, pins, n):
    size, key = str(n), f"scheduling/m5-{n}-plan"
    result = data[f"scheduling/m5/{n}/verified"]
    summary = data["scheduling/m5/summary"]
    audit = result["lengths"][size]
    previous = summary["lengths"][size]
    build = data[key]["builds"][size]["current"]
    check(result["status"] == "verified" and result["plan_sha256"] == pins[key]
          and result["device"] == summary["device"] == M5 and previous["power"] == audit["power"] == "Battery Power"
          and audit["max_abs_clock_gap_s"] < D(".5") and audit["memory"]["samples"] > 0
          and audit["current"]["build"] == build["build"] and not audit["qualifying"], "M5 registry")
    current = previous["routes"]["current"]
    a, b = mean_s(previous["original_s"]), mean_s(current["mean_s"])
    check(current["matched_ids"] == 128 and current["active_cache_matches"] is True
          and b == mean_s(audit["current"]["mean_s"]) and previous["original_peak_gib"] < 12
          and 0 < current["peak_gib"] < 12, "M5 baseline")
    pairs = {}
    for tag, alt in audit["variants"].items():
        pair = validate_m5_pair(alt, n)
        check(pair["control_s"] == sec(b) and pair["wins"] == 0 and
              previous["routes"][tag]["fields_correct"] == current["fields_correct"], "M5 alternative")
        pairs[tag] = dict(pair, decision="retire")
    return dict(profile=profile(data["project-verification/manifest"],M5,n,build),
                research_control=build["build"], waits=goals(a,b), fields_of_16=current["fields_correct"],
                sampled_peak_gib=sec(current["peak_gib"]), comparisons=pairs,
                scope="Earlier battery study. Original ran separately after the paired screen.")


def m4(data, pins, n):
    size, key = str(n), "low-precision/m4/builds"
    prior = data["low-precision/m4/verified"]
    builds = data[key]["builds"][size]
    old, new = builds["reference"], builds["core"]
    row = prior["lengths"][size]
    audit = row["audit"]
    check(prior["status"] == "verified" and prior["host"] == "m4" and prior["builds_sha256"] == pins[key]
          and prior["trials"] == 12 and prior["audits"] == 4 and old["binary"] == new["binary"]
          and old["headers"]["gemm.h"] != new["headers"]["gemm.h"], "prior M4 build identity")
    check(row["matches"] == row["original_matches"] == 128 and row["timed_fidelity"] is True
          and audit["matched_predictions"] == 64 and audit["cache_match"] is True
          and audit["active_bytes"] == n*46080 and audit["original_sha256"] == audit["core_sha256"]
          and row["original_correct"] == row["reference_correct"] == row["candidate_correct"], "prior M4 parity")
    for arm in ("original", "reference", "candidate"):
        check(pair_mean(split(row["pairs"],arm)) == mean_s(row[arm+"_s"]) and 0 < row[arm+"_gib"] < 12,
              "M4 waits or memory")
    a, b = mean_s(row["original_s"]), mean_s(row["reference_s"])
    low = comparison(split(row["pairs"],"reference"),split(row["pairs"],"candidate"),row["wins"])
    check(low["wins"] == (1 if n==8192 else 2), "M4 review required")
    low.update(build=new["build"],decision="retire" if n==8192 else "research only, require unseen pairs",
               max_control_prelaunch_gpu_pct=row["reference"]["max_gpu_busy_pct"])
    if n == 32704:
        repeat = data["low-precision/repeat"]
        docs = repeat["documents"]
        for task in TASKS:
            arms = docs[task]["arms"]
            check(all(r["original_matches"] == 64 and r["pre_run_gpu_pct"] == 0 and r["peak_gib"] < 12
                      for r in arms.values()), "M4 repeats")
        rerun = comparison(*({t:docs[t]["arms"][arm]["seconds"] for t in TASKS}
                             for arm in ("reference","core")),repeat["wins"])
        check(rerun["wins"] == 2 and repeat["all_match"] is True and
              rerun["control_s"] == sec(mean_s(repeat["reference_s"])) and
              rerun["candidate_s"] == sec(mean_s(repeat["candidate_s"])), "M4 repeat summary")
        low.update(reverse_same_documents=rerun)
    return dict(profile=profile(data["project-verification/manifest"],M4,n,old),
                research_control=old["build"], waits=goals(a,b), fields_of_16=row["reference_correct"],
                sampled_peak_gib=sec(row["reference_gib"]), comparisons=dict(low_precision=low),
                scope="Prior AWS study. Original versus candidate dictionary KV audited. No direct current KV audit here.")


def pending(data):
    plan = data["scheduling/m4-plan"]
    arms = ("current","matrix","attention","combined")
    jobs = []
    for n in WIDTH:
        for task in ("audit",*TASKS):
            order = reversed(arms) if task=="logbook" else arms
            jobs.extend(f"{task}-{arm}-{n}" for arm in order)
        previous = data["low-precision/m4/builds"]["builds"][str(n)]["reference"]
        current = plan["builds"][str(n)]["current"]
        check(all(current[k]==previous[k] for k in ("binary","settings","headers")), "M4 control")
        audit = data["low-precision/m4/verified"]["lengths"][str(n)]["audit"]
        check(plan["expected"][f"audit-{n}"]["cache_sha256"] == audit["original_sha256"], "M4 expected")
    check(plan["jobs"] == jobs and len(jobs)==24, "unrecognized M4 plan")
    return dict(decision="pending", registered=len(jobs), audits=8, timings=16, observed_here=0,
                arms=list(arms), waits=None, scope="Registration only. Expected results are prior controls.")


def synthetic(data, name, method):
    trial = data[EV+name+"/verified"]
    long = trial["lengths"]["32704"]
    check(trial["exact"] is True and trial["failures"]==[] and trial["methods"]==["resident",method]
          and trial["shapes"]==18 and trial["trials"]==288 and long["rounds"]==120, "microprobe")
    shapes = [(n,i,min(width,n-i-1)) for n,width in WIDTH.items() for i in range(width,n-1,width)]
    check([(x["n"],x["start"],x["m"]) for x in trial["by_shape"]]==shapes
          and all(x["exact"] is True for x in trial["by_shape"]), "shape coverage")
    a,b = (sum(s["median_ns"][arm] for s in trial["by_shape"] if s["n"]==32704)/D(10**6)
           for arm in trial["methods"])
    wins = long["vs_resident"][method]["faster_rounds"]
    check(long["sum_median_ms"]=={"resident":a,method:b}, "sum of medians")
    if method=="panels":
        probe = data[EV+"panels/verified"]["microprobe"]
        check(trial["device"]==M5 and probe["sha256"]==trial["sha256"] and probe["long_shapes"]==long,
              "panel link")
        decision = "whole-document comparison supersedes this probe"
    else:
        check(trial["advance_to_first_reads"] is trial["eligible_for_release"] is False and
              trial["minimum_long_saving_pct"]==10 and trial["short_fallbacks"]==3 and
              trial["power"]=="AC Power" and trial["swapouts"]==0 and wins==0 and 10*b>9*a,
              "unexpected synthetic gate")
        decision = "retire and pause, no whole-document evidence"
    return dict(decision=decision, sum_control_ms=sec(a), sum_candidate_ms=sec(b),
                saved_pct=pct(a,b), wins_of_120=wins)


def native(data, pins, name, n):
    path = EV+name+"/"
    summary = data[path+"verified"]
    plan = data[path+"records/plan"]
    arms = ["original","current"]+(["bridge"] if n==8192 else [])+["candidate"]
    schedule = ([f"audit-{x}-{n}" for x in arms[1:]+["fallback"]] +
                [f"dictionary-{x}-{n}" for x in arms]+[f"logbook-{x}-{n}" for x in reversed(arms)])
    check(summary["status"]=="replayed" and summary["n"]==n and summary["power"]=="AC Power"
          and summary["max_abs_clock_gap_s"] < D("0.5") and summary["eligible_for_repetition"] is False
          and summary["pin"]==pins[path+"records/plan"] and plan["schedule"]==schedule
          and plan["builds"]["current"]==data[f"scheduling/m5-{n}-plan"]["builds"][str(n)]["current"]
          and plan["builds"]["original"]["build"]=="ref", "AC control")
    timings = summary["timed"]
    check(set(timings)==set(arms) and all(t["matched_predictions"]==128 and 0<t["peak_gib"]<12
                                         for t in timings.values()), "AC predictions or memory")
    result = dict(n=n, control=plan["builds"]["current"]["build"],
                  matched="bridge" if n==8192 else "current", cache_and_fallback=True,
                  waits=goals(mean_s(timings["original"]["mean_s"]),mean_s(timings["current"]["mean_s"])),
                  candidate_s=sec(mean_s(timings["candidate"]["mean_s"])), decision="retire",
                  candidate_peak_gib=sec(timings["candidate"]["peak_gib"]))
    if name=="panels":
        check(summary["active_cache_and_fallback_match"] is True and
              plan["probe_sha256"]==summary["microprobe"]["sha256"] and
              all(t["fields_correct"]==4 for t in timings.values()), "panel fallback")
        result["vs_current"] = validate_m5_pair(summary["candidate_vs_current"],n)
    else:
        check(summary["cache_match_and_exact_fallback"] is True and summary["active_bytes"]==46080*n
              and summary["audit_count"]==len(arms) and summary["matched_control"]==arms[-2],
              "residual audit")
        for t in timings.values():
            check(pair_mean(t["documents"])==mean_s(t["mean_s"]), "AC averages")
        for arm in arms[1:-1]:
            result["vs_"+arm] = comparison(timings[arm]["documents"],timings["candidate"]["documents"],
                                          summary["candidate_vs"][arm]["wins"])
        if n==8192:
            check(plan["builds"]["bridge"]==data["scheduling/m5-32704-plan"]["builds"]["32704"]["current"]
                  and result["vs_bridge"]["wins"]<2, "missing matched bridge")
    check(result["vs_current"]["wins"]<2 and result["vs_current"]["candidate_s"]==result["candidate_s"]
          and result["vs_current"]["control_s"]==result["waits"]["current_s"], "AC gate")
    return result


def report(repo):
    data,pins = inputs(repo)
    controls = {host:{str(n):fn(data,pins,n) for n in WIDTH} for host,fn in ((M5,m5),(M4,m4))}
    return dict(prior_revision=PRIOR, inputs_sha256=INDEX, release_route=FALLBACK,
                eligible_for_release=False, archived_controls=controls, m4_schedule=pending(data),
                m5_ac_documents={k:native(data,pins,k,n) for k,n in
                                 (("epilogue-8192",8192),("epilogue-32704",32704),("panels",32704))},
                m5_synthetic_only_32704={name:synthetic(data,name,method) for name,method in
                    (("layout-01","panels"),("lookahead-01","lookahead"),("adjacent-01","adjacent"))},
                clock="Prepared input after load to first greedy ID, zero reuse. Seconds are decimal strings.",
                cautions=[
                    "Keep each power source and old host separate. M4 missed one of its sampling attempts.",
                    "The five-file checkpoint is a required comparison profile. Older results lack per-run file attestation.",
                    "Trust the pinned prior replays for the fresh, no-swap and numerical checks they perform.",
                    "Summed synthetic medians include conversion and synchronization. They do not measure prompt waits."],
                mandatory=[
                    "Match device, RAM, weights, tokenizer, position and KV settings, width, builds, headers and power.",
                    "Use clean processes, identical prepared IDs, no reused rows, no competing load and no inherited tuning.",
                    "Match all 64 predictions per document, original field scorer and active cache bytes and digest.",
                    "Verify fallback, completed runs, clocks, sampled process peak below 12 GiB and zero new swap-outs.",
                    "Win both documents against current and matched controls, then confirm on unseen inputs in reverse order.",
                    "Repeat packaged Mac checks, including aligned 14B coding and 16K ratios >=0.97 versus MLX, "
                    "16K footprint <=50%, correct live follow-up <300 ms, 32768+64 case and separate 4B regression."])


def lookup(repo, profile):
    """Match only an archived comparison. No option here can authorize runtime dispatch."""
    default = dict(release_route=FALLBACK, eligible_for_release=False, research_control=None)
    try:
        expected = encoded(profile)
        controls = report(repo)["archived_controls"]
        for host in controls.values():
            for row in host.values():
                if encoded(row["profile"]) == expected:
                    return dict(default, research_control=row["research_control"])
    except (ArithmeticError, KeyError, OSError, TypeError, ValueError, RecursionError):
        pass
    return default


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True,help="evidence checkout or offline packet root")
    args = p.parse_args()
    print(json.dumps(report(args.repo), sort_keys=True, indent=2, allow_nan=False))
