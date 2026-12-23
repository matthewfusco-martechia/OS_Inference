"""Check the follow-up screen against the archived attention2 controls.

Run from the branch root with the attention3 directory as the sole argument.
The optional --collect flag builds screens.json on the benchmark machine.
"""
import json
import hashlib
from pathlib import Path
import runpy
import sys

here = Path(__file__).resolve().parent
qa = runpy.run_path(str(here / "independent_attention_check.py"))
layers = runpy.run_path(str(here / "compare_layers.py"))
check, fields = qa["check"], qa["fields"]
length = 32704
control = "dayp-attnclip-768"
candidate = "daymix-attnspeedw-768"
manifest_sha = "78f617de8420319801948775e522ea0a86780ef7f2d0ba50594c72547f75453b"
sequence = [("tune", control), ("tune", candidate), ("audit", candidate)]
names = [f"{phase}-00-{length}-{mode}" for phase, mode in sequence]


def load(path):
    return json.loads(path.read_text(), object_pairs_hook=qa["unique"],
                      parse_constant=qa["invalid_number"])


def staging(folder):
    """Rebuild the source text in memory and compare it to each tested tree."""
    manifest = load(folder / "builds.json")
    check(qa["digest"](manifest) == manifest_sha, "Build manifest")
    speed = runpy.run_path(str(here / "attention_speed.py"))
    memory = runpy.run_path(str(here / "attention_memory.py"))
    for key, build in manifest.items():
        values = {name: (here / name).read_text() for name in build["sources"]}
        if key in ("dayspeed", "daymix"):
            speed["schedule"](values, True)
            speed["share_weights"](values)
        if key in ("daymem", "daymix"):
            values["LayerSchedule.swift"] = memory["stage"](values["LayerSchedule.swift"])
        for name, digest in build["sources"].items():
            check(hashlib.sha256(values[name].encode()).hexdigest() == digest,
                  key + " source mismatch " + name)
    return manifest


def verify(folder, records):
    original = folder.parent / "attention2"
    plans = load(original / "plans.json")
    plan = next(p for p in plans if p["n"] == length)
    check(qa["digest"](plan) == qa["PLAN_SHA"][length], "Changed reference plan")
    old = load(original / "controls.json")["trials"]
    baselines = qa["unique"]((row["id"], row) for row in old)
    profiles = load(folder / "profiles.json")
    results = layers["compare"](profiles)
    qa["compare"](load(folder / "layers.json"), results, "Layer results")
    check((folder / "layers.md").read_text() == layers["render"](results), "Layer table")
    check(results["both with shared weights"]["median_ms"] ==
          min(row["median_ms"] for row in results.values()), "Profile selection")
    plan["methods"].append(candidate)
    plan["metal"][candidate] = plan["metal"][control]
    manifest = staging(folder)
    plan["sha_by_mode"][candidate] = [manifest["daymix"][k] for k in ("executable", "audit")]
    check([row["id"] for row in records] == names, "Expected two screens and one audit")
    rows = {r["id"]: r for r in records}
    builds = {}
    ref = {phase: qa["observation"](baselines, plan, phase, 0, "original", builds, True)
           for phase in ("tune", "audit")}
    for profile in profiles:
        check(profile["prompt_sha256"] == ref["tune"]["prompt_sha256"], "Probe input")
        check(profile["metal_sha256"] == plan["metal"][control], "Probe Metal sources")
        build = profile["name"].split("-")[1]
        if build in manifest:
            check(profile["binary_sha256"] == manifest[build]["executable"], "Profile build")
        for mode in (control, candidate):
            if profile["name"].startswith("profile-" + mode + "-"):
                check(profile["binary_sha256"] == plan["sha_by_mode"][mode][0], "Probe binary")
    prior = 0
    for phase, mode in sequence:
        row = qa["observation"](rows, plan, phase, 0, mode, builds)
        qa["pair"](ref[phase], row)
        fields(row, agrees=True)
        check(row["created_unix"] > prior, "Out of order")
        prior = row["created_unix"]
    a, b, audit = records
    previous = qa["unique"]((r["id"], r) for r in load(original / "trials.json"))
    repeat = qa["observation"](previous, plan, "tune", 0, control, builds)
    qa["pair"](ref["tune"], repeat)
    check(repeat["created_unix"] < a["created_unix"], "Previous screen chronology")
    return dict(
        original_s=ref["tune"]["ttft_s"], control_s=a["ttft_s"], candidate_s=b["ttft_s"],
        saved_s=a["ttft_s"]-b["ttft_s"], saved_pct=100*(1-b["ttft_s"]/a["ttft_s"]),
        saved_original_pct=b["saving_pct"], control_peak_gib=a["peak_gib"],
        candidate_peak_gib=b["peak_gib"], saved_gib=a["peak_gib"]-b["peak_gib"],
        prior_control_s=repeat["ttft_s"], prior_control_peak_gib=repeat["peak_gib"],
        control_late_gib=a["late_gib"], candidate_late_gib=b["late_gib"],
        screen_predictions=b["prediction_count"], audit_predictions=audit["prediction_count"],
        active_bytes=audit["active_bytes"], logbook_exact=b["exact_answer"],
        routing_exact=audit["exact_answer"])


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    output = folder / "screens.json"
    collect = sys.argv[2:] == ["--collect"]
    if collect:
        data = [load(folder / (name + ".json")) for name in names]
    else:
        data = load(output)
    result = verify(folder, data)
    if collect:
        output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))
