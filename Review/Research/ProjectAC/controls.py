"""Counterbalanced warm-file, fresh-process AC measurements. No model work in replay."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
from statistics import mean
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "scripts/first_read"
v = runpy.run_path(str(SRC / "schedule_verify.py"))
run = runpy.run_path(str(SRC / "schedule_run.py"))
lease = runpy.run_path(str(SRC.parent / "project/registration.py"))
check, parse, fields = (v[k] for k in ("check", "parse", "fields"))
encode, digest = (run["stage"][k] for k in ("encode", "digest"))
PARENTS = {
    "long_context.py": "e4e83ff8fca7316e485ee8a4aabc7b63792a5bed5e3f88950effffa0ec306234",
    "context_capacity.py": "6df7765e45d072b37ec7910f9cde8e01ceaed385d15f70bd3ba0d83e528161ef",
    "compare.py": "dbb6a2e72cdf40174600d372c1b3785efcde3228e586e655cd2d212b280a9e59",
    "resident_memory.py": "a6774886d647e15e930ff9ed9b3c97272a9bac0419922733ff3bcc29a102a382",
    "weight_residency.py": "2c24c24ab29bf2abe7c78f83be84035cd802b7a731ebf06c87f8117205745dd4",
}
ROLES = ("original", "current")
SIZES = ("8192", "32704")


def plan():
    builds, refs = v["archive"]()
    check(builds == run["stage"]["controls"](), "controls")
    variants, jobs = {}, []
    for size in SIZES:
        ref = builds[size]["reference"]
        variants[size] = {"current": ref, "original": builds[size]["original"],
                          "audit-original": builds[size]["audit-original"],
                          "audit-current": dict(ref, build=ref["build"]+"diag", binary=v["DIAGS"][size])}
        jobs.extend(f"audit-{arm}-{size}-0" for arm in ROLES)
        for repeat in (1, 2):
            for doc, task in enumerate(v["TASKS"]):
                order = ROLES if (doc + repeat) % 2 else ROLES[::-1]
                jobs.extend(f"{task}-{arm}-{size}-{repeat}" for arm in order)
    return dict(schema=1, host="Apple M5 Pro", power="AC Power", variants=variants, schedule=jobs,
                parent_files=PARENTS, verifier=digest(Path(__file__).resolve()), gate=digest(HERE/"idle.py"),
                checkpoint=lease["registration"](variants["8192"]["original"]["binary"]),
                scripts={k:digest(SRC/k) for k in ("schedule_verify.py", "schedule_stage.py",
                         "schedule_run.py", "memory_samples.py", "backend_verify.py", "low_run.py")},
                gates=dict(max_sample_gib_exclusive=12, swapouts=0, first_read_reuse=0,
                           all_predictions=64, lower_wait_pct=[30,60], exact_audit=True))


def host(spec, full):
    check(os.environ.get("OS_LOCAL_M5_QUEUE") == os.environ.get("OS_CORE_QUEUE") == "1", "queue")
    check(run["power"]() == spec["power"], "power")
    for name, pin in PARENTS.items():
        check(digest(Path("fastfreshg2/scripts")/name) == pin, "driver " + name)
    if full:
        for variants in spec["variants"].values():
            for row in variants.values():
                check(digest(Path(row["build"])/"oscilla") == row["binary"], "binary")
        check(lease["inspect"](Path(os.environ["OSCILLA_MODEL_DIR"]), Path("ref/oscilla"))
              == spec["checkpoint"], "model changed")


def decode(name, spec):
    task, arm, size, rep = name.split("-")
    which = spec["variants"][size][("audit-" if task == "audit" else "")+arm]
    alias = arm if arm == "original" else ("core" if task == "audit" else "reference")
    return task, arm, size, which, f"{task}-{alias}-{size}"


def verify_one(name, entry, spec, refs, previous):
    task, arm, size, which, label = decode(name, spec)
    check(set(entry) == {"clock", "row", "samples", "readiness"}, "observation schema")
    row = entry["row"]
    ready = entry["readiness"]
    check(type(ready) is list and 1 <= len(ready) <= 150, "preflight count")
    for i,item in enumerate(ready):
        check(type(item) is dict and (not item or set(item)=={"gpu_busy_pct","cpu_idle_pct"}), "preflight")
        ok = (item.get("gpu_busy_pct") in range(16) and len(item.get("cpu_idle_pct",[]))==2
              and min(item["cpu_idle_pct"])>=65)
        check(ok == (i+1 == len(ready)), "skipped quiet sample or premature measurement")
    fields(row, name, before=ready[-1])
    ref = refs[size, task if task != "audit" else "dictionary"]
    fields(row, name, arm=label.split("-")[1], token_ids=ref["token_ids"],
           completed=True, swapouts_pages=0, reused_tokens=0, binary_sha256=which["binary"])
    normalized = dict(row, arm="reference" if arm == "current" else "core")
    control = dict(ref, settings=which["settings"], marker=ref["marker"] if arm == "current" else [])
    v["observation"](normalized, name.rsplit("-", 1)[0], which, control)
    end, power, _ = v["clocks"](entry["clock"], row, name, previous)
    check(power == spec["power"] and row["before"].get("gpu_busy_pct", 100) in range(16),
          "power or GPU contention")
    if task == "audit":
        fields(row, name, cache_sha256=refs[size, "audit"]["cache_sha256"])
        check(entry["samples"] is None, "unexpected audit timing")
    else:
        v["trace"](entry["samples"], row, name)
        check(row["peak_gib"] < spec["gates"]["max_sample_gib_exclusive"], "peak limit")
    return end


def replay(folder, pin, limit=None):
    expected = plan()
    raw = v["pinned"](folder/"plan.json", pin)
    check(encode(expected) == raw, "registration mismatch")
    refs = v["archive"]()[1]
    order = expected["schedule"][:limit]
    check({p.name for p in folder.iterdir()} == {"plan.json", *(name+".json" for name in order)},
          "missing or extra record")
    previous, samples, seconds = (0,0), {}, 0.0
    for name in order:
        entry = parse((folder/(name+".json")).read_bytes())
        previous = verify_one(name, entry, expected, refs, previous)
        seconds += previous[0] - entry["clock"]["start_unix"]
        if not name.startswith("audit-"):
            samples[name] = entry["row"]
    if limit is not None:
        return previous
    results = {}
    for size in SIZES:
        means, peaks, docs = {}, {}, {}
        for arm in ROLES:
            times = {k.replace("-"+arm+"-", "-"):r["ttft_s"] for k,r in samples.items()
                     if ("-"+arm+"-"+size+"-") in k}
            docs[arm] = times
            means[arm] = mean(times.values())
            peaks[arm] = max(r["peak_gib"] for k,r in samples.items() if ("-"+arm+"-"+size+"-") in k)
        results[size] = dict(mean_s=means, peak_gib=peaks, per_document_s=docs,
            paired_wins=sum(t < docs["original"][k] for k,t in docs["current"].items()),
            saved_pct=100*(1-means["current"]/means["original"]),
            target30_s=.70*means["original"], target60_s=.40*means["original"],
            correct_fields_per_panel=sum(refs[size,task]["correct_positions"] for task in v["TASKS"]))
    return dict(plan=pin, device_s=seconds, lengths=results, cache_audits=len(order)-len(samples),
                timed_predictions=len(samples)*64, max_gpu_start_pct=max(
                    r["before"]["gpu_busy_pct"] for r in samples.values()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--index",type=int)
    parser.add_argument("--finish",action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    folder = out/"records"
    spec = plan()
    if not args.pin:
        check(args.index is None and not args.finish, "unregistered")
        host(spec, True)
        out.mkdir(mode=0o700)
        folder.mkdir(mode=0o700)
        (out/"private").mkdir(mode=0o700)
        data = encode(spec)
        (folder/"plan.json").write_bytes(data)
        print(sha256(data).hexdigest())
        return
    if args.index is None:
        if args.finish:
            host(spec, True)
        print(json.dumps(replay(folder, args.pin), indent=2, allow_nan=False))
        return
    check(not args.finish and 0 <= args.index < len(spec["schedule"]), "index")
    previous = replay(folder, args.pin, args.index)
    name = spec["schedule"][args.index]
    task, _, _, which, label = decode(name, spec)
    host(spec, False)
    work = out/"private"/name
    work.mkdir(mode=0o700)
    clock = run["clock"]("start")
    subprocess.run([sys.executable,"-I","-B",str(HERE/"idle.py"),str(work),
                    label,json.dumps(which)],check=True)
    clock.update(run["clock"]("end"))
    row = parse((work/(label+"-report.json")).read_bytes())
    samples = None if task == "audit" else run["collect"](work/(label+".json"),row)
    record = dict(clock=clock, row=row, samples=samples,
                  readiness=[parse(line) for line in (work/"readiness.jsonl").read_bytes().splitlines()])
    with (folder/(name+".json")).open("xb") as f:
        f.write(encode(record))
    verify_one(name, record, spec, v["archive"]()[1], previous)
    print(name, "verified", flush=True)


if __name__ == "__main__":
    main()
