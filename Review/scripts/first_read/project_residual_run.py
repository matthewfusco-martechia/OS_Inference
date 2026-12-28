"""Register and run the isolated epilogue comparison. One M5 queue.

From private pbench, first register a fresh OUT per prompt length. Retain
the printed plan digest. Each --index runs a single measured process.
Without --index the script replays only the sanitized OUT/records data.

    python3 -I -B -S "$SRC/project_residual_run.py" OUT --init --length 8192
    "$PY" -I -B "$SRC/project_residual_run.py" OUT --pin PIN --index I
    python3 -I -B -S "$SRC/project_residual_run.py" OUT --pin PIN

Indices 0..11 at 8192 and 0..8 at 32704. Audits precede timing.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
from statistics import mean
import subprocess
import sys


HERE = Path(__file__).resolve().parent
stage = runpy.run_path(str(HERE/"project_residual_stage.py"))
run = runpy.run_path(str(HERE/"schedule_run.py"))
v = runpy.run_path(str(HERE/"schedule_verify.py"))
check, fields, parse, pinned = (v[k] for k in ("check", "fields", "parse", "pinned"))
encode, digest, base, build = (stage[k] for k in ("encode", "digest", "base", "BUILD"))
RECEIPT = "cf694ab43b34c0f3a3a1978c1df7c36a2d510c907bcb67ac36ad40c9d1e4b790"
SCRIPTS = ["schedule_run.py", "schedule_verify.py", "memory_samples.py", "backend_verify.py",
           "low_run.py", "project_residual_run.py"]


def arms(n):
    check(type(n) is int and n in (8192, 32704), "Unexpected prompt length")
    return ["original", "current"] + (["bridge"] if n == 8192 else []) + ["candidate"]


def spec_key(name):
    phase, role, _ = name.split("-")
    return ("audit-" if phase == "audit" else "") + role


def layout(n, binary, diagnostic):
    refs = base["controls"]()
    current = refs[str(n)]["reference"]
    bridge = refs["32704"]["reference"]
    reserved = set(base["AUDIT"].values()) | {b["binary"] for a in refs.values() for b in a.values()}
    check(binary != diagnostic and all(v["digest"](b) and b not in reserved for b in (binary, diagnostic)),
          "Repeated binary")
    builds = {"original":refs[str(n)]["original"], "current":current,
              "audit-current":dict(current, build=current["build"]+"diag", binary=base["AUDIT"][n])}
    if n == 8192:
        builds.update({"bridge":bridge, "audit-bridge":dict(bridge, build=bridge["build"]+"diag",
                                                         binary=base["AUDIT"][32704])})
    builds["candidate"] = dict(bridge, build=build, binary=binary)
    builds["audit-candidate"] = dict(bridge, build=build+"diag", binary=diagnostic)
    builds["audit-fallback"] = dict(builds["audit-candidate"], settings={})
    timed = arms(n)
    order = [f"{task}-{role}-{n}" for task, roles in (("audit", timed[1:]+["fallback"]),
             ("dictionary", timed), ("logbook", timed[::-1])) for role in roles]
    return dict(n=n, builds=builds, schedule=order, stage=RECEIPT,
                scripts={k:digest(HERE/k) for k in SCRIPTS})


def plan(root):
    pinned(root/stage["MARK"], RECEIPT)
    staged = stage["generate"](root)
    check(sha256(staged[stage["MARK"]]).hexdigest() == RECEIPT and
          all(digest(root/k) == sha256(data).hexdigest() for k,data in staged.items()),
          "Changed native stage")
    return digest(root/build/"oscilla"), digest(root/(build+"diag")/"oscilla")


def register(out, n):
    root = Path.cwd()
    data = layout(n, *plan(root))
    for spec in data["builds"].values():
        check(digest(root/spec["build"]/"oscilla") == spec["binary"], "Changed control")
    out.mkdir(parents=True, mode=0o700)
    for sub in ("private", "records"):
        (out/sub).mkdir(mode=0o700)
    payload = encode(data)
    (out/"records/plan.json").write_bytes(payload)
    print(sha256(payload).hexdigest())


def marker(n, role, controls):
    if role in ("fallback", "original"):
        return []
    archived = controls[str(n),"dictionary"]["marker"]
    if role == "current":
        return archived
    chunks = 4 if n == 8192 else 16
    csv = archived[1 if n == 8192 else 2]
    tag = ["M5UNIFIED", "resident-fused", csv, str(195*chunks), "195", str(39*(chunks-1)), "39",
           str(39*chunks)]
    return tag if role == "bridge" else tag + ["residual", str(78*chunks), "78"]


def alias(phase, role):
    if role in ("original", "fallback"):
        return "original"
    return "reference" if role == "current" and phase != "audit" else "core"


def compare(row, name, spec, controls):
    phase, role, n = name.split("-")
    ref = controls[n,"dictionary" if phase == "audit" else phase]
    fields(row, name, arm=alias(phase,role), token_ids=ref["token_ids"])
    control = dict(ref, settings=spec["settings"], marker=marker(int(n), role, controls))
    # Normalize only the runner's internal alias for schedule_verify.py,
    # after validating the recorded alias and exact route independently.
    normalized = dict(row, arm="reference" if role == "current" else "core")
    v["observation"](normalized, name, spec, control)
    if phase == "audit":
        fields(row, name, cache_sha256=controls[n,"audit"]["cache_sha256"])


def read(folder, pin):
    data = parse(pinned(folder/"plan.json", pin))
    n, builds = data["n"], data["builds"]
    expected = layout(n, builds["candidate"]["binary"], builds["audit-candidate"]["binary"])
    check(encode(expected) == pinned(folder/"plan.json", pin), "Changed schedule or settings")
    return data


def trial(out, pin, index):
    check(os.environ.get("OS_LOCAL_M5_QUEUE") == os.environ.get("OS_CORE_QUEUE") == "1",
          "Only run under the single-device lock")
    folder = out/"records"
    data = read(folder, pin)
    check(data == layout(data["n"], *plan(Path.cwd())), "Changed native stage")
    order = data["schedule"]
    check(0 <= index < len(order), "Bad trial number")
    name = order[index]
    phase, role, size = name.split("-")
    spec = data["builds"][spec_key(name)]
    _, controls = v["archive"]()
    prior, previous, power = order[:index], (0,0), None
    for key in prior:
        row = parse((folder/(key+".json")).read_bytes())
        clock = parse((folder/(key+".clock.json")).read_bytes())
        compare(row, key, data["builds"][spec_key(key)], controls)
        previous, src, _ = v["clocks"](clock, row, key, previous)
        check(power is None or src == power, "Changed power source")
        power = src
    work = out/"private"/name
    check(not (folder/(name+".json")).exists(), "Existing trial")
    work.mkdir(mode=0o700)
    label = "-".join((phase, alias(phase,role), size))
    start = run["clock"]("start")
    check(not power or start["start_power"] == power, "Changed power source")
    subprocess.run([sys.executable, "-I", "-B", str(HERE/"low_run.py"), "m5", str(work),
                    label, json.dumps(spec)], check=True)
    clock = dict(start, **run["clock"]("end"))
    (work/"clock.json").write_bytes(encode(clock))
    row = parse((work/(label+"-report.json")).read_bytes())
    v["clocks"](clock, row, name, previous)
    if phase != "audit":
        samples = run["collect"](work/(label+".json"), row)
        table = folder/"memory.json"
        memory = parse(table.read_bytes()) if table.exists() else dict(columns=v["memory"]["columns"], traces={})
        check(name not in memory["traces"], "Duplicate memory trace")
        memory["traces"][name] = samples
        tmp = folder/"memory.tmp"
        tmp.write_text(json.dumps(memory,separators=(",",":"),allow_nan=False)+"\n")
        tmp.replace(table)
    for key, obj in ((name+".clock",clock), (name,row)):
        with (folder/(key+".json")).open("xb") as f:
            f.write(encode(obj))
    compare(row, name, spec, controls)
    print(name, "exact", "KV" if phase == "audit" else round(row["ttft_s"],4), clock["start_power"])


def verify(folder, pin):
    data = read(folder, pin)
    _, controls = v["archive"]()
    n, order = data["n"], data["schedule"]
    found = {k.name for k in folder.iterdir() if k.name.startswith(("audit-", "dictionary-", "logbook-"))}
    check(found == {key+ext for key in order for ext in (".json",".clock.json")}, "Unexpected trial files")
    traces = v["load_traces"](folder, order)
    previous, powers, rows, gaps, intervals = (0,0), set(), {}, [], []
    for name in order:
        phase, role, _ = name.split("-")
        row = parse((folder/(name+".json")).read_bytes())
        clock = parse((folder/(name+".clock.json")).read_bytes())
        compare(row, name, data["builds"][spec_key(name)], controls)
        previous, power, gap = v["clocks"](clock, row, name, previous)
        powers.add(power)
        gaps.append(gap)
        if phase != "audit":
            intervals.append(v["trace"](traces[name], row, name))
        rows[phase,role] = row
    check(len(powers) == 1, "Mixed power")
    results, comparisons = {}, {}
    for role in arms(n):
        timed = {k: rows[k,role] for k in v["TASKS"]}
        results[role] = dict(mean_s=mean(r["ttft_s"] for r in timed.values()),
                             mean_first_text_s=mean(r["first_text_s"] for r in timed.values()),
                             matched_predictions=sum(v["matches"](r, controls[str(n),k]) for k,r in timed.items()),
                             peak_gib=max(r["peak_gib"] for r in timed.values()),
                             documents={k:r["ttft_s"] for k,r in timed.items()})
    for role in arms(n)[:-1]:
        item, candidate = results[role], results["candidate"]
        pairs = {k: item["documents"][k] - candidate["documents"][k] for k in v["TASKS"]}
        comparisons[role] = dict(saved_s=pairs, wins=sum(x>0 for x in pairs.values()),
                                 mean_saved_pct=100*(1-candidate["mean_s"]/item["mean_s"]))
    matched = "bridge" if n == 8192 else "current"
    return dict(status="replayed", n=n, pin=pin, power=powers.pop(), matched_control=matched,
                cache_match_and_exact_fallback=True, active_bytes=46080*n, audit_count=len(arms(n)),
                max_abs_clock_gap_s=max(gaps), max_sampling_interval_s=max(intervals),
                process_samples=sum(map(len,traces.values())), timed=results, candidate_vs=comparisons,
                eligible_for_repetition=results["candidate"]["peak_gib"] < 12
                and all(comparisons[k]["wins"]==2 for k in (matched,"current")),
                scope="Two fresh documents per arm. The 8K bridge measures the matched parent. "
                      "Only the bridge-to-candidate difference isolates the residual stores at 8K. "
                      "Separate dictionary cache audits test the new kernel and the unset-mode fallback.")


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("out", type=Path)
    cmd.add_argument("--init", action="store_true")
    cmd.add_argument("--length", type=int, choices=(8192,32704))
    cmd.add_argument("--pin")
    cmd.add_argument("--index", type=int)
    args = cmd.parse_args()
    if args.init and args.length and not args.pin and args.index is None:
        register(args.out.resolve(), args.length)
    elif not args.init and not args.length and args.pin:
        if args.index is None:
            print(json.dumps(verify(args.out/"records", args.pin), indent=2, allow_nan=False))
        else:
            trial(args.out.resolve(), args.pin, args.index)
    else:
        cmd.error("Specify --init --length N, or --pin PLAN_SHA256 [--index I]")
