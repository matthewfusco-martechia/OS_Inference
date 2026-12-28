"""Clean/profile pair with nine final-token K/V checkpoints. Private pbench.

    python3 -I -B -S "$SRC/project_tail_run.py" OUT --init --length 32704
    "$PY" -I -B "$SRC/project_tail_run.py" OUT --pin PIN --index 0
    "$PY" -I -B "$SRC/project_tail_run.py" OUT --pin PIN --index 1
    python3 -I -B -S "$SRC/project_tail_run.py" OUT --pin PIN

Use one fresh folder per length. Keep the registration hash. Launch
measured jobs only under the ordinary serialized M5 queue and idle checks.
The final invocation requires only the compact records and runs on CPU.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
stage = runpy.run_path(str(HERE/"project_tail_stage.py"))
strict = runpy.run_path(str(HERE/"project_gpu_verify.py"))
v, run = strict["v"], stage["parent"]["run"]
check, fields, parse, pinned = (strict[k] for k in ("check", "fields", "parse", "pinned"))
digest, encode = stage["digest"], stage["encode"]
RECEIPT = "61b3c86100a6eeb5cb1867a23165c9a44eb7210f9c2ed2dc8c5c205b08510773"
SCRIPTS = ["project_tail_run.py", "schedule_run.py", "schedule_verify.py", "memory_samples.py",
           "backend_verify.py", "low_run.py"]


def layout(n, binary, prior):
    check(type(n) is int and n in stage["NAMES"], "Unexpected length")
    refs = stage["parent"]["stage"]["controls"]()
    reserved = set(v["DIAGS"].values()) | {b["binary"] for a in refs.values() for b in a.values()}
    check(prior != binary and all(v["digest"](s) and s not in reserved for s in (binary,prior)),
          "Unidentified profile variant")
    control = refs[str(n)]["reference"]
    gpu = dict(control, binary=binary, build=stage["NAMES"][n])
    return dict(n=n, prior_probe=prior, stage_sha256=RECEIPT,
                schedule=[f"dictionary-{role}-{n}" for role in ("current","gpu")],
                builds={str(n):dict(current=control,gpu=gpu)},
                scripts={k:digest(HERE/k) for k in SCRIPTS})


def plan(root, n):
    record = parse(pinned(root/stage["MARK"], RECEIPT))
    for folder, group in ((root,"staged"), (HERE,"sources")):
        for k,pin in record[group].items():
            check(digest(folder/k) == pin, "Changed input " + k)
    builds, _ = stage["inputs"](root)
    return layout(n, digest(root/stage["NAMES"][n]/"oscilla"), builds[str(n)]["gpu"]["binary"])


def register(out, n):
    raw = encode(plan(Path.cwd(), n))
    out.mkdir(parents=True, mode=0o700)
    for key in ("records","private"):
        (out/key).mkdir(mode=0o700)
    (out/"records/plan.json").write_bytes(raw)
    print(sha256(raw).hexdigest())


def trial(out, pin, index):
    folder = out/"records"
    raw = pinned(folder/"plan.json", pin)
    data = parse(raw)
    check(index in (0,1) and raw == encode(plan(Path.cwd(), data["n"])), "Different trial inputs")
    run["run"](out, pin, index)
    name = data["schedule"][index]
    _, role, size = name.split("-")
    work = out/"private"/name
    label = "dictionary-" + ("reference" if role == "current" else "core") + "-" + size
    log = (work/(label+".stderr")).read_bytes().splitlines()
    for prefix, key in ((b"PROJECTGPU ","metal"),(b"PROJECTTAIL ","tail")):
        items = [line[len(prefix):] for line in log if line.startswith(prefix)]
        check(len(items) == index, "Incorrect diagnostic marker count")
        if index:
            with (folder/(name+"."+key+".json")).open("xb") as f:
                f.write(items[0]+b"\n")
    source = parse((work/(label+".json")).read_bytes())
    polls = [[s["system"]["seconds"],s["process"] is not None] for s in source["samples"]]
    check(source.get("missed_process_samples",0) == sum(not ok for _,ok in polls), "Poll accounting")
    with (folder/(name+".polls.json")).open("xb") as f:
        f.write(encode(polls))
    if index == 1:
        result = verify(folder, pin)
        print(name, result["commands"], "Metal commands", result["tail"]["checkpoints"], "boundaries")


def boundaries(events, data):
    check(type(events) is dict and set(events) == {"n","layers","rows"}, "Invalid final-token fields")
    fields(events, "final token", n=data["n"], layers=40)
    samples = events["rows"]
    check(type(samples) is list and len(samples) == 11, "Missing boundary")
    prev = data["rows"][-1][6]
    peak = max(s[9] for s in data["rows"])
    waits = []
    for layer, event in zip(range(0,41,4), samples, strict=True):
        check(type(event) is list and len(event)==6 and all(type(t) is int and t>=0 for t in event),
              "Invalid boundary")
        i,t,wait,active,cached,high = event
        check(i == layer and prev < t <= data["window_ns"] and t >= prev+wait
              and (wait > 0) == (0 < i < 40), "Impossible checkpoint order or timing")
        check(0 < active <= high and peak <= high <= data["peak_active"]
              and cached < 48*2**30, "Impossible checkpoint allocation")
        if wait:
            waits.append(wait)
        prev, peak = t, high
    return dict(checkpoints=len(waits), token_s=(samples[-1][1]-samples[0][1])/1e9,
                eval_wall_s=sum(waits)/1e9, largest_eval_s=max(waits)/1e9,
                active_before_bytes=samples[0][3], active_after_bytes=samples[-1][3],
                cached_before_bytes=samples[0][4], cached_after_bytes=samples[-1][4],
                peak_before_bytes=samples[0][5], peak_after_bytes=samples[-1][5],
                peak_increase_bytes=samples[-1][5]-samples[0][5])


def monitor(samples, polls, row, name):
    # Invoke the same unmodified monitor validator, including its strict
    # positive-sample rule. A zero TOTAL remains a rejection.
    interval = v["trace"](samples, row, name)
    check(type(polls) is list and len(polls) >= len(samples), "Missing poll records")
    taken, missed, prev = [], [], 0
    for i,poll in enumerate(polls):
        check(type(poll) is list and len(poll) == 2 and v["positive"](poll[0])
              and type(poll[1]) is bool and prev < poll[0] <= row["ended_unix"]-row["created_unix"]
              and poll[0] >= .799 + 1.25*i, "Bad monitor poll")
        prev = poll[0]
        (taken if poll[1] else missed).append(prev)
    check(taken == [s[0] for s in samples], "Poll history mismatch")
    check(row["peak_gib"] < 12 and row["swapouts_pages"] == 0, "Resident or swap limit")
    return dict(positive=len(samples), missed_s=missed, largest_interval_s=interval)


def verify(folder, pin):
    raw = pinned(folder/"plan.json", pin)
    data = parse(raw)
    n, builds = data["n"], data["builds"][str(data["n"])]
    check(raw == encode(layout(n, builds["gpu"]["binary"],data["prior_probe"])), "Changed plan")
    old, controls = v["archive"]()
    check(builds["current"] == old[str(n)]["reference"], "Unexpected installed path")
    order = data["schedule"]
    found = {k.name for k in folder.iterdir() if k.name.startswith(("audit-", "dictionary-", "logbook-"))}
    expected = {name+ext for name in order for ext in (".json",".clock.json",".polls.json")}
    check(found == expected | {order[1]+ext for ext in (".metal.json",".tail.json")},
          "Unexpected trial records")
    traces = v["load_traces"](folder, order)
    last, powers, gaps, records, polls = (0,0), set(), [], {}, {}
    for name in order:
        _,role,size = name.split("-")
        row = parse((folder/(name+".json")).read_bytes())
        clock = parse((folder/(name+".clock.json")).read_bytes())
        ref = controls[size,"dictionary"]
        v["observation"](row, name, builds[role], ref)
        fields(row, name, token_ids=ref["token_ids"], reused_tokens=0, swapouts_pages=0)
        last, power, gap = v["clocks"](clock, row, name, last)
        powers.add(power)
        gaps.append(gap)
        polls[role] = monitor(traces[name], parse((folder/(name+".polls.json")).read_bytes()), row, name)
        records[role] = row
    check(len(powers)==1, "Changed power between jobs")
    metal = parse((folder/(order[1]+".metal.json")).read_bytes())
    detail = strict["trace_summary"](metal, records["gpu"], records["current"])
    tail = boundaries(parse((folder/(order[1]+".tail.json")).read_bytes()), metal)
    return dict(detail, pin=pin, n=n, monitor=polls, max_abs_clock_gap_s=max(gaps), power=powers.pop(),
                tail=tail, scope="Diagnostic only. The last input token has nine additional K/V evaluations "
                "charged to TTFT. Wait durations include real graph work. Command timings overlap and exclude "
                "the final token. Both trials require positive samples, peak below 12 GiB and zero swap-outs.")


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("out", type=Path)
    cmd.add_argument("--init", action="store_true")
    cmd.add_argument("--length", type=int, choices=stage["NAMES"])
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
        cmd.error("Specify --init --length N or --pin PIN [--index 0|1]")
