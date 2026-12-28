"""One locked series of same-executable BF16 merge observations. Replay is CPU-only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import signal
import subprocess
import sys
import tempfile
import time


HERE = Path(__file__).resolve().parent
RESEARCH, ROOT = HERE.parent, HERE.parents[1]
ALIGNED = ROOT / "docs/prefill/project-cycle2/aligned"
FIXTURES = ROOT / "tests/fixtures"
STAGER = RESEARCH / "ProjectShuffleEngine/stage.py"
STAGER_PIN = "b66e8ac59e087a494fa2640feddcd2b344bfc6b3ac9b0701a2b70f3a7b870584"
REVIEW = RESEARCH / "ProjectShuffleReview/review.py"
STOCK = dict(binary="717fd8541c5a3796603cdd71f05c0baac86778bb9b5bf49734859a80ada122bc",
             processes="8a6d5da73ccd936020224997ccf15a89781ced1e136ea31ea21d03249e379686",
             verified="c11fd47f7902ccbe268bb1a7b5041faadba916939846615881f9e96aea51fd3f")
SCREEN_PIN = "891402d6d0704210aab3d9eac18483527a9a67748b81dcf49c0090b44aabdcd9"
SCREEN_EVIDENCE = "c511aff7b1b31e655e783989b47c073756b565fb5a8ba3b27845f854af4ae794"
PINS = {
    "ProjectOutcomes/kernel_power.py": "118e2c627c51deb9590fddde300d9275ce774fc2bc552a4cd96aeb1afe1b60a5",
    "ProjectStockMac/milestone.py": "86c2d64024cc37b49604a36416021443330d952590c29fdf28a12a93e6ff9afe",
    "ProjectStockMac/milestone_capture.py": "c7678bd8dafaeee77874e4a98febde3c3e658f25432a96aac6c763aa0b975902",
    "ProjectShuffledMerge/screen.py": "6b8840f8447bd72eadc7fba025270364402a33741ac6ffb0f176a5dafda41310",
}
FIXTURE_PINS = {
    "coding_prompt": "cf513acff8e1c34b4599096c8afa997bde327a709addbf1b1737bcd236e912ce",
    "context_16k": "e317709ad2b6effaa1ab3be625461721ba220b339911681ac7869053e883dcb4",
    "context_32k": "0745401431921fbcf69608f34dc17de08ec8c2a6e37916b9d233ba8fe2cdf37b",
}
PROFILE = "shuffle-16k-01"
FLAGS = ("OS_CORE_QUEUE", "OS_LOCAL_M5_QUEUE", "OS_REQUIRE_POWER")
LIMIT_S = 1200
PERIOD_S = 8
MARKER = b"OS_SHUFFLE "


def check(ok, message):
    if not ok:
        raise ValueError(message)


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def digest(raw):
    return sha256(raw).hexdigest()


def read(path, pin=None):
    check(not path.is_symlink() and path.is_file() and 0 < path.stat().st_size <= 4 << 20, "invalid input")
    raw = path.read_bytes()
    check(pin is None or digest(raw) == pin, "digest mismatch: " + path.name)
    return raw


def same(a, b, label):
    check(encode(a) == encode(b), label)


def helper(relative):
    source = RESEARCH / relative
    read(source, PINS[relative])
    return runpy.run_path(str(source))


read(RESEARCH / "ProjectStockMac/milestone_capture.py", PINS["ProjectStockMac/milestone_capture.py"])
M = helper("ProjectStockMac/milestone.py")
C, parse = M["wrapper"], M["parse"]


def anchor_data():
    approved = parse(read(ROOT / "docs/prefill/project-cycle2/evidence/shuffle-01/verified.json",
                          "b2cb2a3387b8e451213362191a993322b0b47bbb54bcecf5d89090a8a76818f8"))
    check(approved["pin"] == SCREEN_PIN and approved["evidence"] == SCREEN_EVIDENCE and
          approved["allow_full_comparison"] is True, "missing qualified operator")
    saved = parse(read(ALIGNED / "verified.json", STOCK["verified"]))
    report = saved["comparison"]
    prov = report["streams"]["provenance"]
    check(saved["files"]["processes.jsonl"] == STOCK["processes"] and
          prov["executables"]["oscilla"] == STOCK["binary"] and prov["model"] == C["MODEL"] and
          report["completed"] and not report["stock_passed"] and
          report["failures"] == ["context_16k speed", "follow-up latency"], "stock evidence")
    data = read(ALIGNED / "data/processes.jsonl", STOCK["processes"])
    rows = list(map(parse, data.splitlines()))[1:-1]
    anchors = {}
    for name, (n, limit, pin) in C["FIXTURES"].items():
        previous = [r for r in rows if r["case"] == name]
        check(len(previous) == 10 and report["workloads"][name]["pairs"] == 5, "stock comparison count")
        for j in range(5):
            left, right = previous[2*j:2*j+2]
            check(left["arm"] == "mlx" and right["arm"] == "oscilla" and
                  left["pair"] == right["pair"] == j+1 and left["completed"] and right["completed"]
                  and not right["stop_at_eos"], "stock comparison order")
            output = right["result"]
            ids = output["token_ids"]
            check(ids == left["result"]["token_ids"] and len(ids) == limit and
                  C["fingerprint"](ids) == output["tokens_sha256"] and
                  output["prompt_sha256"] == pin and output["prompt_tokens"] == n and
                  output["kv_bits"] == 16 and output["reused_tokens"] == 0, "stock comparison mismatch")
            anchor = dict(prompt_sha256=pin, prompt_tokens=n, limit=limit, ids=ids,
                          tokens_sha256=output["tokens_sha256"], text_sha256=output["text_sha256"],
                          kv_allocated_bytes=output["kv_allocated_bytes"])
            same(anchors.setdefault(name, anchor), anchor, "different stock answers")
    return anchors, {k: prov[k] for k in ("cpu", "ram_bytes", "macos")}


def schedule():
    jobs = [(0, case, 1) for case in ("context_16k", "coding_prompt", "context_32k")]
    for pair in range(1, 7):
        jobs.extend((pair, "context_16k", merge) for merge in ((0, 1) if pair%2 else (1, 0)))
    return [dict(index=i, case=name, pair=p, merge=m,
                 command=["probe", name+".qwen3.ids.json", "--max-tokens", str(C["FIXTURES"][name][1])])
            for i, (p, name, m) in enumerate(jobs)]


def stager():
    read(STAGER, STAGER_PIN)
    return runpy.run_path(str(STAGER))


def plan(engine):
    anchors, host = anchor_data()
    stager()["check_receipt"](engine)
    check(engine["exe"] == "oscilla" and M["valid_hash"](engine["binary"]) and
          engine["binary"] != STOCK["binary"], "private instrumented binary required")
    return dict(schema=1, profile=PROFILE, driver=digest(read(HERE / "probe.py")),
                review=digest(read(REVIEW)), stager=STAGER_PIN, host=host, binary=engine["binary"],
                engine=engine, screen_pin=SCREEN_PIN, screen_evidence=SCREEN_EVIDENCE,
                stock=STOCK, model=C["MODEL"], anchors=anchors, schedule=schedule(),
                timeout_s=LIMIT_S, audit=True)


def write_new(path, raw):
    with path.open("xb") as f:
        f.write(raw)


def init(folder, engine, screen):
    screen_result = helper("ProjectShuffledMerge/screen.py")["replay"](screen, SCREEN_PIN, SCREEN_EVIDENCE)
    check(screen_result["allow_full_comparison"] is True and screen_result["wins"] == 484 and
          screen_result["compared_bf16"] == 232243200, "screen did not clear the isolated gate")
    registration = plan(stager()["check"](engine))
    fixture_ids()
    raw = encode(registration)
    folder.mkdir(mode=0o700)
    write_new(folder / "plan.json", raw)
    return digest(raw)


def load(folder, pin):
    check(M["valid_hash"](pin) and folder.is_dir() and not folder.is_symlink(), "input registration")
    data = read(folder / "plan.json", pin)
    obj = parse(data)
    check(encode(plan(obj["engine"])) == data, "plan or source changed")
    return obj


def fixture_ids():
    ids = {}
    for name, expected in FIXTURE_PINS.items():
        values = parse(read(FIXTURES / (name+".qwen3.ids.json"), expected))
        n, _, pin = C["FIXTURES"][name]
        check(M["valid_ids"](values) and len(values) == n and C["fingerprint"](values) == pin,
              "unexpected fixture")
        ids[name] = values
    return ids


def marker(raw):
    check(raw.startswith(MARKER) and raw.count(b"\n") == 1 and raw.endswith(b"\n"), "audit line")
    record = parse(raw[len(MARKER):])
    check(raw == MARKER + encode(record), "noncanonical audit line")
    return record


def route(job):
    on = bool(job["merge"])
    hit = job["case"] == "context_16k"
    return dict(schema=1, requested=on, available=True, eligible=63 if hit else 0,
                first=16385 if hit else 0, last=16447 if hit else 0, fallback=0,
                steps=449 if job["case"] == "coding_prompt" else 63, shuffled=2520 if on and hit else 0)


COMMON = ("engine prefill kv_bits kv_allocated_bytes reused_tokens ttft_s first_text_s decode_tps "
          "phys_footprint_peak_bytes resident_bytes").split()


def offsets(raw, count):
    # Command.swift converts the first and last callback deltas to seconds
    # before dividing (N-1) by the span. Recover and round-trip the NS grid.
    first = round(raw["ttft_s"] * 1e9)
    visible = round(raw["first_text_s"] * 1e9)
    last = first + round((count-1) * 1e9 / raw["decode_tps"])
    check(0 < first <= visible <= last and last > first and
          raw["ttft_s"] == first/1e9 and raw["first_text_s"] == visible/1e9 and
          raw["decode_tps"] == (count-1)/(last/1e9 - first/1e9), "callback grid")
    return dict(first_ns=first, visible_ns=visible, last_ns=last)


def projection(raw, expected):
    check(set(raw) == set(COMMON + ["prompt_ids", "token_ids", "text"]), "unexpected native response")
    same(raw["prompt_ids"], expected, "raw prompt IDs")
    ids = raw["token_ids"]
    check(M["valid_ids"](ids) and len(ids) >= 2 and type(raw["text"]) is str, "invalid output")
    return dict({k: raw[k] for k in COMMON}, prompt_tokens=len(expected),
                prompt_sha256=C["fingerprint"](expected), ids=ids, tokens_sha256=C["fingerprint"](ids),
                text_sha256=digest(raw["text"].encode()), **offsets(raw, len(ids)))


def clock(snapshot, swap):
    check(set(snapshot) == {"power", "swapouts_pages", "unix_ns", "monotonic_ns"} and
          snapshot["power"] == "AC Power" and type(snapshot["swapouts_pages"]) is int and
          snapshot["swapouts_pages"] == swap >= 0 and
          all(type(snapshot[k]) is int and snapshot[k] > 0 for k in ("unix_ns", "monotonic_ns")),
          "power, swap or boundary")


def span(a, b):
    mono = b["monotonic_ns"] - a["monotonic_ns"]
    wall = b["unix_ns"] - a["unix_ns"]
    check(0 < mono <= LIMIT_S*10**9 and 0 < wall <= LIMIT_S*10**9 and abs(wall-mono) < 500_000_000,
          "nonmonotone, suspended or over 20 minutes")


def validate(row, job, p, pin, previous):
    anchor = p["anchors"][job["case"]]
    expected = dict(job, pin=pin, binary_sha256=p["binary"], audit=True, exit=0, route=route(job),
                    engine="oscilla-cpp-metal", prefill="mlx", kv_bits=16, reused_tokens=0,
                    **{k: v for k, v in anchor.items() if k != "limit"})
    fields = ("ttft_s first_text_s decode_tps first_ns visible_ns last_ns phys_footprint_peak_bytes "
              "resident_bytes peak_rss_bytes before start end spawn_ns elapsed_ns wall_s checks").split()
    check(set(row) == set(expected) | set(fields), "unexpected evidence fields")
    same({k: row[k] for k in expected}, expected, "route, order, hashes or full IDs")
    check(all(M["positive"](row[k]) for k in ("ttft_s", "first_text_s", "decode_tps", "wall_s")) and
          all(M["count"](row[k], 1) for k in ("phys_footprint_peak_bytes", "resident_bytes",
                                              "peak_rss_bytes", "spawn_ns", "elapsed_ns")), "metrics")
    recovered = offsets(row, anchor["limit"])
    same({k: row[k] for k in recovered}, recovered, "callback offsets")
    check(type(row["before"]) is dict, "prelaunch record")
    M["load"]([row["before"]])
    start, end = row["start"], row["end"]
    span(previous, start)
    check(type(row["checks"]) is list, "power checks")
    prior = start
    for snapshot in [start, *row["checks"], end]:
        clock(snapshot, previous["swapouts_pages"])
        if snapshot is not start:
            span(prior, snapshot)
            check(snapshot["monotonic_ns"]-prior["monotonic_ns"] <= (PERIOD_S+12)*10**9, "sampling gap")
        prior = snapshot
    span(start, end)
    check(start["monotonic_ns"] <= row["spawn_ns"] and
          row["last_ns"] <= row["elapsed_ns"] <= end["monotonic_ns"]-row["spawn_ns"] and
          row["wall_s"] == (end["unix_ns"]-start["unix_ns"])/1e9, "child timing")


def seal(p, pin, raw, start, end):
    rows = list(map(parse, raw.splitlines()))
    check(len(rows) == len(p["schedule"]) and raw == b"".join(map(encode, rows)), "incomplete rows")
    clock(start, start["swapouts_pages"])
    previous = start
    for row, job in zip(rows, p["schedule"], strict=True):
        validate(row, job, p, pin, previous)
        previous = row["end"]
    clock(end, start["swapouts_pages"])
    span(previous, end)
    span(start, end)
    receipt = dict(schema=1, pin=pin, rows_sha256=digest(raw), count=len(rows),
                   start=start, end=end, binary=p["binary"], checked_assets=True)
    return rows, encode(receipt)


def replay(folder, pin, stamp):
    folder = Path(folder)
    check(M["valid_hash"](stamp) and {x.name for x in folder.iterdir()} ==
          {"plan.json", "rows.jsonl", "seal.json"}, "require one sealed series")
    p = load(folder, pin)
    receipt = read(folder / "seal.json", stamp)
    meta = parse(receipt)
    rows, expected = seal(p, pin, read(folder / "rows.jsonl"), meta["start"], meta["end"])
    check(receipt == expected, "seal mismatch")
    return dict(plan=p, rows=rows, pin=pin, stamp=stamp)


def boundary(power, start=None):
    owners = C["command"]("/usr/sbin/lsof", "-t", power["LOCK"]).splitlines()
    check(owners == [str(os.getppid())] and all(os.getenv(k) == "1" for k in FLAGS)
          and power["powered"](), "need parent-owned lane, both queues and AC")
    check(shutil.disk_usage(ROOT).free >= 3 << 30, "storage below stock minimum")
    now = C["boundary"]()
    clock(now, now["swapouts_pages"] if start is None else start["swapouts_pages"])
    if start is not None:
        span(start, now)
    return now


def stamps(model):
    return [(s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
            for k in C["MODEL"] for s in [(model / k).stat()]]


def inputs(folder, engine, model, pin, p, initial, full=False):
    check(stamps(model) == initial and C["digest"](engine / "oscilla") == p["binary"], "executable or asset")
    if full:
        same(load(folder, pin), p, "registration changed")
        same(stager()["check"](engine), p["engine"], "build changed")
        check({k: C["digest"](model / k) for k in C["MODEL"]} == p["model"] and
              stamps(model) == initial, "require original standard 14B aligned assets")
    return fixture_ids()


def wait(child, power, start, checks):
    # wait4, not cumulative RUSAGE_CHILDREN. Only poll external conditions
    # between these checks. Never request a GPU sample during the child.
    due = time.monotonic() + PERIOD_S
    while True:
        pid, status, usage = os.wait4(child.pid, os.WNOHANG)
        if pid:
            finished = time.monotonic_ns()
            child.returncode = os.waitstatus_to_exitcode(status)
            return finished, child.returncode, usage.ru_maxrss
        if time.monotonic() >= due:
            checks.append(boundary(power, start))
            due = time.monotonic() + PERIOD_S
        time.sleep(.2)


def capture(job, engine, model, p, pin, expected, power, origin, pre_run_load):
    name = job["case"]
    exe = engine / "oscilla"
    command = [exe, "probe", FIXTURES / job["command"][1], *job["command"][2:]]
    env = {k: os.environ[k] for k in ("HOME", "PATH", "TMPDIR", "LANG", *FLAGS) if k in os.environ}
    env.update(OSCILLA_MODEL_DIR=str(model), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               OS_SHUFFLE_AUDIT="1", OS_SHUFFLE_MERGE=str(job["merge"]))
    before = pre_run_load()
    checks = []
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        start = boundary(power, origin)
        spawn = time.monotonic_ns()
        child = subprocess.Popen(command, env=env, cwd=ROOT, stdin=subprocess.DEVNULL,
                                 stdout=out, stderr=err, start_new_session=True)
        try:
            finished, status, rss = wait(child, power, origin, checks)
        finally:
            power["finish"](child)
        end = boundary(power, origin)
        check(status == 0 and 0 < out.tell() < 1 << 20 and 0 < err.tell() < 4096, "child exit or output")
        out.seek(0)
        err.seek(0)
        result = projection(parse(out.read()), expected[name])
        audit = marker(err.read())
    return dict(job, **result, pin=pin, binary_sha256=p["binary"], audit=True, exit=status, route=audit,
                before=before, start=start, end=end, checks=checks, peak_rss_bytes=rss, spawn_ns=spawn,
                elapsed_ns=finished-spawn, wall_s=(end["unix_ns"]-start["unix_ns"])/1e9)


def run(folder, pin, engine, model):
    check(sys.platform == "darwin", "Darwin wait4 accounting required")
    power = helper("ProjectOutcomes/kernel_power.py")
    origin = boundary(power)
    check({x.name for x in folder.iterdir()} == {"plan.json"}, "no restart after a prior attempt")
    p = load(folder, pin)
    host = dict(cpu=C["command"]("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"),
                ram_bytes=int(C["command"]("/usr/sbin/sysctl", "-n", "hw.memsize")),
                macos=C["command"]("/usr/bin/sw_vers", "-productVersion"))
    same(host, p["host"], "host changed")
    read(C["DRIVER"], C["DRIVER_PIN"])
    pre_run_load = runpy.run_path(str(C["DRIVER"]))["pre_run_load"]
    initial = stamps(model)
    raw_path = folder / "rows.jsonl"
    previous = origin
    index = None
    def interrupted(*_):
        raise RuntimeError("series interrupted or expired")
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGALRM):
        signal.signal(sig, interrupted)
    left = LIMIT_S - (time.monotonic_ns()-origin["monotonic_ns"])/1e9
    check(left > 0, "series deadline")
    signal.setitimer(signal.ITIMER_REAL, left)
    try:
        with raw_path.open("xb") as stream:
            inputs(folder, engine, model, pin, p, initial, full=True)
            for job in p["schedule"]:
                index = job["index"]
                expected = inputs(folder, engine, model, pin, p, initial)
                row = capture(job, engine, model, p, pin, expected, power, origin, pre_run_load)
                stream.write(encode(row))
                stream.flush()
                validate(row, job, p, pin, previous)
                previous = row["end"]
                print(json.dumps(dict(index=index, pair=job["pair"], merge=job["merge"],
                                      checked=len(row["ids"]), shuffled=row["route"]["shuffled"])),
                      file=sys.stderr, flush=True)
        inputs(folder, engine, model, pin, p, initial, full=True)
        _, receipt = seal(p, pin, read(raw_path), origin, boundary(power, origin))
        write_new(folder / "seal.json", receipt)
        return digest(receipt)
    except BaseException as exc:
        # No raw model paths, prompts, stderr or unbounded exception text.
        write_new(folder / "incomplete.json", encode(dict(pin=pin, index=index, error=type(exc).__name__)))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def main():
    cli = ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="mode", required=True)
    for mode in ("init", "run", "replay"):
        ap = actions.add_parser(mode)
        ap.add_argument("folder", type=Path)
        if mode != "replay":
            ap.add_argument("--engine", type=Path, required=True)
        if mode != "init":
            ap.add_argument("--pin", required=True)
        if mode == "init":
            ap.add_argument("--screen", type=Path, required=True)
        elif mode == "run":
            ap.add_argument("--model", type=Path, required=True)
        else:
            ap.add_argument("--stamp", required=True)
    args = cli.parse_args()
    os.umask(0o077)
    if args.mode == "init":
        print(init(args.folder, args.engine.resolve(strict=True), args.screen))
    elif args.mode == "run":
        print(run(args.folder, args.pin, args.engine.resolve(strict=True), args.model.resolve(strict=True)))
    else:
        out = replay(args.folder, args.pin, args.stamp)
        print(json.dumps(dict(pin=args.pin, stamp=args.stamp, children=len(out["rows"]), pairs=6,
                              checked_ids=sum(len(r["ids"]) for r in out["rows"]),
                              scope="route, clocks and anchored outputs only", release_qualified=False)))


if __name__ == "__main__":
    main()
