"""Register, run once, or replay a four-request native attention check.

Only 'run' opens the checkpoint or invokes either binary. The evidence folder
retains synthetic predictions, geometry, counters, timings and digests only.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import stat
from statistics import median
import subprocess
import tempfile
import time


REV = "625f87118665f65e4315b0594b01ecfc8264515f"
FIXTURE = "87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7"
SOURCE = "4539501e7818943afca43ce5df6c6f8480b70422524c8f9aa5448972f31922af"
HOST_STAGE = "d334914f9f625f28d06cee270c5edf1e8b0719d9e9d97f5f2486691f4bf511b6"
CAPTURE_STAGE = "23c0bd0a5d3e0758ebb7a0dd79d4c2688c1a6afc29f804250c8fafc555a17ee7"
GROUP = "c81d8378d0c73c32783701eb272d7cc88889125fab8184932f603086ba576323"
IDENTITY = "90f61d8f38a2feb1329b79673c8b7bffbb8f7232610ea4e696208dac8f2d88ce"
MODEL = "fc6601c70a524736e7f9fd61d2353cd615272e8ba605509528d2043f431f34ce"
FRESH = {
    8192: ("v4-8192", "b1afac20df781c365821fcbd01b172bf8817f4170d1950e5b3a8ecc639e78ea2",
           "b45412483b6ff2e5a7ee1f5d5fe899db2f1d4e07547a5077aafdaf352e549923"),
    32704: ("v6-32704", "7732a6d7edf5272512a38b1cc3b658ddd5780980e0ee99a70f0dabc45549e568",
            "53122119b6d29457094c6513505c5769849e90e24401c4c2beea6f318bf0744c"),
}
NAMES = ["baseline", "agent_a", "agent_b", "chat"]
OWNERS = ["owner", "agent_a", "agent_b", "chat"]
PREFIX = {8192:6144, 32704:30660}
DEVICE, RAM = "Apple M5 Pro", 48 << 30
ORDER = [0,1,1,0]*4
HOST_FILES = ("build.sh", "host.mm", "decode.metal", "cases.h", "manifest.json")
STAGES = {"capture", "bench", "stage.json", *HOST_FILES}
ROW = 40*1152
RECORDS = {"plan.json", "attempt.json", "observations.json"}


class Invalid(ValueError):
    pass


def check(ok, message):
    if not ok:
        raise Invalid(message)


def parse(data):
    def pairs(items):
        obj = dict(items)
        check(len(obj) == len(items), "duplicate key")
        return obj

    def finite(s):
        x = float(s)
        check(math.isfinite(x), "non-finite number")
        return x
    return json.loads(data, object_pairs_hook=pairs, parse_constant=finite, parse_float=finite)


def canonical(data):
    return json.dumps(data, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def encode(data):
    return canonical(data) + b"\n"


def sha(raw):
    return sha256(raw).hexdigest()


def valid(value):
    return type(value) is str and value != "0"*64 and re.fullmatch("[0-9a-f]{64}", value)


def pinned(path, pin):
    raw = path.read_bytes()
    check(sha(raw) == pin, "unregistered input")
    return raw


def write(path, data):
    with path.open("xb") as f:
        f.write(data)


def finite_positive(x):
    return type(x) in (float,int) and math.isfinite(x) and x > 0


def checked(row, expected, others=()):
    check(type(row) is dict and set(row) == set(expected) | set(others) and
          canonical({k:row[k] for k in expected}) == canonical(expected), "wrong fields or fixed metadata")


def controls(root, n):
    name, raw_pin, _ = FRESH[n]
    data = pinned(root/name/f"{n}-controls/results.jsonl", raw_pin)
    return [{k:r[k] for k in ("case", "prompt_sha256", "cache_sha256", "ids")}
            for r in map(parse, data.splitlines())]


def fixtures(directory, n, fresh):
    data = parse(pinned(directory/"manifest.json", FIXTURE))
    cases = {r["name"]:r for r in data["cases"] if r["size"] == n}
    p = PREFIX[n]
    seed = None
    for i, name in enumerate(NAMES):
        c = cases[name]
        check((c["project"], c["session"], c["project_tokens"], c["length"], c["sha256"]) ==
              ("orchard", OWNERS[i], p, n, fresh[i]["prompt_sha256"]), "owner or prompt mismatch")
        ids = parse(pinned(directory/c["path"], c["sha256"]))
        if seed is None:
            seed = ids
        check(len(ids) == n and ids[:p] == seed[:p] and (not i or ids[p] != seed[p]), "changed private suffix")


def capture_metadata(n, hashes):
    return dict(schema=1, source=REV, manifest=FIXTURE, layer=20, prompt=n, step=0,
                public_rows=PREFIX[n], tail_rows=n+1-PREFIX[n], blocks=256, cases=NAMES, sha256=hashes)


def leaves(n):
    sizes = {"public.bin": PREFIX[n]*1152}
    for i in range(4):
        sizes.update({f"q{i}.bin":10240, f"out{i}.bin":10240, f"tail{i}.bin":(n+1-PREFIX[n])*1152})
    return sizes


def inventory(directory, n):
    sizes = leaves(n)
    folder = directory.lstat()
    check(stat.S_ISDIR(folder.st_mode) and stat.S_IMODE(folder.st_mode) == 0o700
          and folder.st_uid == os.geteuid(), "unsafe vector directory")
    check({f.name for f in directory.iterdir()} == set(sizes) | {"capture.json"}, "transient files")
    hashes = {}
    for name in [*sizes, "capture.json"]:
        path = directory/name
        s = path.lstat()
        check(stat.S_ISREG(s.st_mode) and stat.S_IMODE(s.st_mode) == 0o600 and s.st_nlink == 1
              and s.st_uid == os.geteuid(), "unsafe vector file")
        if name == "capture.json":
            check(s.st_size < 4096 and path.read_bytes() == canonical(capture_metadata(n, hashes)),
                  "capture header or file hash disagreement")
        else:
            check(s.st_size == sizes[name], "invalid vector size")
            words = memoryview(path.read_bytes()).cast("H")
            # BF16 Q and output. Each packed K/V half starts with 64 code
            # bytes per head, followed by 4 bytes of scales and 4 of biases.
            if name.startswith(("tail","public")):
                half = len(words)//2
                planes = [words[i+half*8//9:i+half] for i in (0,half)]
            else:
                planes = [words]
            check(not any(w & 0x7f80 == 0x7f80 for plane in planes for w in plane), "non-finite BF16")
            hashes[name] = sha(words)
    hashes["capture.json"] = sha(canonical(capture_metadata(n, hashes)))
    return hashes


def stage(capture, bench):
    for path in (capture, bench):
        check(path.is_file() and not path.is_symlink() and os.access(path, os.X_OK), "missing executable")
    root = capture.resolve().parents[3]
    raw = pinned(root/"stage.json", CAPTURE_STAGE)
    meta = parse(raw)
    checked(meta, dict(schema=1, source=REV), ("generator", "input", "output"))
    check(meta["output"] and meta["input"] and set(meta["generator"]) == {"stage.py","ProjectVectors.hpp"},
          "missing staged sources")
    for rel, pin in meta["output"].items():
        check(not Path(rel).is_absolute() and ".." not in Path(rel).parts, "unexpected stage path")
        pinned(root/rel, pin)
    generated = parse(pinned(bench.parent/"manifest.json", HOST_STAGE))["staged"]
    result = {key:sha((bench.parent/key).read_bytes()) for key in HOST_FILES}
    check(result == {**generated, "manifest.json":HOST_STAGE}, "changed host stage")
    result.update({"capture":sha(capture.read_bytes()), "bench":sha(bench.read_bytes()), "stage.json":sha(raw)})
    return result


def layout(n, fresh, files):
    check(type(n) is int and n in FRESH and sha(encode(fresh)) == FRESH[n][2], "changed fresh comparison")
    check(set(files) == STAGES and all(map(valid,files.values())) and files["capture"] != files["bench"]
          and files["decode.metal"] == SOURCE and files["manifest.json"] == HOST_STAGE
          and files["stage.json"] == CAPTURE_STAGE, "changed registration")
    return dict(schema=1, device=DEVICE, ram=RAM, prompt=n, source=REV, files=files,
                checker=sha(Path(__file__).read_bytes()), synthetic_screen=GROUP, model=MODEL, manifest=FIXTURE,
                fresh_sha256=FRESH[n][1], fresh=fresh, project="orchard", account="synthetic", owners=OWNERS,
                cases=NAMES, slots=[0,0,1,2], public_rows=PREFIX[n], step=0, layer=20, generated=64,
                methods=["separate","grouped"], order=ORDER, min_saving=.03, min_wins=6)


def prepare(a, n):
    fresh = controls(a.evidence_root, n)
    fixtures(a.fixtures, n, fresh)
    screen = parse(pinned(a.evidence_root/"group-01/verified.json", GROUP))
    check(f"{n}-4" in screen["next_tests"], "shape did not clear the synthetic screen")
    return layout(n, fresh, stage(a.capture, a.bench))


def clock(t, limit):
    checked(t, dict(power_start="AC Power", power_end="AC Power", swapouts=0), ("elapsed_s","wall_s"))
    check(finite_positive(t["elapsed_s"]) and finite_positive(t["wall_s"]) and t["elapsed_s"] <= limit
          and abs(t["elapsed_s"]-t["wall_s"]) < .5, "invalid command clocks")


def requests(plan, rows, elapsed):
    n, p = plan["prompt"], plan["public_rows"]
    check(type(rows) is list and len(rows) == 4, "incomplete capture")
    end = 0
    for i, (c,r) in enumerate(zip(plan["fresh"], rows, strict=True)):
        use, retained = p if i else 0, max(1, i)
        pitch = lambda v: ((v+511)//512)*512
        expected = dict(c, sequence=i, run=f"vectors-{i}", size=n, length=n, route="shared", cancelled=False,
                        audit=True, reason="", reused=use, processed=n-use, prefix_used=p, shared_tokens=p,
                        shared_bytes=p*ROW, cache_bytes=(n+63)*ROW, current_private_bytes=(n+63-p)*ROW,
                        private_bytes=retained*(n+63-p)*ROW, allocated_bytes=(pitch(p)+retained*pitch(n+64-p))*ROW)
        timers = ("initialize_s","prepare_s","since_entry_s","wall_s","ttft_s","visible_s","total_s")
        checked(r, expected, (*timers,"clock_ns","entry_ns","peak_mlx_bytes"))
        check(all(finite_positive(r[k]) for k in timers) and
              all(type(r[k]) is int and r[k]>0 for k in ("clock_ns","entry_ns","peak_mlx_bytes")),
              "invalid capture clocks or memory")
        begin = (r["clock_ns"]-r["entry_ns"])/1e9
        check(r["entry_ns"] == rows[0]["entry_ns"] and r["initialize_s"] == rows[0]["initialize_s"] and
              (end or r["initialize_s"])+r["prepare_s"] <= begin+1e-8 and
              r["ttft_s"] <= r["visible_s"] <= r["total_s"] <= r["wall_s"] and
              -1e-8 <= r["since_entry_s"]-begin-r["wall_s"] < .01 and r["since_entry_s"] <= elapsed,
              "inconsistent request history")
        end = r["since_entry_s"]


def analyze(n, r, inputs, elapsed):
    check(set(inputs) == set(leaves(n)) | {"capture.json"} and all(map(valid,inputs.values())),
          "missing vector input")
    check(len(set(inputs.values())) == 14 and inputs["capture.json"] == sha(canonical(capture_metadata(
        n, {k:v for k,v in inputs.items() if k != "capture.json"}))), "wrong vector manifest")
    zeros = dict(grouped_native=0, stock_native=0, separate_native=0, grouped_separate=0)
    expected = dict(schema=1, n=n, device=DEVICE, ram=RAM, layers=40, layer=20, position=n, sessions=4,
                    tokens=1, heads=40, kv_heads=8, dim=128, values=20480, methods=["separate","grouped"],
                    mismatch=zeros, nonfinite_count=0, inputs=inputs, source=SOURCE, public_rows=PREFIX[n],
                    tail_rows=n+1-PREFIX[n], blocks=256, denials=7, independent_oracles=6,
                    verified_batches=20, private_changes=1, fallback_dispatches=0)
    checked(r, expected, ("timings",))
    times = r["timings"]
    check(type(times) is list and len(times) == len(ORDER), "missing paired timings")
    for sample, arm in zip(times, ORDER, strict=True):
        check(type(sample) is list and len(sample) == 3 and all(type(x) is int for x in sample) and
              sample[0] == arm and 0 < sample[1] <= sample[2], "wrong arm, order or timing")
    check(sum(v[2] for v in times) < elapsed*1e9, "overlapping host timings")

    def metric(k):
        values = [[x[k] for x in times if x[0] == arm] for arm in (0,1)]
        a, b = map(median, values)
        wins = sum(y<x for x,y in zip(*values, strict=True))
        return dict(separate_us=a/1000, grouped_us=b/1000, paired_wins=wins, pairs=len(values[0]),
                    median_duration_saving=1-b/a,
                    median_paired_saving=median(1-y/x for x,y in zip(*values, strict=True)))
    gpu, host = metric(1), metric(2)
    return dict(prompt=n, sessions=4, matched_ids=256, matching_caches=4, layer=20, position=n,
                compared_bf16_words=20480, gpu=gpu, host=host,
                local_signal=gpu["median_duration_saving"]>=.03 and gpu["paired_wins"]>=6,
                release_qualified=False, scope="One attention layer at the first native decode step. Four "
                "sequential captures include a slot replacement. The comparison excludes capture and packing. "
                "It measures neither concurrent session throughput nor end-to-end latency.")


def read_plan(directory, pin):
    data = pinned(directory/"plan.json", pin)
    info = parse(data)
    check(data == encode(layout(info["prompt"], info["fresh"], info["files"])), "wrong plan")
    return info


def replay(directory, pin, evidence=None):
    check({p.name for p in directory.iterdir()} == RECORDS and all(not p.is_symlink() for p in directory.iterdir()),
          "invalid archive contents")
    plan = read_plan(directory, pin)
    files = {k:(directory/k).read_bytes() for k in RECORDS}
    checksum = sha(encode({k:sha(v) for k,v in files.items()}))
    check(evidence is None or checksum == evidence, "changed evidence")
    check(files["attempt.json"] == encode(dict(plan_sha256=pin)), "missing launch record")
    obs = parse(files["observations.json"])
    checked(obs, {}, ("capture_clock","bench_clock","rows","host","inputs"))
    clock(obs["capture_clock"], 640)
    clock(obs["bench_clock"], 300)
    requests(plan, obs["rows"], obs["capture_clock"]["elapsed_s"])
    return dict(analyze(plan["prompt"],obs["host"],obs["inputs"],obs["bench_clock"]["elapsed_s"]),
                plan_sha256=pin,evidence_sha256=checksum)


def model_check(root):
    expected = parse(pinned(root/"v7.registration.json", IDENTITY))["inputs_sha256"]
    check(sha(encode(expected)) == MODEL, "wrong model profile")
    for name, pin in expected.items():
        with (Path(os.environ["OSCILLA_MODEL_DIR"])/name).open("rb") as f:
            h = sha256()
            while chunk := f.read(4 << 20):
                h.update(chunk)
        check(h.hexdigest() == pin, "wrong model file")


def system(*args):
    return subprocess.check_output(args, text=True, timeout=5, stderr=subprocess.DEVNULL).strip()


def invoke(args, cwd, env, limit):
    def power():
        return system("/usr/bin/pmset","-g","batt").splitlines()[0].split("'")[1]
    def swaps():
        return int(re.search(r"^Swapouts:\s+(\d+)",system("/usr/bin/vm_stat"),re.M)[1])
    before, source = swaps(), power()
    check(source == "AC Power", "AC power required")
    start, wall = time.monotonic(), time.time()
    data = subprocess.run(args, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, timeout=limit, check=True).stdout
    info = dict(elapsed_s=time.monotonic()-start, wall_s=time.time()-wall, swapouts=swaps()-before,
                power_start=source, power_end=power())
    clock(info, limit)
    check(len(data) < 128*1024, "unexpected child output")
    return data, info


def run(a):
    root = a.directory
    plan = read_plan(root, a.pin)
    n = plan["prompt"]
    check(os.getenv("OS_LOCAL_M5_QUEUE") == os.getenv("OS_CORE_QUEUE") == "1", "use the shared device lock")
    check({p.name for p in root.iterdir()} == {"plan.json"} and not (root/"plan.json").is_symlink(),
          "already attempted or dirty directory")
    check(system("/usr/sbin/sysctl","-n","machdep.cpu.brand_string") == DEVICE and
          int(system("/usr/sbin/sysctl","-n","hw.memsize")) == RAM and
          shutil.disk_usage(tempfile.gettempdir()).free > 10<<30, "unexpected host or storage")
    model_check(a.evidence_root)
    check(prepare(a,n) == plan, "changed stage")
    resource.setrlimit(resource.RLIMIT_CORE, (0,0))
    write(root/"attempt.json", encode(dict(plan_sha256=a.pin)))
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OS_PROJECT_VECTORS="layer20",
               OSCILLA_MODEL_DIR=str(Path(os.environ["OSCILLA_MODEL_DIR"]).resolve()))
    for key in ("OS_PROBE_TIMING_ONLY","OS_RESEARCH_ARCHIVE"):
        env.pop(key, None)
    with tempfile.TemporaryDirectory(prefix="project-vector-") as temp:
        directory = Path(temp).resolve()
        check(not directory.is_relative_to(root.resolve()) and stat.S_IMODE(directory.stat().st_mode) == 0o700,
              "invalid scratch directory")
        env["VECTOR_DIR"] = str(directory)
        data,t1 = invoke([a.capture.resolve(),a.fixtures.resolve(),str(n),"shared","vectors",*NAMES],
                         a.capture.parent,env,640)
        rows = [parse(line) for line in data.splitlines()]
        requests(plan, rows, t1["elapsed_s"])
        inputs = inventory(directory,n)
        check(stage(a.capture,a.bench) == plan["files"], "binary changed after capture")
        env.pop("OSCILLA_MODEL_DIR",None)
        data,t2 = invoke([a.bench.resolve(),str(n),directory],a.bench.parent,env,300)
        result = parse(data)
        check(inventory(directory,n) == inputs, "changed vector during replay")
        analyze(n,result,inputs,t2["elapsed_s"])
    check(not directory.exists() and prepare(a,n) == plan, "cleanup or stage changed")
    model_check(a.evidence_root)
    write(root/"observations.json", encode(dict(capture_clock=t1,bench_clock=t2,rows=rows,host=result,inputs=inputs)))


def interrupt(signum, frame):
    # Finish the cleanup even if the caller repeats the interruption.
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, signal.SIG_IGN)
    raise InterruptedError


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="action", required=True)
    for mode in ("init","run","replay"):
        cmd = modes.add_parser(mode)
        cmd.add_argument("directory",type=Path)
        if mode != "replay":
            for name in ("fixtures","capture","bench","evidence-root"):
                cmd.add_argument("--"+name,type=Path,required=True)
        if mode != "init":
            cmd.add_argument("--pin",required=True)
        if mode == "init":
            cmd.add_argument("--size",type=int,choices=(8192,32704),required=True)
        elif mode == "replay":
            cmd.add_argument("--evidence")
    a = p.parse_args()
    os.umask(0o077)
    try:
        if a.action == "init":
            data = encode(prepare(a,a.size))
            a.directory.mkdir(mode=0o700,parents=True)
            write(a.directory/"plan.json",data)
            print(sha(data))
        else:
            if a.action == "run":
                for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
                    signal.signal(sig, interrupt)
                run(a)
            print(json.dumps(replay(a.directory,a.pin,getattr(a,"evidence",None)),indent=2,allow_nan=False))
    except Invalid as error:
        raise SystemExit(str(error)) from None
    except Exception as error:
        raise SystemExit("vector check failed ("+type(error).__name__+")") from None
