"""Cross-check the conservative C++17 policy against the pinned offline planner."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
PLANNER = "98ae83e9109087bd7f81a5022ea9cf0013abaef34c0949c3a418c79a246d893f"
PINS = {
    "ProjectBudget.cpp": "42c726c7640864665ac12709060c558f2cab381c5113d9056406f6ba34ec6012",
    "include/OscillaProjectBudget.h": "d3eee5bdb9e63656338ff5826c29b918a18f376df59bd9508d074ccc09370b98",
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def pinned(path, digest):
    data = path.read_bytes()
    check(sha256(data).hexdigest() == digest, f"unexpected source {path.name}")
    return data


def sources(root):
    # Compile only the exact verified bytes. Do not search other checkouts.
    engine = root if (root / "ProjectBudget.cpp").is_file() else root / "Sources/OscillaEngine"
    return {Path(name).name: pinned(engine/name, digest) for name, digest in PINS.items()}


def compile_check(engine, inputs):
    files = sources(engine)
    for name in ("CompatibleOrder.hpp", "check.cpp"):
        files[name] = (HERE / name).read_bytes()
    build = Path.cwd() / ".build"
    build.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=build, prefix="compatible-order-") as scratch:
        for name, data in files.items():
            (Path(scratch) / name).write_bytes(data)
        env = dict(os.environ, TMPDIR=scratch, CLANG_MODULE_CACHE_PATH=str(Path(scratch)/"cache"))
        command = ["c++", "-std=c++17", "-O0", "-Wall", "-Wextra", "-Werror", "-pedantic",
                   "check.cpp", "ProjectBudget.cpp", "-o", "check"]
        subprocess.run(command, cwd=scratch, env=env, check=True, timeout=60)
        result = subprocess.run(["./check"], input=inputs, cwd=scratch, env=env,
                                capture_output=True, check=False, timeout=10)
        check(result.returncode == 0 and not result.stderr, "C++ checks failed: " + result.stderr.decode())
        return result.stdout


def trials(o):
    data = o["DATA"].read_bytes()
    o["P"]["compare"](data)  # also validates corpus and the original 1,090-tuple digest
    for layout in json.loads(data)["layouts"]:
        batch = o["ready"](layout)
        for sign in (1,-1):
            for offset in range(16):
                jobs = [batch[(offset + sign*j) % 16] for j in range(16)]
                fields = [layout["cap"]]
                for t in jobs:
                    fields.extend([t.number, t.n])
                yield layout, jobs, " ".join(map(str, fields)) + "\n"


def expected(o, batch, index):
    outcome = o["evaluate"](batch, "blocked", batch[0].scope)
    by_id = {t.number: t for t in batch}
    jobs = [by_id[k] for k in outcome["order"]]
    fields, denied = [index], []
    for a, b in zip(jobs[::2], jobs[1::2], strict=True):
        w = o["charge"](a, b)
        published = o["P"]["plan"](a.n, a.cap).published
        retry = 0
        if w.deferred:
            denied.append(b.number)
            retry = o["CHAT"] + o["pages"](b.n + o["OUTPUT"])*o["ROW"] + o["RESERVE"]
        fields.extend([a.number,b.number,published,w.reused,w.seed_request,w.seed_held,w.required,
                       int(w.deferred),retry,w.admitted_peak,w.retained_peak])
    fifo = [b.number for a,b in zip(batch[::2],batch[1::2],strict=True) if o["charge"](a,b).deferred]
    return (" ".join(map(str,fields)) + "\n").encode(), fifo, denied


def verify(engine):
    planner = HERE / "order.py"
    pinned(planner, PLANNER)
    o = runpy.run_path(str(planner))
    cases = list(trials(o))
    check(len(cases) == 128, "fixture count")
    raw = compile_check(Path(engine), "".join(t[2] for t in cases).encode())
    return verify_rows(o, cases, raw)


def verify_rows(o, cases, raw):
    lines = raw.splitlines(keepends=True)
    check(len(cases) == 128, "incomplete fixture")
    check(len(lines) == len(cases), "missing or additional rows")
    layouts = []
    for i, ((layout, batch, _), line) in enumerate(zip(cases, lines, strict=True)):
        wanted, fifo, denied = expected(o, batch, i)
        check(line == wanted, f"wrong native order, charges or release outcome in order {i}")
        added = sorted(set(denied) - set(fifo))
        if i % 32 == 0:
            layouts.append(dict(base=layout["base_ids"], layout=layout["private"],
                                recorded_fifo_retry_ids=fifo, recorded_blocked_retry_ids=denied,
                                recorded_new_retry_ids=added, orders_with_new_retry=0,
                                max_new_retry_ids_per_order=0))
        report = layouts[-1]
        report["orders_with_new_retry"] += int(bool(added))
        report["max_new_retry_ids_per_order"] = max(report["max_new_retry_ids_per_order"], len(added))
    return dict(schema=1, policy="blocked", planner=PLANNER, corpus=o["P"]["CORPUS"], engine=PINS,
                matched_orders=len(lines), matched_pairs=8*len(lines), layouts=layouts,
                native_rows_sha256=sha256(raw).hexdigest(), release_qualified=False)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--engine", type=Path, required=True,
                        help="repository root or pinned Sources/OscillaEngine directory")
    print(json.dumps(verify(parser.parse_args().engine), sort_keys=True, indent=2))
