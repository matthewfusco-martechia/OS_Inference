"""Run isolated feed-forward trials on one M4. Start inside qwen under lockf.

Example actions, in order: init, tune:8192:original, tune:8192:prior,
register:8192:dayff-attnrectc-768:OS_FF_SPEED=pair, tune:8192:dayff-attnrectc-768,
select:8192:dayff-attnrectc-768, confirm:8192, export. No changes to the stock runner.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import time
from types import ModuleType

here = Path(__file__).resolve().parent
root = Path.cwd().parent
bench = root / "pbench"
study = globals().get("study", "ff")
if study not in ("ff", "mm", "sync", "arch"):
    raise ValueError("Unknown study")
out = root / "results" / study
runner = bench / "fastnight2" / "run_night.py"
runner_sha = "566684444179bddc689045995e658020bcbba54ff55c58e2a03326b00940701a"
checkpoints = runpy.run_path(str(here / "independent_attention_check.py"))
audit = runpy.run_path(str(here / "ff_verify.py"), init_globals={"study": study})
counter = runpy.run_path(str(here / "memory_samples.py"))
prior = audit["INCUMBENT"]
tasks = ("dictionary", "logbook", "program", "routing")
orders = [[0, 1, 2], [2, 1, 0], [1, 2, 0], [0, 2, 1]]
seed0 = audit["SEED"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def physical_splits(s):
    if s["mode"] == "original":
        return 0
    flags = s["env"]
    blocks = int(flags.get("OS_FF_TAIL_BLOCKS", "3"))
    paired = flags.get("OS_FF_SPEED") == "pair"
    # Q + O + down plus one or two input projections. The 32K path
    # retains 11 splits outside the variable-length tail in each layer.
    if s["n"] == 8192:
        return (156 if paired else 195) + (39 if s["build"] == "daypanel" else 0)
    return 429 + blocks * (78 if paired else 117)


def frozen_worker():
    require(sha(runner) == runner_sha, "Changed measurement implementation")
    code = runner.read_text()
    # Retain the old sampler, model launch, timing and comparison code. The
    # original hard-coded split count assumes two separate products per pair.
    anchor = 'd["split_projections"] == splits'
    require(code.count(anchor) == 1, "Missing split check")
    code = code.replace(anchor, 'd["split_projections"] == physical_splits(spec)')
    anchor = 'd["overlapped_attention"] == (39 * groups if grouped else 0)'
    require(code.count(anchor) == 1, "Missing overlap check")
    code = code.replace(anchor, 'd["overlapped_attention"] == (78 if spec["build"] == "daypanel" '
                        'and n == SHORT else (39 * groups if grouped else 0))')
    module = ModuleType("frozen")
    module.physical_splits = physical_splits
    module.__file__ = str(here / f"{study}_run.py")
    exec(compile(code, str(runner), "exec"), module.__dict__)
    module.OUT = out
    return module


base = frozen_worker()


def identity(mode, diag):
    build, style, _ = audit["spec"](mode)
    if mode == "original":
        return bench / ("state" if diag else "ref") / "oscilla", {}
    require(style in ("attnrectc", "attnclip"), "Unknown strategy")
    path = bench / (build + ("diag" if diag else "")) / "oscilla"
    metal = {name: sha(path.parent / name) for name in ("attention.h", "attention.inc", "gemm.h")}
    return path, metal


def register(plan, mode, env):
    audit["flags"](env, plan["n"])
    if mode != "original":
        require(audit["spec"](mode)[1] == audit["spec"](prior[plan["n"]])[1], "Wrong schedule")
    normal, metal = identity(mode, False)
    diagnostic, other = identity(mode, True)
    require(metal == other, "Different Metal in audit")
    hashes = [sha(normal), sha(diagnostic)]
    if mode in plan["sha_by_mode"]:
        require(plan["sha_by_mode"][mode] == hashes and plan["env"][mode] == env and
                plan["metal"][mode] == metal, "Changed registered build")
        return
    require(len(plan["methods"]) == 2, "Selection already frozen")
    plan["sha_by_mode"][mode] = hashes
    plan["metal"][mode] = metal
    plan["env"][mode] = env
    if mode not in plan["methods"]:
        plan["screens"].append(mode)


def publish(file):
    bucket = os.environ["BUCKET"]
    require(re.fullmatch(r"oslo-m4-ff-[a-z0-9-]+-artifacts-[a-z0-9-]+", bucket), "Unexpected destination")
    require(file.parent == out and file.suffix == ".json", "Only compact synthetic results")
    subprocess.run(["aws", "s3", "cp", "--only-show-errors", "--sse", "AES256", str(file),
                    f"s3://{bucket}/results/{study}/{file.name}"], timeout=50, check=True)


def save_plans(plans):
    audit["manifest"](plans)
    for p in plans:
        pin = out / f"pin-{p['n']}.json"
        if pin.exists():
            require(p == read(pin), "Frozen plan mismatch")
    base.atomic(out / "plans.json", plans)
    publish(out / "plans.json")


def initialize():
    require(not (out / "plans.json").exists(), "Already initialized")
    (out / "raw").mkdir(exist_ok=True, parents=True)
    plans = []
    for n, incumbent in prior.items():
        p = dict(n=n, methods=["original", incumbent], seed=seed0, order=orders,
                 screens=[], sha_by_mode={}, env={}, metal={})
        for mode in p["methods"]:
            register(p, mode, audit["CONTROL_FLAGS"].get(mode, {}))
        if study in ("mm", "sync", "arch"):
            previous = {"mm":"ff", "sync":"mm", "arch":"sync"}[study]
            archive = out.parent / previous
            past = read(archive / "plans.json")
            summary = read(archive / "verified.json")
            require(audit["digest"](past) == audit[previous.upper()+"_PIN"] == summary["plans_sha256"]
                    and summary["status"] == "verified", "Unverified previous study")
            old = next(plan for plan in past if plan["n"] == n)
            index = 1 if (study, n) in (("sync",8192), ("arch",32704)) else 2
            require(old["methods"][index] == incumbent, "Incorrect previous winner")
            for mode in p["methods"]:
                for key in ("env", "metal", "sha_by_mode"):
                    require(old[key][mode] == p[key][mode], "Control changed since previous study")
        plans.append(p)
    save_plans(plans)
    print("Pinned fresh builds", audit["digest"](plans), flush=True)


def item(p, phase, mode, index=0):
    n = p["n"]
    require(mode in p["sha_by_mode"], "Unregistered")
    build, style, cap = audit["spec"](mode)
    if phase == "audit":
        seed, task = 827401 + n, "routing"
    elif phase == "tune":
        seed, task = 902033 + n, "logbook"
    else:
        require(phase == "holdout" and mode in p["methods"] and len(p["methods"]) == 3, "Bad trial")
        seed, task = seed0 + n + index * 193, tasks[index]
    block = f"{phase}-{index:02}-{n}"
    return dict(id=block+"-"+mode, block=block, phase=phase, n=n, task=task, seed=seed,
                mode=mode, prefill=style, decoder="standard", build=build, cache_mib=cap, env=p["env"][mode])


def validate_build(p, s):
    mode, diag = s["mode"], s["phase"] == "audit"
    path, metal = identity(mode, diag)
    require(metal == p["metal"][mode] and sha(path) == p["sha_by_mode"][mode][int(diag)], "Build changed")
    require(s["env"] == p["env"][mode], "Changed trial settings")
    return path


def worker(s):
    require(not os.environ.get("OS_LAYER_PROBE"), "Cannot mix timing and layer probes")
    require(not any(k.startswith("OS_FF_") for k in os.environ), "Unexpected inherited tuning")
    p = next(p for p in read(out / "plans.json") if p["n"] == s["n"])
    path = validate_build(p, s)
    base.executable = lambda mode, diag: path
    os.environ.update(s["env"], OS_DAY_PLAN=s["prefill"], OS_DAY_CACHE=str(s["cache_mib"]))
    base.worker(s)


def rows():
    return [read(f) for phase in ("tune", "audit", "holdout")
            for f in sorted(out.glob(phase + "-*.json"))]


def export():
    plans, data = read(out / "plans.json"), rows()
    traces = {r["id"]: counter["collect"](out, r) for r in data if r["ok"]}
    memory = dict(columns=counter["columns"], traces=traces)
    summary = audit["verify"](plans, data, memory)
    for p in plans:
        if len(p["methods"]) == 3:
            require(read(out / f"pin-{p['n']}.json") == p, "Selected plan changed")
    base.atomic(out / "trials.json", data)
    base.atomic(out / "memory.json", json.dumps(memory, separators=(",", ":"), allow_nan=False)+"\n")
    for name in ["plans", "trials", "memory"]:
        publish(out / (name+".json"))
    base.atomic(out / "verified.json", summary)
    publish(out / "verified.json")
    audit["display"](summary)


def trial(p, phase, mode, i=0):
    s = item(p, phase, mode, i)
    path = out / (s["id"]+".json")
    binary = validate_build(p, s)
    origin = out / (s["block"]+"-original.json")
    if path.exists():
        row = read(path)
        audit["fields"](row, **s)
        audit["observation"](row, {p["n"]: p})
        require(row["ok"], "Previous trial failed")
        if mode != "original" and origin.exists():
            ref = read(origin)
            audit["fields"](ref, **item(p, phase, "original", i))
            audit["observation"](ref, {p["n"]: p})
            status = audit["outcome"](row, ref)["status"]
            if mode in p["methods"]:
                require(status == "match" and base.matches(row, ref), "Resumed trial diverged")
        return row
    require(not (out / "STOP").exists(), "Stopped")
    require(time.time()+960 < int(os.environ["FF_CUTOFF"]), "Booking ending")
    require(shutil.disk_usage(out).free > 6 * 2**30, "Insufficient storage")
    require(mode == "original" or origin.exists() or phase == "holdout", "Reference must run first")
    start = time.time()
    base.atomic(out / "active.json", dict(started=base.utc(start), **s))
    print(base.utc(start), s["id"], flush=True)
    try:
        row = dict(s, **base.run_child(s), ok=True)
        require(row["binary_sha256"] == sha(binary), "Unpinned binary")
        validate_build(p, s)
        row.pop("before", None)
        row["metal_sha256"] = p["metal"][mode]
        raw = read(out / "raw" / path.name)
        row.update(lifetime_peak=raw.get("phys_footprint_peak_bytes"),
                   samples=sum(bool(x["process"]) for x in raw["samples"]))
        require(row["samples"] >= 10, "Missing process samples")
        if mode == "original" and phase in ("tune", "audit"):
            slot = 0 if phase == "audit" else 1
            n = p["n"]
            require(row["tokens_sha256"] == checkpoints["CONTROL_TOKEN_SHA"][n][slot],
                    "Original predictions differ from earlier M4")
            if phase == "audit":
                require(row["cache_sha256"] == checkpoints["CACHE_SHA"][n],
                        "Original cache differs from earlier M4")
        if mode != "original" and origin.exists():
            ref = read(origin)
            require(ref["ok"] and ref["record_positions"] == row["record_positions"], "Bad reference")
            row.update(agrees=base.matches(row, ref) and row["exact_answer"] == ref["exact_answer"],
                       ref_id=ref["id"], ref_ttft=ref["ttft_s"], ref_peak=ref["peak_gib"],
                       saving_pct=100*(1-row["ttft_s"]/ref["ttft_s"]))
        row["seconds"] = time.time()-start
        audit["observation"](row, {p["n"]: p})
    except Exception as e:
        # Retain the local reason for diagnosis. Only a generic category leaves the host.
        base.atomic(out / "raw" / (s["id"]+".reason"), str(e)[:600])
        row = dict(s, ok=False, error=type(e).__name__, seconds=time.time()-start)
    base.atomic(path, row)
    base.atomic(out / "active.json", {})
    publish(path)
    print({k:row.get(k) for k in ("id","ok","ttft_s","peak_gib","saving_pct","agrees","error")},flush=True)
    require(row["ok"], "Trial failed")
    return row


def run(args):
    require(os.environ["OSCILLA_MODEL_DIR"] == str(Path("profile").absolute()), "Use the pinned profile")
    for action in args:
        if action == "init":
            initialize()
            continue
        if action == "export":
            export()
            continue
        name, length, *tail = action.split(":")
        n = int(length)
        plans = read(out / "plans.json")
        p = next(s for s in plans if s["n"] == n)
        mode = tail[0] if tail else ""
        if mode == "prior":
            mode = prior[n]
        if name == "register":
            env = dict(item.split("=", 1) for item in tail[1:])
            register(p, mode, env)
            save_plans(plans)
        elif name in ("tune", "audit"):
            r = trial(p, name, mode)
            if mode in p["methods"]:
                require(r.get("agrees", True), "Selected mode diverged")
        elif name == "select":
            require(mode in p["screens"] and len(p["methods"]) == 2, "Selection must be new")
            r = trial(p, "tune", mode)
            require(r.get("agrees"), "Failed screen")
            require(not any(out.glob(f"holdout-*-{n}-*.json")), "Holdouts started")
            p["methods"].append(mode)
            p["screens"].remove(mode)
            save_plans(plans)
            pin = out / f"pin-{n}.json"
            base.atomic(pin, p)
            publish(pin)
            print("Pinned", n, mode, audit["digest"](p), flush=True)
            print("Plans SHA256", audit["digest"](plans), flush=True)
        elif name == "confirm":
            require(p == read(out / f"pin-{n}.json") and len(p["methods"]) == 3, "Unselected")
            for phase in ("tune", "audit"):
                for m in p["methods"]:
                    r = trial(p, phase, m)
                    require(m == "original" or r["agrees"], "Preparation mismatch")
            for i, order in enumerate(p["order"]):
                for index in order:
                    r = trial(p, "holdout", p["methods"][index], i)
                    require(r.get("agrees", True), "Holdout mismatch")
                group = [trial(p, "holdout", m, i) for m in p["methods"]]
                require(all(base.matches(group[0], r) for r in group[1:]), "Holdout mismatch")
                print("Confirmed", n, tasks[i], [round(x["ttft_s"],3) for x in group],flush=True)
        else:
            raise ValueError("Unknown action")


if __name__ == "__main__":
    if sys.argv[1] == "trial":
        worker(json.loads(sys.argv[2]))
    else:
        run(sys.argv[1:])
