"""Run isolated, pre-registered project-session trials in a serialized hardware queue.

The parent supplies a short-lived synthetic key over a pipe. Nothing is persisted
to Keychain. Each restored request has a new process. OS file caches can be warm.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import secrets
import shutil
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
capacity = runpy.run_path(str(HERE.parent / "context_capacity.py"))
estimate = runpy.run_path(str(HERE.parent / "resident_memory.py"))["estimate"]
verify = runpy.run_path(str(HERE / "verify.py"))
check = verify["check"]
PROBE = ROOT/".build/project/bin/project-probe"
NAMES = ("baseline", "agent_a", "agent_b", "chat")
SEQUENCES = {
    "controls": [("fresh", name) for name in NAMES],
    "agents": [("independent", *NAMES), ("shared", *NAMES),
               ("live", *NAMES)],
    "reverse": [("live", "baseline", "agent_b", "agent_a", "chat"),
                ("shared", "baseline", "agent_b", "agent_a", "chat"),
                ("independent", "baseline", "agent_b", "agent_a", "chat")],
    "cancel": [("shared", *NAMES, "prefill/agent_a", "agent_b", "agent_a",
                "decode/agent_b", "agent_a", "agent_b")],
    "restart": [("save", "baseline"), ("restored", "baseline"), ("restored", "agent_a"),
                ("restored", "edit_at"), ("fresh", "edit_at")],
    "repeat": [("save", "baseline"), ("fresh", "agent_a"), ("restored", "agent_a"),
               ("restored", "agent_b"), ("fresh", "agent_b")],
    "edits": [("fresh", name) for name in ("edit_before", "edit_at", "edit_after", "changed_width")]
             + [("shared", "baseline", "edit_before", "edit_at", "edit_after", "changed_width")],
    "miss": [("save", "baseline"), ("restored", "changed_width"), ("damaged", "agent_a"),
             ("absent", "agent_a")],
    "isolation": [("fresh", name) for name in ("unrelated", "foreign_scope", "chat_short")]
                 + [("shared", "baseline", "agent_a", "foreign_scope", "unrelated", "chat_short")],
    "short": [("fresh", "chat_short"), ("shared", "chat_short")],
}


def file_hash(p):
    with p.open("rb") as f:
        h = sha256()
        while b := f.read(4 << 20):
            h.update(b)
        return h.hexdigest()


def platform():
    def out(*args):
        return subprocess.check_output(args, text=True).strip()
    return dict(device=out("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"),
                ram=int(out("/usr/sbin/sysctl", "-n", "hw.memsize")),
                os=out("/usr/bin/sw_vers", "-productVersion"))


def power():
    return subprocess.check_output(["/usr/bin/pmset", "-g", "batt"], text=True).splitlines()[0].split("'")[1]


def system_swaps():
    return capacity["sample"](0, time.monotonic())["swapouts_pages"]


def observe(pid, start):
    raw = subprocess.check_output(["/usr/bin/footprint", "-p", str(pid), "-f", "bytes",
                                   "--swapped", "--wired"], text=True, timeout=7,
                                  stderr=subprocess.DEVNULL)
    snapshot = dict(seconds=round(time.monotonic()-start, 6), rows=capacity["footprint_rows"](raw))
    measured = estimate(snapshot)
    check(measured["estimated_resident_bytes"] > 0, "empty process sample")
    return snapshot


def run_trial(fixtures, folder, label, spec, size, directory, key):
    mode, *cases = spec
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    env.pop("OS_PROBE_TIMING_ONLY", None)
    if mode in ("damaged", "absent"):
        entry, = directory.glob("*.prefix")
        if mode == "damaged":
            # Corrupt only the last byte of our disposable synthetic archive.
            with entry.open("r+b") as f:
                f.seek(-1, 2)
                b = f.read(1)
                f.seek(-1, 2)
                f.write(bytes([b[0] ^ 1]))
        else:
            entry.unlink()
        mode = "restored"
    disk = mode in ("save", "restored")
    if disk:
        env["OS_RESEARCH_ARCHIVE"] = str(directory)
    trace = dict(command=list(spec), power_start=power(), samples=[], attempted=0, missed=[])
    swaps = system_swaps()
    command = [str(PROBE), str(fixtures), str(size), mode, label, *cases]
    with tempfile.TemporaryFile() as stdout, (folder/(label+".stderr")).open("xb") as stderr:
        start, start_ns, wall = time.monotonic(), time.monotonic_ns(), time.time()
        with subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr) as child:
            try:
                if disk:
                    child.stdin.write(key)
                child.stdin.close()
                while child.poll() is None:
                    try:
                        child.wait(timeout=0.75)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    if time.monotonic()-start > 640 or system_swaps() > swaps:
                        raise RuntimeError("aborted on elapsed-time or swap protection")
                    trace["attempted"] += 1
                    try:
                        trace["samples"].append(observe(child.pid, start))
                    except (subprocess.SubprocessError, OSError, KeyError, ValueError, verify["helpers"]["Invalid"]):
                        # Keep a count and timestamp for every failed sample.
                        trace["missed"].append(round(time.monotonic()-start, 6))
            except BaseException:
                if child.poll() is None:
                    child.terminate()
                raise
            check(child.returncode == 0, f"{label} failed, inspect private stderr")
        end_ns, end_wall = time.monotonic_ns(), time.time()
        stdout.seek(0)
        lines = stdout.read().splitlines()
    trace.update(power_end=power(), swapouts=system_swaps()-swaps,
                 elapsed_s=(end_ns-start_ns)*1e-9, wall_s=end_wall-wall)
    trace["binary_sha256"] = file_hash(PROBE)
    trace["sampled_peak_bytes"] = max((estimate(s)["estimated_resident_bytes"] for s in trace["samples"]), default=0)
    check(len(lines) == len(cases), "missing probe output")
    rows = []
    for seq, (expected, line) in enumerate(zip(cases, lines, strict=True)):
        r = json.loads(line)
        clock, entry = r.pop("clock_ns"), r.pop("entry_ns")
        check(r["audit"] and r["sequence"] == seq and r["case"] == expected.split("/")[-1] and
              r["size"] == size and r["run"] == f"{label}-{seq}", "unexpected request")
        check(start_ns <= entry <= clock <= end_ns and clock + r["total_s"]*1e9 <= end_ns, "clock mismatch")
        r["request_from_spawn_s"] = (clock-start_ns)*1e-9
        r["entry_from_spawn_s"] = (entry-start_ns)*1e-9
        r["spawn_visible_s"] = r["request_from_spawn_s"] + r["visible_s"] if seq == 0 and r["visible_s"] is not None else None
        if spec[0] in ("damaged", "absent"):
            check(r["route"] == "fallback" and r["reused"] == 0, "corrupt or absent state reused")
        if spec[0] == "restored" and r["case"] != "changed_width":
            check(r["route"] == "restored" and r["reused"] == r["restored_tokens"] > 0, "restore missed")
        if r["cancelled"]:
            check(r.get("preserved"), "branch changed on cancellation")
        if r["case"] == "foreign_scope" and mode == "shared":
            check(r.get("wrong_scope_rejected"), "scope mismatch accepted")
        rows.append(r)
    (folder/(label+".trace.json")).write_text(json.dumps(trace, sort_keys=True, indent=2)+"\n")
    with (folder/"results.jsonl").open("ab") as out:
        for row in rows:
            out.write(json.dumps(row, sort_keys=True, separators=(",",":")).encode()+b"\n")
            print(label, row["case"], row["route"], row.get("reused"), row.get("ttft_s"),
                  row.get("visible_s"), row.get("cache_sha256", "")[:10], flush=True)
    check(trace["swapouts"] == 0, "swap activity")
    check(abs(trace["wall_s"]-trace["elapsed_s"]) < .1, "clock interruption")
    print("peak GiB", round(trace["sampled_peak_bytes"]/2**30, 3), "misses", len(trace["missed"]), flush=True)


def campaign(fixtures, folder, size, phase):
    check(os.environ.get("OS_CORE_QUEUE") == "1", "use the shared inference lock")
    check(shutil.disk_usage(ROOT).free > 10 * 2**30, "low storage")
    check(PROBE.is_file() and not folder.exists(), "missing probe or duplicate output")
    matrix = SEQUENCES[phase]
    plan = fixtures/"manifest.json"
    check(file_hash(plan) == verify["MANIFEST_PIN"], "manifest drift")
    manifest = json.loads(plan.read_bytes())
    model = Path(os.environ["OSCILLA_MODEL_DIR"])
    check(all(file_hash(model/name) == pin for name,pin in manifest["profile_sha256"].items()), "model drift")
    version = dict(platform=platform(), binary_sha256=file_hash(PROBE), phase=phase, size=size, schedule=matrix,
                   driver_sha256=file_hash(Path(__file__)), manifest_sha256=file_hash(plan),
                   model=manifest["profile_sha256"], cache_policy="warm files, new process for each command")
    folder.mkdir(mode=0o700, parents=True)
    (folder/"plan.json").write_text(json.dumps(version, indent=2, sort_keys=True)+"\n")
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        key = secrets.token_bytes(32)
        for index, spec in enumerate(matrix):
            check(version["binary_sha256"] == file_hash(PROBE), "binary changed")
            label = f"{folder.name}-{index:02}"
            run_trial(fixtures, folder, label, spec, size, Path(temp)/"scratch", key)


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("fixtures", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("size", type=int, choices=(8192,32704))
    ap.add_argument("phase", choices=sorted(SEQUENCES))
    args = ap.parse_args()
    os.umask(0o077)
    campaign(args.fixtures.resolve(), args.folder.resolve(), args.size, args.phase)
