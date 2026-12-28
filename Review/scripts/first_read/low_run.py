"""Measure one fresh low-precision experiment prompt using an isolated, pinned build under the host's queue lock.

The M4 starts in the staged fallback directory. The M5 starts in pbench.
This file runs unchanged on both hosts. Private traces stay on the host.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import time


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def wait_cloud_idle():
    # Prime the counter after the previous job and require two low readings.
    quiet = 0
    for _ in range(40):
        raw = subprocess.check_output(["/usr/sbin/ioreg", "-r", "-c", "IOAccelerator", "-d", "1"])
        usage = re.findall(rb'"Device Utilization %"=(\d+)', raw)
        check(usage, "no device readings")
        quiet = quiet + 1 if max(map(int, usage)) <= 15 else 0
        if quiet == 2:
            return
        time.sleep(3)
    raise RuntimeError("GPU did not become idle")


def run(host, root, name, spec):
    cloud = host == "m4"
    check(host in ("m4", "m5"), "unknown device")
    cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    check(cpu == ("Apple M4" if cloud else "Apple M5 Pro"), "wrong device")
    check(os.environ.get("OS_CORE_QUEUE") == "1", "use the serial benchmark queue")
    check(not any(k.startswith(("OS_FF_", "OS_TILES", "OS_M5_", "OS_PREFILL_", "OS_DAY_",
                                "OS_DECODE_", "OS_LAYER_", "OS_MPS_", "MTL_", "MLX_", "DYLD_",
                                "VECLIB_")) for k in os.environ), "inherited tuning")
    task, arm, size = name.split("-")
    n = int(size)
    check(arm in ("original", "reference", "core") and n in (8192,32704), "invalid job")
    check(task in ("dictionary", "logbook", "audit"), "invalid document")
    audit = task == "audit"
    if audit:
        check(arm != "reference", "unexpected cache control")
        task = "dictionary"
    seed = 523617013 + n + 193 * int(task == "logbook")
    grouped = cloud and arm != "original"
    exe = Path(spec["build"]) / "oscilla"
    check(exe.is_file() and not exe.is_symlink() and digest(exe) == spec["binary"], "wrong executable")
    check(all(digest(exe.parent / k) == v for k,v in spec["headers"].items()), "different kernels")
    root.mkdir(exist_ok=True, parents=True)
    path = root / (name + ".json")
    report = root / (name + "-report.json")
    log = path.with_suffix(".stderr")
    check(not any(p.exists() for p in (path, path.with_suffix(".partial"), report, log)), "job exists")
    if cloud:
        sys.path.insert(0, str(Path("../qwen/vendor").resolve()))
    script = Path("scripts/long_context.py" if cloud else "fastfreshg2/scripts/long_context.py")
    ctx = runpy.run_path(str(script))
    ctx["compare"]["native"].__globals__["CLI"] = exe.resolve()
    profile = Path(os.environ["OSCILLA_MODEL_DIR"]).resolve()
    os.environ.update(spec["settings"], OS_DECODE_TRIAL="standard", OS_PREFILL_TRIAL="off")
    if cloud:
        wait_cloud_idle()
    saved = os.dup(2)
    try:
        with log.open("xb") as f:
            os.dup2(f.fileno(), 2)
            ctx["benchmark"](profile, "oscilla-q4", n+64, path, max_seconds=795 if cloud else 380,
                             max_swapout_gib=.25, seed=seed, document=task, grouped_prefill=grouped)
    finally:
        os.dup2(saved, 2)
        os.close(saved)
    ended = time.time()
    messages = log.read_text()
    state = re.findall(r"^state (\d+) (\d+) ([0-9a-f]{64})$", messages, re.M)
    check(len(state) == int(audit), "wrong cache digest count")
    markers = [s.split() for s in messages.splitlines() if s.startswith("M5")]
    check(len(markers) == int(not cloud and arm != "original"), "wrong dispatch")
    a = json.loads(path.read_bytes())
    check(a["completed"] and len(a["token_ids"]) == 64 and a["cache_bits"] == 4 and
          a["reused_tokens"] == a["swapouts_pages"] == 0 and a["rope_scaling"] == ctx["YARN"]
          and a["grouped_prefill"] == grouped and a["input_tokens"] == n, "invalid execution")
    keys = ("prompt_sha256", "ttft_s", "decode_tps", "token_ids", "tokens_sha256",
            "correct_positions", "exact_answer", "cache_allocated_bytes", "cache_bits",
            "swapouts_pages", "reused_tokens", "ram_bytes", "seed", "before", "completed",
            "created_unix", "split_projections", "overlapped_attention", "grouped_prefill",
            "prefill_step", "rope_scaling", "peak_rss_bytes", "first_text_s")
    row = {k:a[k] for k in keys}
    if audit:
        check(int(state[0][0]) == n and int(state[0][1]) == n*46080, "wrong cache size")
        row.update(active_bytes=n*46080, cache_sha256=state[0][2])
    row.update(n=n, arm=arm, document=task, binary_sha256=digest(exe), active_count=64,
               settings=spec["settings"], headers=spec["headers"], ended_unix=ended,
               marker=markers[0] if markers else [],
               peak_gib=a["peak_estimate"]["estimated_resident_bytes"]/2**30)
    check(row["binary_sha256"] == spec["binary"] and all(digest(exe.parent / k) == v
          for k,v in spec["headers"].items()), "executable or kernel changed")
    for other in ("original", "reference", "core"):
        prev = root / (name.replace("-"+arm+"-", "-"+other+"-") + "-report.json")
        if prev.exists():
            prior = json.loads(prev.read_bytes())
            check(row["prompt_sha256"] == prior["prompt_sha256"], "different prompt")
            if row["token_ids"] != prior["token_ids"]:
                print("PREDICTION DIVERGENCE", other)
            if audit and row["cache_sha256"] != prior["cache_sha256"]:
                print("CACHE DIVERGENCE", other)
    with report.open("x") as f:
        json.dump(row, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    print(name, round(a["ttft_s"],3), round(row["peak_gib"],3), row["tokens_sha256"][:10],
          row.get("cache_sha256", "")[:10])


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]), sys.argv[3], json.loads(sys.argv[4]))
