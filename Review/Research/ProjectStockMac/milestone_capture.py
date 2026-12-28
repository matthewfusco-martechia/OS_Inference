"""Optional sidecar for the unmodified Mac compare.py --measure command.

Run under the inference lock. Only the pinned synthetic workloads are accepted.
The runner retains its own prompts, child launch, wait4, timing and pass criteria.
"""
from argparse import ArgumentParser
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
DRIVER = ROOT/"scripts/compare.py"
DRIVER_PIN = "dbb6a2e72cdf40174600d372c1b3785efcde3228e586e655cd2d212b280a9e59"
FIXTURES = {
    "coding_prompt": (42, 450, "771244ad483670e3198f5e62c72a49f2f5c36ed9a8f700b806fa438199c93b5e"),
    "context_16k": (16384, 64, "d86d78e69fdef49968691034e39c1b0c3f1231d1e8dba0f060b4b368b905c21e"),
    "context_32k": (32768, 64, "1f80674b8561a88e0fec6233cb0c3becc0dad50d7b74601eb6b3e1f00a3d3e45"),
}
MODEL = {
    "config.json": "a54ec18ffe24f3c909e9556471dc156ed9b3b61b872008831c7cba9d4768b4a5",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
    "model.safetensors.index.json": "eb522fa2269e4a958bf625765bccde4a0677895a09eed23cdd8d1760dfc0259c",
    "model-00001-of-00002.safetensors": "5795efcfc7c96fd273e600562e8b111bfcc427415de9001d0a07e70cd99cff19",
    "model-00002-of-00002.safetensors": "7f09c2842d95dff6e0d3ab6328038ba25ab57f515732709a3f1f3951f317f268",
}
ORDER = [("stream", 0, "oscilla")] + [
    (case, i, arm) for case in FIXTURES for i in range(1, 6) for arm in ("mlx", "oscilla")
] + [("follow_up", 0, "oscilla"), ("fresh_full", 0, "oscilla")]
COMMON = "token_ids ttft_s decode_tps prefill_step phys_footprint_peak_bytes peak_rss_bytes".split()
MLX = ("api runtime stream loop cache_eval prefill_chunking sampler eos_ignored warm_requests wired_limit_bytes "
       "mlx_swift_lm_commit mlx_swift_version mlx_swift_revision prompt_len gen_len token_times_ms").split()
NATIVE = "engine prefill kv_bits kv_allocated_bytes reused_tokens first_text_s".split()
EXPERIMENTAL = frozenset(("dense_prefill", "split_prefill", "grouped_prefill",
                          "split_projections", "overlapped_attention", "prefill_step"))


def fingerprint(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        while b := f.read(4 << 20):
            h.update(b)
    return h.hexdigest()


def command(*args):
    try:
        return subprocess.check_output(args, stderr=subprocess.DEVNULL, text=True, timeout=6).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def boundary():
    power = re.search(r"'(AC Power|Battery Power)'", command("/usr/bin/pmset", "-g", "batt"))
    swaps = re.search(r"^Swapouts:\s+(\d+)", command("/usr/bin/vm_stat"), re.M)
    return dict(power=power[1] if power else None, swapouts_pages=int(swaps[1]) if swaps else None,
                unix_ns=time.time_ns(), monotonic_ns=time.monotonic_ns())


def select(result, mlx, full=False):
    """Only allow synthetic IDs, typed engine counters and digests into the sidecar."""
    if not mlx and EXPERIMENTAL.intersection(result):
        raise ValueError("expected the standard native command output")
    keys = COMMON + (MLX if mlx else NATIVE)
    row = {k: result[k] for k in keys if k in result}
    if "token_ids" in row:
        row["tokens_sha256"] = fingerprint(row["token_ids"])
    if not mlx:
        ids = result["prompt_ids"]
        row.update(prompt_tokens=len(ids), prompt_sha256=fingerprint(ids),
                   text_sha256=sha256(result["text"].encode()).hexdigest())
        if full:
            row["continuation_ids"] = ids[16384:]
        if "follow_up" in result:
            row["warm"] = select(result["follow_up"], False, True)
    return row


def input_record(args, driver, arm):
    mlx = arm == "mlx"
    if args[0] != (driver.BENCH if mlx else driver.CLI):
        raise ValueError("unexpected benchmark command")
    path = Path(args[args.index("--prompt-ids-file")+1] if mlx else args[2])
    ids = json.loads(path.read_bytes())
    return dict(input_tokens=len(ids), input_sha256=fingerprint(ids),
                limit=int(args[args.index("--gen-len" if mlx else "--max-tokens")+1]),
                stop_at_eos="--stop-at-eos" in args)


def observed_main(driver, output, write):
    original_run, stream, load = driver.run, driver.check_stream, driver.pre_run_load
    argv, sequence, before = sys.argv, 0, None

    def observed_load():
        nonlocal before
        before = load()
        return before

    def record(operation, args=None):
        nonlocal sequence, before
        case, pair, arm = ORDER[sequence]
        item = dict(type="process", index=sequence, case=case, pair=pair, arm=arm,
                    before=before, completed=False)
        before = None
        if args is not None:
            item.update(input_record(args, driver, arm))
        item["start"] = boundary()
        try:
            result = operation()
            item["end"] = boundary()
            if args is not None:
                item["result"] = select(result, arm == "mlx", case == "fresh_full")
                if arm == "mlx":
                    item["requested_source"] = result.get("prompt_source") == str(args[args.index("--prompt-ids-file")+1])
            item["completed"] = True
            return result
        finally:
            if "end" not in item:
                item["end"] = boundary()
            write(item)
            sequence += 1

    # Only observe the boundaries around complete child invocations. Sampling
    # during generation and post-processing of the original objects are avoided.
    driver.pre_run_load = observed_load
    driver.check_stream = lambda: record(stream)
    driver.run = lambda args, **kw: record(lambda: original_run(args, **kw), args)
    try:
        sys.argv = [str(DRIVER), "--measure", "--output", str(output)]
        driver.main()
    finally:
        sys.argv = argv
        driver.run, driver.check_stream, driver.pre_run_load = original_run, stream, load


def capture(output, raw):
    if sys.platform != "darwin" or digest(DRIVER) != DRIVER_PIN:
        raise ValueError("expected the approved Mac comparison")
    if output.exists() or output.is_symlink() or output.resolve() == raw.resolve():
        raise ValueError("choose two distinct new output files")
    spec = importlib.util.spec_from_file_location("stock_compare", DRIVER)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    model = Path(os.environ["OSCILLA_MODEL_DIR"])
    inputs = {}
    for name, (length, limit, pin) in FIXTURES.items():
        ids = json.loads((driver.FIXTURES/(name+".qwen3.ids.json")).read_bytes())
        if len(ids) != length or fingerprint(ids) != pin:
            raise ValueError("changed fixture " + name)
        inputs[name] = pin
    executables = dict(launcher=driver.CLI, mlx=driver.BENCH, oscilla=driver.BENCH.parent/"oscilla")
    hashes = lambda: {k: digest(path) for k, path in executables.items()}
    stamps = lambda: {k: (p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ino)
                      for k in MODEL for p in [model/k]}
    initial = stamps()
    # Before any trial, read immutable assets once. This may warm the file cache.
    if {name: digest(model/name) for name in MODEL} != MODEL:
        raise ValueError("expected the original aligned 14B checkpoint")
    binaries = hashes()
    raw.parent.mkdir(parents=True, exist_ok=True)
    with raw.open("xb") as stream:
        def write(event):
            stream.write((json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode())
            stream.flush()

        write(dict(type="capture", schema=1, compare_sha256=DRIVER_PIN, wrapper_sha256=digest(Path(__file__)),
                   fixtures=inputs, profile=MODEL, executables=binaries,
                   cpu=command("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"),
                   ram_bytes=int(command("/usr/sbin/sysctl", "-n", "hw.memsize")),
                   macos=command("/usr/bin/sw_vers", "-productVersion")))
        normal_return = False
        try:
            observed_main(driver, output, write)
            normal_return = True
        finally:
            write(dict(type="end", normal_return=normal_return, assets_stable=stamps()==initial and hashes()==binaries,
                       report_sha256=digest(output) if output.is_file() else None))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--raw", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        capture(args.output, args.raw)
    except (OSError, RuntimeError, ValueError, KeyError, IndexError) as exc:
        sys.exit("Capture failed. Inspect the stock report and any completed sidecar rows. " + type(exc).__name__)
