#!/usr/bin/env python3
"""Mac comparison, using the same input ids, local weights and 2048-token prefill in both arms.

Run under the inference lock. Correctness mode suppresses timing. Only use --measure
on an otherwise idle Mac. The reduced mode is called from scripts/check.sh.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "Apps/BaselineBench/.build/xcode/Build/Products/Release/BaselineBench"
CLI = ROOT / "oscilla"
FIXTURES = ROOT / "tests/fixtures"
FOLLOW = "What was at Central? Reply with only the cargo name."
EXPECTED = ["cobalt", "amber", "jade"]
PIN = "f7184693987515412daf57f0fc2f4e2066a57524"


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(command, *, on_poll=None):
    check(shutil.disk_usage(ROOT).free >= 3 * 2**30, "Too little storage for a comparison")
    # wait4 reports the child's lifetime high-water mark (bytes on Darwin).
    # Capture stdout in a file so a long prompt cannot block on a full pipe.
    # RUSAGE_CHILDREN would carry an earlier engine's peak into later trials.
    with tempfile.TemporaryFile() as output, subprocess.Popen(command, stdout=output) as proc:
        while True:
            pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
            if pid:
                proc.returncode = os.waitstatus_to_exitcode(status)
                break
            if shutil.disk_usage(ROOT).free < 3 * 2**30:
                proc.terminate()
                raise RuntimeError("Stopped benchmark to preserve storage for swap")
            if on_poll is not None:
                on_poll(proc.pid)
            time.sleep(0.2)
        check(proc.returncode == 0, f"{Path(command[0]).name} failed (exit {proc.returncode})")
        output.seek(0)
        result = json.load(output)
    if sys.platform == "darwin":
        result["peak_rss_bytes"] = usage.ru_maxrss
    return result


def mlx(path, count, limit, *, on_poll=None):
    result = run([BENCH, "--model-dir", os.environ["OSCILLA_MODEL_DIR"], "--api", "iterator",
                  "--prompt-ids-file", path, "--prompt-len", str(count), "--gen-len", str(limit),
                  "--prefill-step", "2048"], on_poll=on_poll)
    check(result["mlx_swift_lm_commit"] == PIN, "Unexpected MLX revision")
    return result


def native(path, limit, *options, on_poll=None):
    result = run([CLI, "probe", path, "--max-tokens", str(limit), *options], on_poll=on_poll)
    check(result["engine"] == "oscilla-cpp-metal", "Wrong generation backend")
    check(result["prompt_ids"] == json.loads(path.read_text()), "Changed prompt")
    return result


def identical(a, b, length):
    x, y = a["token_ids"], b["token_ids"]
    if len(x) != length or len(y) != length or x != y:
        i = next((i for i, pair in enumerate(zip(x, y)) if pair[0] != pair[1]), min(len(x), len(y)))
        raise RuntimeError(f"Expected {length} identical tokens, saw {len(x)} and {len(y)}, mismatch at {i}")


def check_stream():
    with subprocess.Popen([CLI, "ask", "List the integers 1 through 50 in order.", "--max-tokens", "32"],
                          stdout=subprocess.PIPE, bufsize=0) as proc:
        first = proc.stdout.read(1)
        streamed = proc.poll() is None
        rest, _ = proc.communicate()
        check(proc.returncode == 0 and first and rest.strip() and streamed, "No incremental text from ask")
        (first + rest).decode("utf-8", errors="strict")


def follow_up(path, quick, timing):
    n = len(json.loads(path.read_text()))
    text = "Which programming language was requested? One word." if quick else FOLLOW
    turn = native(path, 24 if quick else 64, "--stop-at-eos", "--follow-up", text)
    warm = turn["follow_up"]
    check(warm["reused_tokens"] >= n and warm["prompt_ids"][:n] == turn["prompt_ids"],
          "Follow-up lost the previous prompt")
    check(warm["text"].strip() and warm["token_ids"], "Empty follow-up")
    with tempfile.TemporaryDirectory() as folder:
        full = Path(folder) / "conversation.json"
        full.write_text(json.dumps(warm["prompt_ids"]))
        fresh = native(full, 24 if quick else 64, "--stop-at-eos")
    check(fresh["reused_tokens"] == 0, "Fresh run reused cache")
    identical(fresh, warm, len(warm["token_ids"]))
    report = dict(reused=warm["reused_tokens"], identical=len(warm["token_ids"]))
    if not quick:
        report["recall"] = re.findall("[a-z]+", warm["text"].lower()) == ["amber"]
    if timing:
        report["first_text_s"] = warm["first_text_s"]
        report["latency_pass"] = 0 < warm["first_text_s"] < 0.300
    return report


def fingerprint(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def pair_summary(a, b, count, limit, timing, memory_only=False):
    identical(a, b, limit)
    record = {"identical": limit, "tokens_sha256": fingerprint(a["token_ids"])}
    if count >= 16384:
        # The benchmark keeps generating through EOS for token equality.
        # Only the actual answer before EOS counts toward retrieval.
        answer = b["text"].splitlines()[0] if b["text"] else ""
        record["recall"] = re.findall("[a-z]+", answer.lower()) == EXPECTED
    if timing or memory_only:
        fields = ["phys_footprint_peak_bytes"]
        if timing:
            fields.extend(["ttft_s", "decode_tps"])
        for label, raw in [("mlx", a), ("oscilla", b)]:
            record[label] = {key: raw[key] for key in fields}
            if "peak_rss_bytes" in raw:
                record[label]["peak_rss_bytes"] = raw["peak_rss_bytes"]
            check(all(value and value > 0 for value in record[label].values()), "Incomplete measurement")
    return record


def summarize(rows):
    values = {}
    for arm in ("mlx", "oscilla"):
        values[arm] = {k: median(row[arm][k] for row in rows) for k in ("ttft_s", "decode_tps")}
        values[arm]["peak_bytes"] = max(row[arm]["phys_footprint_peak_bytes"] for row in rows)
        if all("peak_rss_bytes" in row[arm] for row in rows):
            values[arm]["peak_rss_bytes"] = max(row[arm]["peak_rss_bytes"] for row in rows)
    values["speed_ratio"] = values["oscilla"]["decode_tps"] / values["mlx"]["decode_tps"]
    values["footprint_ratio"] = values["oscilla"]["peak_bytes"] / values["mlx"]["peak_bytes"]
    return values


def pre_run_load():
    """Record aggregate load between processes. Never profile during token generation."""
    if sys.platform != "darwin":
        return {}
    try:
        lines = subprocess.check_output(["/usr/sbin/iostat", "-w", "1", "-c", "3"],
                                        text=True, timeout=10).splitlines()
        idle = [int(line.split()[-4]) for line in lines[-2:]]
        info = subprocess.check_output(["/usr/sbin/ioreg", "-r", "-c", "IOAccelerator", "-d", "1"],
                                       text=True, errors="ignore", timeout=10)
        gpu = [int(x) for x in re.findall(r'"Device Utilization %"=(\d+)', info)]
        return {"cpu_idle_pct": idle, "gpu_busy_pct": max(gpu, default=None)}
    except (IndexError, OSError, ValueError, subprocess.SubprocessError):
        return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--quick", action="store_true")
    modes.add_argument("--memory-only", action="store_true", help="single correctness pass with memory counters and no timing")
    modes.add_argument("--measure", action="store_true", help="five pairs per workload on an idle Mac")
    parser.add_argument("--regression", action="store_true", help="check the 4B model with --quick")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    model = Path(os.environ["OSCILLA_MODEL_DIR"])
    cfg = json.loads((model / "config.json").read_text())
    dimensions = cfg["hidden_size"], cfg["num_hidden_layers"]
    if args.regression:
        check(args.quick, "Use --quick for the 4B regression")
        check(dimensions == (2560, 36), "4B regression model required")
    else:
        check(dimensions == (5120, 40), "14B model required")
    report = dict(model_type=cfg["model_type"], hidden=cfg["hidden_size"], layers=cfg["num_hidden_layers"],
                  mlx_revision=PIN, measured=args.measure, memory_only=args.memory_only,
                  created_unix=int(time.time()), passed=False,
                  memory_definition="peak process physical footprint, excludes clean mapped weights",
                  rss_definition="maximum resident set reported by wait4 for this process in bytes on macOS",
                  cases={})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    try:
        check_stream()
        report["streaming"] = True
        cases = [("coding_prompt", 42, 128 if args.quick else 450)]
        if not args.quick:
            cases += [("context_16k", 16384, 64), ("context_32k", 32768, 64)]
        failures = []
        for name, count, limit in cases:
            path = FIXTURES / (name + ".qwen3.ids.json")
            ids = json.loads(path.read_text())
            check(len(ids) == count, f"{name} length changed")
            case = report["cases"][name] = dict(prompt_tokens=count, prompt_sha256=fingerprint(ids), pairs=[])
            for i in range(5 if args.measure else 1):
                print(f"{name} pair {i+1}", flush=True)
                report["running"] = name + " MLX"
                save()
                if args.measure:
                    before = {"mlx": pre_run_load()}
                a = mlx(path, count, limit)
                report["running"] = name + " Oscilla"
                save()
                if args.measure:
                    before["oscilla"] = pre_run_load()
                b = native(path, limit)
                row = pair_summary(a, b, count, limit, args.measure, args.memory_only)
                if args.measure:
                    row["before"] = before
                case["pairs"].append(row)
                if row.get("recall") is False:
                    failures.append(name + " retrieval")
                save()
            if args.measure:
                case["summary"] = summary = summarize(case["pairs"])
                if count < 32768 and summary["speed_ratio"] < 0.97:
                    failures.append(name + " speed")
                if count == 16384 and summary["footprint_ratio"] > 0.5:
                    failures.append(name + " footprint")
        report["running"] = "follow-up"
        save()
        path = FIXTURES / (cases[0 if args.quick else 1][0] + ".qwen3.ids.json")
        report["follow_up"] = warm = follow_up(path, args.quick, args.measure)
        if warm.get("latency_pass") is False:
            failures.append("follow-up latency")
        if warm.get("recall") is False:
            failures.append("follow-up answer")
        report.pop("running")
        check(not failures, "Failed: " + ", ".join(failures))
        report["passed"] = True
        print("Matched greedy outputs, streamed text and reused the conversation.")
    except Exception as exc:
        report["error"] = str(exc).replace(str(model), "<model>").replace(str(Path.home()), "~")
        raise
    finally:
        save()


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, OSError, RuntimeError) as exc:
        sys.exit(str(exc))
