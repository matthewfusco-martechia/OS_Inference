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


def run(command):
    check(shutil.disk_usage(ROOT).free >= 3 * 2**30, "Too little storage for a comparison")
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        while True:
            try:
                data, _ = proc.communicate(timeout=2)
                break
            except subprocess.TimeoutExpired:
                if shutil.disk_usage(ROOT).free < 3 * 2**30:
                    proc.terminate()
                    raise RuntimeError("Stopped benchmark to preserve storage for swap")
        check(proc.returncode == 0, f"{Path(command[0]).name} failed (exit {proc.returncode})")
    return json.loads(data)


def mlx(path, count, limit):
    result = run([BENCH, "--model-dir", os.environ["OSCILLA_MODEL_DIR"], "--api", "iterator",
                  "--prompt-ids-file", path, "--prompt-len", str(count), "--gen-len", str(limit),
                  "--prefill-step", "2048"])
    check(result["mlx_swift_lm_commit"] == PIN, "Unexpected MLX revision")
    return result


def native(path, limit, *options):
    result = run([CLI, "probe", path, "--max-tokens", str(limit), *options])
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


def pair_summary(a, b, count, limit, timing):
    identical(a, b, limit)
    record = {"identical": limit, "tokens_sha256": fingerprint(a["token_ids"])}
    if count >= 16384:
        # The benchmark keeps generating through EOS for token equality.
        # Only the actual answer before EOS counts toward retrieval.
        answer = b["text"].splitlines()[0] if b["text"] else ""
        record["recall"] = re.findall("[a-z]+", answer.lower()) == EXPECTED
    if timing:
        for label, raw in [("mlx", a), ("oscilla", b)]:
            record[label] = {key: raw[key] for key in ("ttft_s", "decode_tps", "phys_footprint_peak_bytes")}
            check(all(value and value > 0 for value in record[label].values()), "Incomplete measurement")
    return record


def summarize(rows):
    values = {}
    for arm in ("mlx", "oscilla"):
        values[arm] = {k: median(row[arm][k] for row in rows) for k in ("ttft_s", "decode_tps")}
        values[arm]["peak_bytes"] = max(row[arm]["phys_footprint_peak_bytes"] for row in rows)
    values["speed_ratio"] = values["oscilla"]["decode_tps"] / values["mlx"]["decode_tps"]
    values["footprint_ratio"] = values["oscilla"]["peak_bytes"] / values["mlx"]["peak_bytes"]
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--quick", action="store_true")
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
                  mlx_revision=PIN, measured=args.measure, created_unix=int(time.time()), passed=False,
                  memory_definition="peak process physical footprint, excludes clean mapped weights",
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
                a = mlx(path, count, limit)
                report["running"] = name + " Oscilla"
                save()
                b = native(path, limit)
                row = pair_summary(a, b, count, limit, args.measure)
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
