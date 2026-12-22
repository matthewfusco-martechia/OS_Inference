"""Compare fresh Qwen3 processes with independent requests sharing an unchanged prefix.

Use under the same Mac inference lock as long_context.py. Each prompt is scored
against its own records. The shared session gets no earlier answers in its inputs.
"""
import argparse
import json
import os
from pathlib import Path
import runpy
import signal
import tempfile
import time

bench = runpy.run_path(str(Path(__file__).with_name("long_context.py")))
capacity = bench["capacity"]
compare = bench["compare"]
check = compare["check"]


def cases():
    initial = bench["records_for_seed"](0)
    codes, order = bench["records_for_seed"](4101)
    edited = initial[0][:4] + codes[4:]
    return {
        "original": initial,
        "edited": (edited, order),
        "reordered": (edited, bench["records_for_seed"](4102)[1]),
        "unrelated": bench["records_for_seed"](4103),
    }


def measure(args):
    from tokenizers import Tokenizer
    model = Path(os.environ["OSCILLA_MODEL_DIR"])
    cfg = json.loads((model / "config.json").read_text())
    check((cfg["hidden_size"], cfg["num_hidden_layers"], cfg["quantization"]["bits"],
           cfg.get("rope_scaling")) == (5120, 40, 4, bench["YARN"]), "Expected Qwen3-14B affine4 with YaRN")
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    records = cases()
    length = args.total - bench["OUTPUT"]
    samples = [bench["prompt"](tok, length, records=records[name])[0] for name in args.cases]
    ram = int(capacity["command"]("/usr/sbin/sysctl", "-n", "hw.memsize"))
    start = time.monotonic()
    first = capacity["sample"](ram, start)
    next_poll = 0.0

    def guard(pid):
        nonlocal next_poll
        if time.monotonic() < next_poll:
            return
        next_poll = time.monotonic() + 1.25
        stats = capacity["sample"](ram, start)
        traffic = (stats["swapouts_pages"] - first["swapouts_pages"]) * os.sysconf("SC_PAGE_SIZE")
        if traffic >= 2 * 2**30 or stats["seconds"] > args.max_seconds:
            os.kill(pid, signal.SIGTERM)
            raise RuntimeError("Trial exceeded its swap or time budget")

    with tempfile.TemporaryDirectory() as tmp:
        command = [args.executable, "probe"]
        for i, ids in enumerate(samples):
            path = Path(tmp) / f"{i}.json"
            path.write_text(json.dumps(ids))
            if i:
                command.append("--independent-ids")
            command.append(path)
        command.extend(["--kv-bits", "4", "--max-tokens", str(bench["OUTPUT"])])
        if args.dense_prefill:
            command.append("--dense-prefill")
        result = compare["run"](command, on_poll=guard)

    end = capacity["sample"](ram, start)
    turns = [result] + result.get("independent", [])
    check(len(turns) == len(samples), "Missing turn")
    report = dict(total=args.total, model="Qwen3-14B-4bit", rope_scaling=bench["YARN"],
                  dense_prefill=args.dense_prefill, prefill_step=2048, ram_bytes=ram,
                  swapouts_pages=end["swapouts_pages"] - first["swapouts_pages"], elapsed_s=end["seconds"],
                  turns=[])
    previous = []
    for name, ids, turn in zip(args.cases, samples, turns):
        check(turn["prompt_ids"] == ids, "Changed prompt")
        check(turn["engine"] == "oscilla-cpp-metal" and turn["kv_bits"] == 4, "Wrong backend")
        check(turn.get("dense_prefill", False) == args.dense_prefill and turn.get("prefill_step", 2048) == 2048,
              "Wrong prompt settings")
        tokens = turn["token_ids"]
        check(len(tokens) == bench["OUTPUT"], "Incomplete token sequence")
        match = next((i for i, (a, b) in enumerate(zip(previous, ids)) if a != b), min(len(ids), len(previous)))
        # Balanced prefill reserves one position for logits and only reuses whole chunks.
        groups = (length - 1 + 2047) // 2048
        width = (length - 1 + groups - 1) // groups
        expected = min(match, length - 1) // width * width
        check(turn["reused_tokens"] == expected, "Incorrect prefix reuse")
        fields = {key: turn[key] for key in ("ttft_s", "first_text_s", "decode_tps", "kv_allocated_bytes",
                                            "token_ids", "reused_tokens")}
        report["turns"].append(dict(case=name, input_tokens=length, matched_prefix=match,
                                    prompt_sha256=compare["fingerprint"](ids),
                                    tokens_sha256=compare["fingerprint"](tokens),
                                    **fields, **bench["score"](tok, tokens, records=records[name])))
        previous = ids
    return report


def compare_runs(candidate, controls):
    refs = {}
    for path in controls:
        test = json.loads(path.read_text())
        check(len(test["turns"]) == 1 and not test["dense_prefill"], "Expected fresh packed control")
        row = test["turns"][0]
        check(row["reused_tokens"] == 0, "Control reused positions")
        refs[row["prompt_sha256"]] = row
    for row in json.loads(candidate.read_text())["turns"]:
        ref = refs[row["prompt_sha256"]]
        compare["identical"](row, ref, bench["OUTPUT"])
        check(ref["answer"] == row["answer"], "Visible answer changed")
        saved = 100 * (1 - row["ttft_s"] / ref["ttft_s"])
        print(row["case"], row["reused_tokens"], f'{row["correct_positions"]}/8',
              f'{ref["ttft_s"]:.2f}s -> {row["ttft_s"]:.2f}s ({saved:.1f}% saved), 64/64 identical')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, default=compare["CLI"])
    parser.add_argument("--total", type=int, choices=(8256, 32768), default=8256)
    parser.add_argument("--cases", nargs="+", choices=tuple(cases()))
    parser.add_argument("--dense-prefill", action="store_true")
    parser.add_argument("--max-seconds", type=int, default=1300)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare-with", type=Path, nargs="+")
    args = parser.parse_args()
    if args.compare_with:
        compare_runs(args.output, args.compare_with)
    else:
        if args.output.exists() or not args.cases or args.max_seconds <= 0:
            parser.error("Supply cases, a positive timeout and a new output path")
        os.environ["HF_HUB_OFFLINE"] = "1"
        result = measure(args)
        with args.output.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        for row in result["turns"]:
            print(row["case"], row["reused_tokens"], round(row["ttft_s"], 3), row["correct_positions"])
