"""Matched Qwen3-14B diagnostic. Use the Mac inference lock and tokenizers 0.22.2."""
import argparse
import json
import os
from pathlib import Path
import random
import re
import runpy
import signal
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
capacity = runpy.run_path(str(HERE / "context_capacity.py"))
compare = capacity["compare"]
estimate = runpy.run_path(str(HERE / "resident_memory.py"))["estimate"]
YARN = dict(rope_type="yarn", factor=4.0, original_max_position_embeddings=32768)
NAMES = ("Alder", "Birch", "Cedar", "Elm", "Hazel", "Maple", "Oak", "Pine")
CODES = ("348129", "760285", "591047", "632914", "175308", "847261", "429583", "986472")
ORDER = (4, 1, 6, 0, 7, 2, 5, 3)
OUTPUT = 64


def profile(source, dest):
    """Share the original shards and tokenizer. Only the new config changes."""
    cfg = json.loads((source / "config.json").read_text())
    if (cfg["model_type"], cfg["hidden_size"], cfg["num_hidden_layers"],
        cfg["quantization"]["bits"], cfg.get("rope_scaling")) != ("qwen3", 5120, 40, 4, None):
        raise ValueError("Expected the unscaled Qwen3-14B 4-bit directory")
    cfg.update(max_position_embeddings=131072, rope_scaling=YARN)
    dest.mkdir(exist_ok=False)
    for f in source.iterdir():
        if f.is_file() and f.name != "config.json" and not f.name.startswith("."):
            (dest / f.name).symlink_to(os.path.relpath(f.resolve(), dest.resolve()))
    (dest / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")


def records_for_seed(seed):
    """Seed zero preserves the original inputs. Other seeds change the codes and request order."""
    if seed == 0:
        return CODES, ORDER
    rng = random.Random(seed)
    return tuple(map(str, rng.sample(range(100000, 1000000), 8))), tuple(rng.sample(range(8), 8))


def prompt(tokenizer, length, seed=0, *, records=None, document="dictionary"):
    codes, order = records_for_seed(seed) if records is None else records

    def ids(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    intro = ids("<|im_start|>user\nThere are eight station records among dictionary entries. "
                "Remember each station's six-digit code. Ignore the dictionary entries.\n")
    if document == "logbook":
        intro = ids("<|im_start|>user\nFind the eight station records in this maintenance log. "
                    "Remember each station's six-digit code. Ignore all other numbers.\n")
    records = [ids(f"\n[Station {name}] code = {code}\n") for name, code in zip(NAMES, codes)]
    question = ids("\nList the six-digit codes in this exact station order: "
                   + ", ".join(NAMES[i] for i in order)
                   + ". Reply with only the eight numbers separated by spaces."
                   "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    room = length - len(intro) - len(question) - sum(map(len, records))
    if document == "dictionary":
        words = [w for w in Path("/usr/share/dict/web2").read_text().splitlines()
                 if w.isascii() and w.isalpha() and w.islower() and 5 <= len(w) <= 12]
        filler = ids("\n".join(words[:max(15000, length // 2)]))
    elif document == "logbook":
        rng = random.Random(seed + 7300)
        actions = ("inspected", "replaced", "checked", "repaired", "tested", "cleaned")
        parts = ("valve", "inlet", "battery", "motor", "switch", "gauge", "lock", "fan")
        notes = ("No further work required.", "Review next month.", "Awaiting a spare.",
                 "A second technician confirmed the result.", "Documented in the shift report.")
        filler = ids("\n".join(
            f"Ticket {rng.randrange(100000, 1000000)}. Team {i % 17} {rng.choice(actions)} "
            f"the {rng.choice(parts)} in bay {rng.randrange(40)}. {rng.choice(notes)}"
            for i in range(length // 14 + 1)))
    else:
        raise ValueError("Unknown document type")
    if room < 0 or room > len(filler):
        raise ValueError("Prompt length is outside the generator range")
    tokens, positions, prev = list(intro), [], 0
    for record, pct in zip(records, (3, 16, 30, 43, 57, 70, 84, 97)):
        cut = room * pct // 100
        tokens.extend(filler[prev:cut])
        positions.append(len(tokens))
        tokens.extend(record)
        prev = cut
    tokens.extend(filler[prev:room])
    tokens.extend(question)
    if len(tokens) != length:
        raise ValueError("Prompt length mismatch")
    return tokens, positions


def score(tokenizer, tokens, seed=0, *, records=None):
    codes, order = records_for_seed(seed) if records is None else records
    eos = next((i for i, x in enumerate(tokens) if x in (151645, 151643)), len(tokens))
    answer = tokenizer.decode(tokens[:eos], skip_special_tokens=True).strip()
    expected = [codes[i] for i in order]
    found = re.findall(r"(?<!\d)\d{6}(?!\d)", answer)
    return dict(answer=answer, answer_tokens=eos, expected=expected,
                correct_positions=sum(a == b for a, b in zip(found, expected)),
                exact_answer=answer.split() == expected)


def benchmark(model, case, total, output, *, max_swapout_gib=None, max_seconds=None, mlx_wired_gib=None,
              seed=0, split_prefill=False, document="dictionary", grouped_prefill=False):
    from tokenizers import Tokenizer
    cfg = json.loads((model / "config.json").read_text())
    if split_prefill and grouped_prefill:
        raise ValueError("Choose one experimental projection mode")
    if (split_prefill or grouped_prefill) and (case != "oscilla-q4" or cfg.get("rope_scaling") != YARN):
        raise ValueError("Split prefill requires the extended oscilla-q4 profile")
    if cfg["hidden_size"] != 5120 or cfg["num_hidden_layers"] != 40 or cfg["quantization"]["bits"] != 4:
        raise ValueError("Expected Qwen3-14B 4-bit")
    if total > cfg["max_position_embeddings"] or not 1024 <= total <= 131072:
        raise ValueError("Outside configured model context")
    if (total > 40960 and cfg.get("rope_scaling") != YARN):
        raise ValueError("Expected the 4x YaRN configuration for extended context")
    if mlx_wired_gib and case not in ("mlx", "mlx-q4"):
        raise ValueError("The optional wired limit applies to the MLX iterator only")
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    ids, positions = prompt(tok, total - OUTPUT, seed, document=document)
    stamp = compare["fingerprint"]
    ram = int(capacity["command"]("/usr/sbin/sysctl", "-n", "hw.memsize"))
    data = dict(engine=case, seed=seed, document=document, input_tokens=len(ids), output_length=OUTPUT, total=total,
                record_positions=positions, prompt_sha256=stamp(ids), model="Qwen3-14B-4bit",
                rope_scaling=cfg.get("rope_scaling"), mlx_revision=compare["PIN"],
                prefill_step=2048, ram_bytes=ram, page_bytes=os.sysconf("SC_PAGE_SIZE"),
                created_unix=int(time.time()), before=compare["pre_run_load"](),
                swap_before_mib=capacity["swap_used"](), completed=False, samples=[],
                max_swapout_gib=max_swapout_gib, max_seconds=max_seconds, mlx_wired_gib=mlx_wired_gib,
                timing="Diagnostic with simultaneous process and whole-Mac memory sampling.")
    def save():
        tmp = output.with_suffix(".partial")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(output)

    start = time.monotonic()
    data["system_before"] = capacity["sample"](ram, start)
    save()
    next_poll = 0.8

    def observe(pid):
        nonlocal next_poll
        elapsed = time.monotonic() - start
        if elapsed < next_poll:
            return
        next_poll = elapsed + 1.25
        sys = capacity["sample"](ram, start)
        traffic = (sys["swapouts_pages"] - data["system_before"]["swapouts_pages"]) * data["page_bytes"]
        stop = None
        if max_swapout_gib and traffic >= max_swapout_gib * 2**30:
            stop = "whole-Mac swap-out budget"
        elif max_seconds and elapsed >= max_seconds:
            stop = "elapsed-time budget"
        if stop:
            # on_poll runs before the child is reaped. Only signal this trial's child.
            data["stopped_by_guard"] = stop
            data["samples"].append(dict(system=sys, process=None))
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            raise RuntimeError("Diagnostic stopped at its " + stop)
        proc = None
        try:
            raw = subprocess.check_output(["/usr/bin/footprint", "-p", str(pid), "-f", "bytes",
                                           "--swapped", "--wired"], text=True, timeout=7,
                                          stderr=subprocess.DEVNULL)
            rows = capacity["footprint_rows"](raw)
            if "TOTAL" in rows:
                # Near process exit footprint can return inconsistent counters.
                # Publish only complete samples so one failure cannot lose the trial.
                candidate = dict(seconds=sys["seconds"], rows=rows)
                candidate["estimate"] = estimate(candidate)
                proc = candidate
        except (subprocess.SubprocessError, OSError, ValueError, KeyError):
            pass
        if proc is None:
            data["missed_process_samples"] = data.get("missed_process_samples", 0) + 1
        data["samples"].append(dict(system=sys, process=proc))
        if len(data["samples"]) % 20 == 0:
            save()

    try:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ids.json"
            path.write_text(json.dumps(ids))
            if case == "mlx" and mlx_wired_gib:
                requested = mlx_wired_gib * 2**30
                raw = compare["run"]([compare["BENCH"], "--model-dir", str(model), "--api", "iterator",
                        "--prompt-ids-file", path, "--prompt-len", str(len(ids)), "--gen-len", str(OUTPUT),
                        "--prefill-step", "2048", "--wired", str(requested)], on_poll=observe)
                compare["check"](raw["mlx_swift_lm_commit"] == compare["PIN"], "Unexpected MLX version")
                compare["check"](raw["wired_limit_bytes"] == requested, "Unconfirmed MLX wired request")
            elif case == "mlx":
                raw = compare["mlx"](path, len(ids), OUTPUT, on_poll=observe)
            elif case == "mlx-q4":
                wired = ["--wired", str(mlx_wired_gib * 2**30)] if mlx_wired_gib else []
                raw = compare["run"]([compare["BENCH"], "--model-dir", str(model), "--api", "iterator",
                        "--prompt-ids-file", path, "--prompt-len", str(len(ids)), "--gen-len", str(OUTPUT),
                        "--prefill-step", "2048", "--kv-scheme", "affine4", *wired], on_poll=observe)
                compare["check"](raw["mlx_swift_lm_commit"] == compare["PIN"], "Unexpected MLX version")
                if mlx_wired_gib:
                    compare["check"](raw["wired_limit_bytes"] == mlx_wired_gib * 2**30, "Unconfirmed MLX wired request")
                data["cache"] = raw["kv_cache_end"]
                compare["check"](data["cache"]["classes"] == {"QuantizedKVCache": 40}, "Expected MLX affine4")
                compare["check"](data["cache"]["parameters"] == {"QuantizedKVCache bits=4 groupSize=64": 40},
                                 "Unexpected MLX cache settings")
            else:
                opts = ["--kv-bits", "4"] if case == "oscilla-q4" else []
                if split_prefill:
                    opts.append("--split-prefill")
                if grouped_prefill:
                    opts.append("--grouped-prefill")
                raw = compare["native"](path, OUTPUT, *opts, on_poll=observe)
                data.update(first_text_s=raw.get("first_text_s"), reused_tokens=raw["reused_tokens"],
                            split_prefill=raw.get("split_prefill", False),
                            split_projections=raw.get("split_projections", 0),
                            grouped_prefill=raw.get("grouped_prefill", False),
                            overlapped_attention=raw.get("overlapped_attention", 0))
                compare["check"](data["reused_tokens"] == 0, "Expected a fresh prompt")
                compare["check"](data["split_prefill"] == (split_prefill or grouped_prefill)
                                 and data["grouped_prefill"] == grouped_prefill, "Wrong projection mode")
                if (split_prefill or grouped_prefill) and len(ids) > 2048:
                    compare["check"](data["split_projections"] > 0, "No CPU projections ran")
                data["cache_bits"] = raw.get("kv_bits", 16)
                data["cache_allocated_bytes"] = raw.get("kv_allocated_bytes")
                compare["check"](data["cache_bits"] == (4 if opts else 16), "Wrong cache type")
            compare["check"](raw.get("prompt_len", len(ids)) == len(ids), "Changed input length")
            tokens = raw["token_ids"]
            compare["check"](len(tokens) == OUTPUT, "Wrong output length")
            data.update(completed=True, token_ids=tokens, tokens_sha256=stamp(tokens),
                        **score(tok, tokens, seed))
            for key in ("ttft_s", "decode_tps", "peak_rss_bytes", "phys_footprint_peak_bytes"):
                data[key] = raw.get(key)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        data["error"] = str(exc).replace(str(model), "<model>").replace(str(Path.home()), "~")
        raise
    finally:
        data["system_after"] = after = capacity["sample"](ram, start)
        data["swap_after_mib"] = capacity["swap_used"]()
        data["swapouts_pages"] = after["swapouts_pages"] - data["system_before"]["swapouts_pages"]
        estimates = [s["process"]["estimate"] for s in data["samples"] if s["process"]]
        if estimates:
            data["peak_estimate"] = max(estimates, key=lambda s: s["estimated_resident_bytes"])
        save()
        print({k: data.get(k) for k in ("engine", "total", "completed", "error", "ttft_s", "decode_tps",
               "correct_positions", "exact_answer", "tokens_sha256", "peak_estimate", "swapouts_pages")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make-profile", type=Path)
    parser.add_argument("--engine", choices=("mlx", "mlx-q4", "oscilla", "oscilla-q4"))
    parser.add_argument("--total", type=int)
    parser.add_argument("--seed", type=int, default=0, help="Vary the codes and request order. Zero is the original.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--document", choices=("dictionary", "logbook"), default="dictionary")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--split-prefill", action="store_true",
                      help="Test the extended Qwen3-14B CPU/GPU projection split on a new input")
    mode.add_argument("--grouped-prefill", action="store_true",
                      help="Try grouped projections with the same attention chunk boundaries")
    parser.add_argument("--max-swapout-gib", type=int, help="Stop this trial after this much whole-Mac swap-out")
    parser.add_argument("--max-seconds", type=int, help="Stop this trial after this many seconds, excluding queue time")
    parser.add_argument("--mlx-wired-gib", type=int, help="Request an explicit MLX residency budget in GiB")
    args = parser.parse_args()
    if any(v is not None and v <= 0 for v in (args.max_seconds, args.max_swapout_gib, args.mlx_wired_gib)):
        parser.error("Diagnostic limits must be positive")
    os.environ["HF_HUB_OFFLINE"] = "1"
    directory = Path(os.environ["OSCILLA_MODEL_DIR"])
    if args.make_profile:
        profile(directory, args.make_profile)
    else:
        if not args.total or not args.output or not args.engine:
            parser.error("Supply --engine, --total and --output")
        if args.output.exists():
            raise FileExistsError("Choose a fresh output path")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        benchmark(directory, args.engine, args.total, args.output, max_swapout_gib=args.max_swapout_gib,
                  max_seconds=args.max_seconds, mlx_wired_gib=args.mlx_wired_gib, seed=args.seed,
                  split_prefill=args.split_prefill, document=args.document, grouped_prefill=args.grouped_prefill)
