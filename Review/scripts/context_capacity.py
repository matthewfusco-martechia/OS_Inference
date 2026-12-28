"""Mac capacity diagnostic. Run under the inference lock using tokenizers 0.22.2.

Generate a temporary public-text prompt, without updating the checked-in fixtures.
Context is the total of input and output. Timings with sampling are diagnostic only.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import runpy
import statistics
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
compare = runpy.run_path(str(HERE / "compare.py"))
residency = runpy.run_path(str(HERE / "weight_residency.py"))["sample"]
FIXTURES = compare["FIXTURES"]
OUTPUT = 64


def command(*args):
    return subprocess.check_output(args, text=True, timeout=10)


def swap_used():
    value = command("/usr/sbin/sysctl", "-n", "vm.swapusage")
    return float(re.search(r"used\s*=\s*([\d.]+)M", value)[1])


def sample(ram, start):
    stat = command("/usr/bin/vm_stat")
    page = int(re.search(r"page size of (\d+)", stat)[1])
    fields = {k: int(v) for k, v in re.findall(r"^([^:\n]+):\s+(\d+)", stat, re.M)}
    return {
        "seconds": round(time.monotonic() - start, 3),
        "occupied_bytes": ram - fields["Pages free"] * page,
        "anon_wired_compressor_bytes": page * sum(fields[k] for k in (
            "Anonymous pages", "Pages wired down", "Pages occupied by compressor")),
        "file_backed_bytes": fields["File-backed pages"] * page,
        "swapouts_pages": fields["Swapouts"],
        "swapins_pages": fields["Swapins"],
    }


def prompt(root, length):
    gen = runpy.run_path(str(FIXTURES / "make_context.py"))
    tok = gen["Tokenizer"].from_file(str(root / "tokenizer.json"))
    words = [s for s in Path("/usr/share/dict/web2").read_text().splitlines()
             if s.isascii() and s.isalpha() and s.islower() and 5 <= len(s) <= 12]
    frozen = json.loads((FIXTURES / "context_32k.qwen3.ids.json").read_text())
    if gen["make_prompt"](tok, words[:15000], 32768) != frozen:
        raise ValueError("Local generator does not reproduce the 32K fixture")
    return gen["make_prompt"](tok, words[:max(15000, length // 2)], length)


def footprint_rows(text):
    # footprint(1) on macOS. "Swapped" is included in dirty, "Wired" is a subset.
    # Retain aggregate counters only. Do not record paths or process identifiers.
    rows = {}
    for line in text.splitlines():
        group = re.fullmatch(r"\s*" + r"(\d+) B\s+" * 5 + r"\d+\s+(.*?)\s*", line)
        if not group:
            continue
        label = group[6]
        if label not in {"TOTAL", "mapped file", "IOKit", "IOKit (graphics)"}:
            continue
        dirty, swapped, clean, reclaimable, wired = map(int, group.groups()[:5])
        rows[label] = dict(dirty_bytes=dirty, swapped_or_compressed_bytes=swapped,
                           clean_bytes=clean, reclaimable_bytes=reclaimable, wired_bytes=wired,
                           resident_bytes=dirty - swapped + clean + reclaimable)
    return rows


def measure(arm, path, count, root, ram, inspect):
    load = compare["pre_run_load"]()
    swap = swap_used()
    start = time.monotonic()
    base = []
    for _ in range(5):
        base.append(sample(ram, start))
        time.sleep(0.2)
    start = time.monotonic()
    snapshots = []
    process = []
    next_read = 1.0

    def read_child(pid):
        nonlocal next_read
        t = time.monotonic() - start
        if t < next_read:
            return
        next_read = t + 1.0
        try:
            data = command("/usr/bin/footprint", "-p", str(pid), "-f", "bytes",
                           "--swapped", "--wired")
        except (OSError, subprocess.SubprocessError):
            return
        rows = footprint_rows(data)
        if "TOTAL" in rows:
            process.append(dict(seconds=round(t, 3), rows=rows))

    hook = read_child if inspect else None
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = (pool.submit(compare["mlx"], path, count, OUTPUT, on_poll=hook) if arm == "mlx" else
               pool.submit(compare["native"], path, OUTPUT, on_poll=hook))
        while not job.done():
            row = sample(ram, start)
            if len(snapshots) % 5 == 0:
                row["model_file_resident_bytes"] = residency(root)["weight_resident_bytes"]
            snapshots.append(row)
            if not job.done():
                time.sleep(0.4)
    end = sample(ram, start)
    report = dict(engine=arm, before=load, swap_before_mib=swap, swap_after_mib=swap_used(),
                  swapouts_pages=end["swapouts_pages"] - base[-1]["swapouts_pages"],
                  swapins_pages=end["swapins_pages"] - base[-1]["swapins_pages"],
                  baseline_samples=base, samples=snapshots)
    for k in ("occupied_bytes", "anon_wired_compressor_bytes"):
        report["baseline_" + k] = statistics.median(s[k] for s in base)
        report["peak_" + k] = max(s[k] for s in snapshots)
    report["max_model_file_resident_bytes"] = max(s.get("model_file_resident_bytes", 0) for s in snapshots)
    try:
        raw = job.result()
        for key in ("phys_footprint_peak_bytes", "peak_rss_bytes"):
            report[key] = raw[key]
        if inspect:
            report["footprint_samples"] = process
            if not process:
                raise RuntimeError("No footprint reports available for this child")
            report["sampled_peak_resident_bytes"] = max(s["rows"]["TOTAL"]["resident_bytes"] for s in process)
        else:
            report.update(ttft_s=raw["ttft_s"], decode_tps=raw["decode_tps"])
        ids = raw["token_ids"]
        if len(ids) != OUTPUT or (arm == "mlx" and raw["prompt_len"] != count):
            raise ValueError("Unexpected trial length")
        report.update(completed=True, output_tokens=ids, output_sha256=compare["fingerprint"](ids))
        if arm == "oscilla":
            answer = raw["text"].splitlines()[0] if raw["text"] else ""
            report["retrieval"] = re.findall("[a-z]+", answer.lower()) == compare["EXPECTED"]
    except (KeyError, RuntimeError, OSError, ValueError) as exc:
        report.update(completed=False, error=str(exc).replace(str(root), "<model>").replace(str(Path.home()), "~"))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total", type=int, required=True)
    parser.add_argument("--pairs", type=int, choices=(1, 2, 3, 4, 5), default=1)
    parser.add_argument("--resident", action="store_true",
                        help="Sample the child with footprint(1). Suppresses timing.")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    root = Path(os.environ["OSCILLA_MODEL_DIR"])
    cfg = json.loads((root / "config.json").read_text())
    if cfg["model_type"] != "qwen3" or cfg["hidden_size"] != 5120 or cfg["num_hidden_layers"] != 40:
        raise ValueError("Expected Qwen3-14B")
    if not 16384 <= args.total <= cfg["max_position_embeddings"]:
        raise ValueError("Outside configured model context")
    if args.output.exists():
        raise FileExistsError("Choose a new result path")
    ram = int(command("/usr/sbin/sysctl", "-n", "hw.memsize"))
    count = args.total - OUTPUT
    ids = prompt(root, count)
    report = dict(model="Qwen3-14B", model_bits=cfg["quantization"]["bits"], memory_only=args.resident,
                  context_limit=cfg["max_position_embeddings"], rope_scaling=cfg.get("rope_scaling"),
                  prefill_step=2048, mlx_revision=compare["PIN"], input_tokens=count,
                  output_length=OUTPUT, prompt_sha256=compare["fingerprint"](ids),
                  ram_bytes=ram, page_bytes=os.sysconf("SC_PAGE_SIZE"),
                  model_file_bytes=residency(root)["weight_bytes"], created_unix=int(time.time()),
                  definitions=[
                      "Each engine starts a fresh process. Timings when present are diagnostic.",
                      "In memory-only mode, sample macOS footprint(1) TOTAL once per second.",
                      "Resident = dirty minus swapped/compressed, plus clean and reclaimable.",
                      "This includes shared pages reported for the process and excludes unreported file cache.",
                      "Whole Mac occupied bytes = physical memory minus vm_stat free pages, including file cache.",
                      "Anonymous, wired and physical compressor pages are another whole-Mac view, excluding file cache.",
                      "Baseline is median of five pre-run samples. Peaks are sampled roughly every 0.4 s.",
                      "Model file residency is shared across processes, sampled with mincore every fifth sample.",
                      "The app footprint, RSS, system counters and file residency overlap. Never sum them.",
                      "Swap counts include all tasks on the Mac. File residency is not attributable to one engine.",
                  ], runs=[], pairs=[])

    def save():
        tmp = args.output.with_suffix(".partial")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(args.output)

    args.output.parent.mkdir(exist_ok=True, parents=True)
    save()
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "prompt.json"
        path.write_text(json.dumps(ids))
        for pair in range(args.pairs):
            runs = {}
            for arm in (["mlx", "oscilla"] if pair % 2 == 0 else ["oscilla", "mlx"]):
                print("Starting", args.total, pair + 1, arm, flush=True)
                run = measure(arm, path, count, root, ram, args.resident)
                runs[arm] = run
                report["runs"].append(run)
                save()
                print("Finished", arm, {k: run.get(k) for k in (
                    "completed", "error", "decode_tps", "ttft_s", "phys_footprint_peak_bytes",
                    "baseline_occupied_bytes", "peak_occupied_bytes", "swapouts_pages")}, flush=True)
                time.sleep(3)
            complete = all(r["completed"] for r in runs.values())
            same = complete and runs["mlx"]["output_tokens"] == runs["oscilla"]["output_tokens"]
            report["pairs"].append(dict(complete=complete, all_tokens_identical=same,
                                        retrieval_both=same and runs["oscilla"]["retrieval"]))
            save()
            print(report["pairs"][-1], flush=True)
            if not complete:
                break
    if not all(p["retrieval_both"] for p in report["pairs"]):
        raise SystemExit("A run failed, differed or missed a record. Inspect the result file.")


if __name__ == "__main__":
    main()
