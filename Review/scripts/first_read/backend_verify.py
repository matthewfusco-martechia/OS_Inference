"""Independent replay of one complete four-engine Apple M4 or M5 Pro screen.

From qwen, with tokenizers 0.22.2 in the interpreter's environment, use
python -I -B backend_verify.py ARCHIVE --plan-sha256 PIN --report REPORT.json

PIN is the hash of plan.json as written before measurement. Provide the JSON
from backend_run.py audit or report. The audit separately hashes the staged
binaries and weights. This replay reads no model tensors and runs no engine.
It prints nothing until all trials and all report cells have been checked.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
from statistics import median
import sys


LENGTHS = (8192, 32704)
ORDERS = {
    "dictionary": ("original", "os", "llama", "mlx"),
    "logbook": ("os", "mlx", "original", "llama"),
    "program": ("mlx", "llama", "os", "original"),
    "routing": ("llama", "original", "mlx", "os"),
}
ARMS = ("original", "os", "mlx", "llama")
YARN = dict(rope_type="yarn", factor=4.0, original_max_position_embeddings=32768)
GGUF_SHA = "500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0"
GIB = 2**30


class Invalid(ValueError):
    pass


def check(ok, message):
    if not ok:
        raise Invalid(message)


def parse(raw):
    def unique(pairs):
        data = dict(pairs)
        check(len(pairs) == len(data), "duplicate JSON key")
        return data

    def finite(text):
        x = float(text)
        check(math.isfinite(x), "non-finite JSON number")
        return x

    return json.loads(raw, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)


def compact(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(ids):
    return sha256(compact(ids).encode()).hexdigest()


def fields(record, label, **expected):
    for key, wanted in expected.items():
        check(key in record and compact(record[key]) == compact(wanted), f"{label} {key}")


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def manifest(folder, pin, tokenizer):
    raw = (folder / "plan.json").read_bytes()
    check(sha256(raw).hexdigest() == pin, "changed plan")
    plan = parse(raw)
    host = plan["host"]
    check(host["cpu"] in ("Apple M4", "Apple M5 Pro") and type(host["ram_bytes"]) is int
          and host["ram_bytes"] > 0, "invalid benchmark host")
    jobs = [[n, task, 31075191 + n + 193*i, arm] for n in LENGTHS
            for i, (task, order) in enumerate(ORDERS.items()) for arm in order]
    fields(plan, "plan", schedule=jobs)
    names = {p.name for p in folder.iterdir() if re.fullmatch(r"[0-9]+\.(?:json|tmp)", p.name)}
    check(names == {f"{i:02}.json" for i in range(32)}, "expected exactly 00.json through 31.json")
    hashes, stats = plan["hashes"], plan["stats"]
    check(hashes.keys() == stats.keys() and all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values())
          and all(len(pair) == 2 and all(type(x) is int and x > 0 for x in pair)
                  for pair in stats.values()), "invalid asset registration")

    def asset(name):
        matches = [key for key in hashes if key.endswith("/" + name)]
        check(len(matches) == 1, "missing or repeated " + name)
        return hashes[matches[0]]

    check(asset("Qwen3-14B-Q4_K_M.gguf") == GGUF_SHA, "wrong GGUF")
    check(asset("tokenizer.json") == sha256(tokenizer).hexdigest(), "wrong tokenizer")
    for name in ("backend_run.py", "backend_mlx.py", "backend_llama", "requirements.lock",
                 "run_night.py", "long_context.py"):
        asset(name)
    for build in ("ref", "daysyncsb", "dayarchlb"):
        check(build + "/oscilla" in hashes, "missing native build")
        if build != "ref":
            check(all(f"{build}/{f}" in hashes for f in ("attention.h", "attention.inc", "gemm.h")),
                  "missing Metal sources")
    shards = [k for k in stats if k.endswith(".safetensors")]
    check(shards and all(Path(k).name.startswith("model") for k in shards), "missing MLX weights")
    index = "model.safetensors.index.json"
    index_hash = asset(index) if len(shards) > 1 or any(k.endswith("/"+index) for k in hashes) else None
    return jobs, host, dict(config_sha256=asset("config.json"), model_index_sha256=index_hash,
                            weight_file_bytes=sum(stats[k][0] for k in shards))


# Regenerate prompts from the published task definitions, without invoking
# the runner, consuming archived answers or trusting archived record positions.
def document(tok, words, n, task, seed):
    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    rng = random.Random(seed)
    if task in ("dictionary", "logbook"):
        names = ("Alder", "Birch", "Cedar", "Elm", "Hazel", "Maple", "Oak", "Pine")
        codes = [str(x) for x in rng.sample(range(100000, 1000000), 8)]
        order = rng.sample(range(8), 8)
        wanted = [codes[i] for i in order]
        records = [f"\n[Station {name}] code = {code}\n" for name, code in zip(names, codes)]
        places = (3, 16, 30, 43, 57, 70, 84, 97)
        request = ("List the six-digit codes in this exact station order: "
                   + ", ".join(names[i] for i in order)
                   + ". Reply with only the eight numbers separated by spaces.")
        if task == "dictionary":
            intro = ("There are eight station records among dictionary entries. "
                     "Remember each station's six-digit code. Ignore the dictionary entries.")
            filler = words[:max(15000, n // 2)]
        else:
            intro = ("Find the eight station records in this maintenance log. "
                     "Remember each station's six-digit code. Ignore all other numbers.")
            rng = random.Random(seed + 7300)
            actions = ("inspected", "replaced", "checked", "repaired", "tested", "cleaned")
            parts = ("valve", "inlet", "battery", "motor", "switch", "gauge", "lock", "fan")
            notes = ("No further work required.", "Review next month.", "Awaiting a spare.",
                     "A second technician confirmed the result.", "Documented in the shift report.")
            filler = [f"Ticket {rng.randrange(100000, 1000000)}. Team {i % 17} {rng.choice(actions)} "
                      f"the {rng.choice(parts)} in bay {rng.randrange(40)}. {rng.choice(notes)}"
                      for i in range(n // 14 + 1)]
    else:
        if task == "program":
            a, b = rng.sample(range(3, 19), 2)
            scale, add = rng.randint(2, 6), rng.randint(1, 5)
            wanted = [str(a*scale + add + b*scale + add)]
            intro = "Find the Python function marked ACTIVE in the release log. Ignore unrelated entries."
            records = [f"ACTIVE\ndef size(x):\n    return x * {scale} + {add}\n"]
            request = f"What does print(size({a}) + size({b})) output? Reply with only the number."
        else:
            names = ("Atlas", "Brook", "Comet", "Dune", "Ember", "Flint", "Grove", "Haven")
            codes = [str(x) for x in rng.sample(range(100000, 1000000), 16)]
            choices = [rng.randrange(2) for _ in names]
            order = rng.sample(range(8), 4)
            wanted = [codes[2*i + choices[i]] for i in order]
            intro = "Use only the signed route decisions. Each site lists two routes and says which one is approved."
            records = [f"Signed route decision for {name}. Route A is {codes[2*i]}. "
                       f"Route B is {codes[2*i+1]}. Approved route is {'AB'[choices[i]]}."
                       for i, name in enumerate(names)]
            request = ("Give the approved six-digit codes for " + ", ".join(names[i] for i in order)
                       + " in that order. Reply with only the four numbers separated by spaces.")
        records = ["\n\n" + r + "\n\n" for r in records]
        notes = ("Shipping report accepted.", "Will check again after the next handover.",
                 "The review found no new issues.", "Waiting for the regional team.", "No changes requested.")
        filler = [f"Archive item {rng.randrange(100000, 1000000)} for team {i % 18}. {rng.choice(notes)}"
                  for i in range(n // 8 + 1)]
        places = sorted(rng.sample(range(4, 96), len(records)))

    ids = encode("<|im_start|>user\n" + intro + "\n")
    tail = encode("\n" + request + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    entries = [encode(record) for record in records]
    padding = encode("\n".join(filler))
    room = n - len(ids) - len(tail) - sum(map(len, entries))
    check(0 < room <= len(padding), "could not reconstruct document")
    previous, positions = 0, []
    for pct, entry in zip(places, entries):
        end = room*pct // 100
        ids.extend(padding[previous:end])
        positions.append(len(ids))
        ids.extend(entry)
        previous = end
    ids.extend(padding[previous:room] + tail)
    check(len(ids) == n, "wrong reconstructed prompt length")
    return dict(prompt_sha256=digest(ids), record_positions=positions, expected=wanted)


def score(row, tok, wanted, label):
    ids = row["token_ids"]
    check(type(ids) is list and len(ids) == 64 and all(type(x) is int and 0 <= x < 151936 for x in ids),
          label + " greedy predictions")
    stop = next((j for j, token in enumerate(ids) if token in (151643, 151645)), 64)
    answer = tok.decode(ids[:stop], skip_special_tokens=True).strip()
    found = [answer] if len(wanted) == 1 else re.findall(r"(?<!\d)\d{6}(?!\d)", answer)
    fields(row, label, tokens_sha256=digest(ids), answer=answer, exact_answer=answer.split() == wanted,
           correct_positions=sum(x == y for x, y in zip(wanted, found)))
    return stop


def measurement(row, label, previous_end):
    check(row.get("completed", True) is True and row.get("ok", True) is True and not row.get("error"),
          label + " unfinished trial")
    check(all(positive(row[k]) for k in ("created_unix", "ended_unix", "peak_rss_bytes",
                                         "ttft_s", "decode_tps", "sampled_gib")), label + " measurement")
    # long_context.py records the start as whole seconds. A serial next
    # process can therefore start in the same integer second as the prior end.
    start = row["created_unix"]
    floor = int(previous_end) if type(start) is int else previous_end
    wall = row["ended_unix"] - start
    check(start >= floor and row["ttft_s"] + 63 / row["decode_tps"] <= wall,
          label + " chronology or timing")
    samples = row["resident_samples"]
    check(type(samples) is list and samples and all(type(b) is int and b > 0 for b in samples)
          and .8 + 1.25*(len(samples)-1) <= wall and row["sampled_gib"] == max(samples) / GIB,
          label + " sampled peak")
    return row["ended_unix"]


def backend(row, label, stop, weights, identities):
    d, n, arm = row["details"], row["n"], row["arm"]
    if arm in ("original", "os"):
        splits, overlaps = (195, 39) if n == 8192 else (663, 156)
        optimized = arm == "os"
        fields(row, label, split_projections=splits if optimized else 0,
               overlapped_attention=overlaps if optimized else 0, grouped_prefill=optimized,
               reused_tokens=0, cache_bits=4, details={})
        return

    fields(d, label, n=n, predictions=row["token_ids"], prediction_count=64,
           ttft_s=row["ttft_s"], generation_tps=row["decode_tps"], peak_rss_bytes=row["peak_rss_bytes"])
    check(positive(d["generation_s"]) and math.isclose(d["generation_s"] * row["decode_tps"], 63,
                                                       rel_tol=1e-12), label + " 63 decode intervals")
    if arm == "mlx":
        fields(d, label, **weights, engine="mlx-lm", mlx_lm_version="0.32.2", kv_bits=4,
               kv_layers=40, kv_group_size=64, reused_tokens=0, yarn_override=False,
               rope_scaling=YARN, prefill_step=2048 if n == 8192 else 512, answer_tokens=stop,
               answer=row["answer"], prompt_sha256=row["prompt_sha256"], tokens_sha256=row["tokens_sha256"])
        offset = d["kv_end_offset"]
        check(type(offset) is int and offset in (n+63, n+64) and positive(d["mlx_peak_bytes"]),
              label + " MLX cache extent")
        # 40 layers, 8 KV heads, K and V each use 64 bytes plus two BF16
        # scales and two BF16 biases per 128-wide head. Capacity grows by 256.
        fields(d, label, cache_allocated_bytes=((offset+255)//256)*256*46080)
        identity = (d["mlx_version"],)
    else:
        fields(d, label, backend="llama.cpp", weights="Q4_K_M", kv="q4_0", flash_attention=True,
               prompt_logit_rows=1, ubatch=2048, cache_before=0, cache_min=0, cache_max=n+62,
               cache_tokens=n+63, generation_tokens=63, warmup_prompt_tokens=0,
               first_token=row["token_ids"][0], yarn_factor=4, yarn_orig_ctx=32768)
        check(all(type(d[k]) in (int, float) and d[k] == value for k, value in
                  dict(warmup_s=0, rope_base=1000000, rope_freq_scale=.25, yarn_beta_fast=32,
                       yarn_beta_slow=1).items()) and d["batch"] >= n and d["context"] >= n+64
              and positive(d["init_s"]) and positive(d["tensor_bytes"])
              and d["init_s"] + d["ttft_s"] + d["generation_s"] <= row["ended_unix"] - row["created_unix"],
              label + " llama settings")
        # The common score always uses the two Qwen stops. The GGUF can also
        # declare other end-of-generation IDs, so its marker can occur earlier.
        eog = d["first_eog_index"]
        check(type(eog) is int and -1 <= eog < 64 and (stop == 64 or 0 <= eog <= stop), label + " EOG")
        identity = (d["device"], d["model"], d["tensor_bytes"])
    check(all(identity) and identities.setdefault(arm, identity) == identity, label + " changed backend")


def check_device(description, cpu):
    # ggml may identify the GPU by its Apple chip name or a generic Metal
    # label. When present, the chip name must agree with the pinned host.
    check(type(description) is str, "missing llama.cpp device")
    name = re.sub(r"[\s:(),-]+", " ", description.casefold()).strip()
    metal = r"metal(?: ?[0-9]+)?"
    chip = re.escape(cpu.casefold())
    check(re.fullmatch(rf"(?:{metal} )?{chip}(?: gpu)?(?: {metal})?|{metal}(?: gpu)?|apple gpu", name),
          "llama.cpp GPU does not match the Apple host")


def summarize(rows, n, primary):
    check(set(primary) == set(ARMS) | {"passes_screen"}, "incomplete primary table")
    table, extra = {}, {}
    os_rows = [rows[n, task, "os"] for task in ORDERS]
    mean_os = math.fsum(row["ttft_s"] for row in os_rows) / 4
    for arm in ARMS:
        data = [rows[n, task, arm] for task in ORDERS]
        mean = math.fsum(r["ttft_s"] for r in data) / 4
        matches = sum(x == y for r, o in zip(data, os_rows) for x, y in zip(r["token_ids"], o["token_ids"]))
        result = dict(mean_s=mean, os_reduction_pct=100*(mean-mean_os)/mean,
                      sampled_peak_gib=max(r["sampled_gib"] for r in data),
                      exact_of_4=sum(r["exact_answer"] for r in data),
                      correct_of_21=sum(r["correct_positions"] for r in data),
                      matches_os_of_256=matches,
                      same_answers_as_os=sum(r["answer"] == o["answer"] for r, o in zip(data, os_rows)))
        table[arm] = result
        reported = primary[arm]
        check(reported.keys() == result.keys(), "unexpected primary metrics")
        for key, value in result.items():
            actual = reported[key]
            check(type(actual) is type(value) and math.isclose(actual, value, rel_tol=1e-12, abs_tol=1e-10),
                  f"{n} {arm} reported {key}")
        extra[arm] = dict(median_decode_tps=median(r["decode_tps"] for r in data),
                          mean_engine_s=math.fsum(r["ttft_s"] + 63/r["decode_tps"] for r in data)/4,
                          resident_samples=sum(len(r["resident_samples"]) for r in data),
                          os_faster_on=sum(o["ttft_s"] < r["ttft_s"] for r, o in zip(data, os_rows)))
    baseline = table["original"]
    limit = baseline["mean_s"] * .4
    passed = (mean_os <= limit and baseline["matches_os_of_256"] == 256
              and baseline["same_answers_as_os"] == 4 and table["os"]["sampled_peak_gib"] < 12)
    check(primary["passes_screen"] is passed, f"{n} target decision")
    return dict(**table, passes_screen=passed, target_s=limit, seconds_to_target=mean_os-limit, extra=extra)


def verify(args):
    from tokenizers import Tokenizer, __version__

    check(__version__ == "0.22.2", "use tokenizers 0.22.2")
    raw = args.tokenizer.read_bytes()
    jobs, host, weights = manifest(args.archive, args.plan_sha256, raw)
    tok = Tokenizer.from_str(raw.decode("utf-8"))
    words = [w for w in args.dictionary.read_text().splitlines()
             if w.isascii() and w.isalpha() and w.islower() and 5 <= len(w) <= 12]
    rows, documents, identities = {}, {}, {}
    end = 0
    for index, (n, task, seed, arm) in enumerate(jobs):
        label = f"{index:02}"
        row = parse((args.archive / (label + ".json")).read_bytes())
        if (n, task) not in documents:
            documents[n, task] = document(tok, words, n, task, seed)
        inputs = documents[n, task]
        fields(row, label, index=index, n=n, seed=seed, task=task, arm=arm, plan=args.plan_sha256,
               swapouts_pages=0, **inputs)
        stop = score(row, tok, inputs["expected"], label)
        end = measurement(row, label, end)
        backend(row, label, stop, weights, identities)
        rows[n, task, arm] = row

    check(len(rows) == 32 and len({v["prompt_sha256"] for v in documents.values()}) == 8,
          "incomplete or repeated input set")
    llama_device = identities["llama"][0]
    check_device(llama_device, host["cpu"])
    report = parse((args.report or args.archive / "report.json").read_bytes())
    check(set(report) == {"8192", "32704"}, "incomplete primary report")
    lengths = {str(n): summarize(rows, n, report[str(n)]) for n in LENGTHS}
    return dict(status="verified", plan_sha256=args.plan_sha256, device=host["cpu"],
                ram_bytes=host["ram_bytes"], llama_device=llama_device, trials=len(rows),
                prompts=len(documents), predictions=sum(len(r["token_ids"]) for r in rows.values()),
                passes_screen=all(t["passes_screen"] for t in lengths.values()), lengths=lengths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--tokenizer", type=Path, default=Path("profile/tokenizer.json"))
    parser.add_argument("--dictionary", type=Path, default=Path("/usr/share/dict/web2"))
    try:
        print(json.dumps(verify(parser.parse_args()), indent=2, allow_nan=False))
    except Invalid as exc:
        sys.exit("INVALID   " + str(exc))
    except (OSError, LookupError, ArithmeticError, ValueError, TypeError, AttributeError, ImportError) as exc:
        sys.exit("INVALID   incomplete or malformed input (" + type(exc).__name__ + ")")
