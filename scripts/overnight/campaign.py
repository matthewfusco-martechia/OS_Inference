"""Bounded, resumable, serial M4 experiment. Run under the existing inference lock."""
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import runpy
import shutil
import signal
import statistics
import subprocess
import sys
import time


# Every path below is relative to the dedicated host workspace, never a local model.
ROOT = Path.cwd().parent
BIN = ROOT / "pbench"
OUT = ROOT / "results/night1"
SRC = BIN / "fastfreshg2/scripts/long_context.py"
SHORT, LONG = 8192, 32704
TRIALS = {SHORT: ("history", "front", "back", "panels"),
          LONG: ("history", "balance", "joint", "panels")}
DECODERS = ("vector", "dual", "dualvec")
TRIALS = {n: ("columns", "compact", *modes, *DECODERS) for n, modes in TRIALS.items()}
RESEARCH = set(TRIALS[SHORT] + TRIALS[LONG]) | {"combined"}
MODES = {"original", "grouped"} | RESEARCH
TASKS = ("logbook", "routing", "program", "dictionary")
TARGET_S = 9 * 3600 + 900
MAX_S = TARGET_S + 1600
MIN_FREE = 6 * 2**30


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utc(seconds):
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(seconds))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    data = value if isinstance(value, str) else json.dumps(value, allow_nan=False, indent=2) + "\n"
    tmp.write_text(data)
    tmp.replace(path)


def executable(mode, audit):
    require(mode in MODES, "Unknown inference mode")
    if audit:
        build = "nightdiag2" if mode in RESEARCH and mode != "columns" else "state"
    else:
        build = {"original": "ref", "grouped": "freshg2", "columns": "freshb1"}.get(mode, "night2")
    return BIN / build / "oscilla"


def synthetic(tokenizer, length, seed, kind):
    """Separate tasks for conditional selection and following a short program."""
    rng = random.Random(seed)
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False).ids
    names = ["Atlas", "Brook", "Comet", "Dune", "Ember", "Flint", "Grove", "Haven"]
    if kind == "routing":
        codes = [str(c) for c in rng.sample(range(100000, 1000000), 16)]
        active = [rng.randrange(2) for _ in names]
        order = rng.sample(range(8), 4)
        expected = [codes[2*i + active[i]] for i in order]
        intro = "Use only the signed route decisions. Each site lists two routes and says which one is approved."
        records = [f"Signed route decision for {name}. Route A is {codes[2*i]}. "
                   f"Route B is {codes[2*i+1]}. Approved route is {'AB'[active[i]]}."
                   for i, name in enumerate(names)]
        question = ("Give the approved six-digit codes for " + ", ".join(names[i] for i in order)
                    + " in that order. Reply with only the four numbers separated by spaces.")
    elif kind == "program":
        a, b = rng.sample(range(3, 19), 2)
        factor, delta = rng.randint(2, 6), rng.randint(1, 5)
        expected = [str((a+b)*factor + delta*2)]
        intro = "Find the Python function marked ACTIVE in the release log. Ignore unrelated entries."
        records = [f"ACTIVE\ndef size(x):\n    return x * {factor} + {delta}\n"]
        question = f"What does print(size({a}) + size({b})) output? Reply with only the number."
    else:
        raise ValueError("Unknown synthetic task")
    start = encode("<|im_start|>user\n" + intro + "\n")
    end = encode("\n" + question + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    records = [encode("\n\n" + text + "\n\n") for text in records]
    room = length - len(start) - len(end) - sum(map(len, records))
    notes = ["Shipping report accepted.", "Will check again after the next handover.",
             "The review found no new issues.", "Waiting for the regional team.", "No changes requested."]
    filler = encode("\n".join(f"Archive item {rng.randrange(100000, 1000000)} for team {i % 18}. "
                              f"{rng.choice(notes)}" for i in range(length // 8 + 1)))
    require(0 < room <= len(filler), "Bad filler length")
    offsets = sorted(rng.sample(range(4, 96), len(records)))
    ids, positions, last = list(start), [], 0
    for record, pct in zip(records, offsets):
        cut = room * pct // 100
        ids.extend(filler[last:cut])
        positions.append(len(ids))
        ids.extend(record)
        last = cut
    ids.extend(filler[last:room] + end)
    require(len(ids) == length, "Changed token count")
    return ids, positions, expected


def score_extra(tokenizer, tokens, expected):
    boundary = next((i for i, n in enumerate(tokens) if n in (151643, 151645)), len(tokens))
    answer = tokenizer.decode(tokens[:boundary], skip_special_tokens=True).strip()
    if len(expected) == 1:
        correct = int(answer == expected[0])
    else:
        values = re.findall(r"(?<!\d)\d{6}(?!\d)", answer)
        correct = sum(a == b for a, b in zip(values, expected))
    return dict(answer=answer, answer_tokens=boundary, expected=expected,
                correct_positions=correct, exact_answer=answer.split() == expected)


def benchmark_api():
    sys.path.insert(0, str(Path("vendor").resolve()))
    return runpy.run_path(str(SRC))


def validate():
    api = benchmark_api()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file("profile/tokenizer.json")
    for n in (SHORT, LONG):
        for name in TASKS:
            if name in ("program", "routing"):
                a, pos, expected = synthetic(tok, n, 91890, name)
                good = tok.encode(" ".join(expected), add_special_tokens=False).ids
                require(score_extra(tok, good, expected)["exact_answer"], "Bad known answer")
                require(not score_extra(tok, [151645], expected)["correct_positions"], "Bad empty answer")
            else:
                a, pos = api["prompt"](tok, n, 91890, document=name)
            require(len(a) == n and pos[-1] < n, "Invalid prompt")
    for audit in (False, True):
        for m in MODES:
            require(os.access(executable(m, audit), os.X_OK), "Missing binary for " + m)
    print("Verified all binaries, eight task/length combinations and scoring.")


def worker(spec):
    api = benchmark_api()
    n, mode, task, seed = (spec[k] for k in ("n", "mode", "task", "seed"))
    audit = spec["phase"] in ("audit", "confirm")
    limit = 256 if spec["phase"] == "holdout" else 64
    api["benchmark"].__globals__["OUTPUT"] = limit
    exe = executable(mode, audit)
    prefill = spec["prefill"]
    os.environ["OS_PREFILL_TRIAL"] = prefill if prefill in RESEARCH else "off"
    os.environ["OS_DECODE_TRIAL"] = spec["decoder"]
    api["compare"]["native"].__globals__["CLI"] = exe
    if task in ("program", "routing"):
        def custom_prompt(tok, length, seed, *, document):
            ids, positions, expected = synthetic(tok, length, seed, document)
            api["benchmark"].__globals__["score"] = lambda t, output, s: score_extra(t, output, expected)
            return ids, positions
        api["benchmark"].__globals__["prompt"] = custom_prompt
    output = OUT / "raw" / (spec["id"] + ".json")
    api["benchmark"](Path("profile").resolve(), "oscilla-q4", n + limit, output,
                     max_seconds=820, max_swapout_gib=1, seed=seed, document=task,
                     grouped_prefill=prefill not in ("original", "columns"), split_prefill=prefill == "columns")
    d = json.loads(output.read_text())
    grouped = prefill not in ("original", "columns")
    groups = (1 if n == SHORT else 4) * (2 if prefill == "compact" else 1)
    splits = 195 * (groups if grouped else (4 if n == SHORT else 16)) if prefill != "original" else 0
    require(d["completed"] and d["ram_bytes"] == 24 * 2**30 and d["cache_bits"] == 4
            and d["rope_scaling"] == api["YARN"] and d["input_tokens"] == n
            and d["reused_tokens"] == 0 and len(d["token_ids"]) == limit, "Wrong setup")
    require(d["grouped_prefill"] == grouped and d["split_prefill"] == (prefill != "original")
            and d["split_projections"] == splits
            and d["overlapped_attention"] == (39 * groups if grouped else 0), "Wrong path")
    require(d["swapouts_pages"] == 0, "Swap-out observed")
    require(0 < d["ttft_s"] <= d["first_text_s"] and math.isfinite(d["first_text_s"]),
            "Invalid timing")
    require(api["compare"]["fingerprint"](d["token_ids"]) == d["tokens_sha256"], "Bad ID hash")
    fields = ("ttft_s", "first_text_s", "decode_tps", "split_projections", "overlapped_attention",
              "correct_positions", "exact_answer", "expected", "answer", "token_ids", "tokens_sha256",
              "prompt_sha256", "reused_tokens", "cache_allocated_bytes", "swapouts_pages",
              "record_positions", "mlx_revision", "before", "created_unix")
    record = {k: d[k] for k in fields}
    record["peak_gib"] = d["peak_estimate"]["estimated_resident_bytes"] / 2**30
    require(math.isfinite(d["decode_tps"]) and d["decode_tps"] > 0, "Bad decode timing")
    record["binary_sha256"] = sha(exe)
    record["generation_seconds"] = (limit - 1) / d["decode_tps"]
    record["engine_seconds"] = d["ttft_s"] + record["generation_seconds"]
    record["prediction_count"] = limit
    # Estimate the late-generation resident set after the last prompt work.
    later = [s["process"]["estimate"]["estimated_resident_bytes"] / 2**30 for s in d["samples"]
             if s["process"] and s["system"]["seconds"] > d["ttft_s"]+3]
    record["late_gib"] = statistics.median(later[-4:]) if later else None
    atomic(OUT / "raw" / (spec["id"] + ".compact"), record)


def run_child(spec):
    cmd = [sys.executable, "-I", "-B", "-S", str(Path(__file__).resolve()), "trial", json.dumps(spec)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          start_new_session=True) as p:
        try:
            stdout, stderr = p.communicate(timeout=900)
        except BaseException:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.communicate(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.communicate()
            raise
    if p.returncode:
        (OUT / "raw" / (spec["id"] + ".error")).write_text((stdout + stderr)[-8000:])
        raise RuntimeError("Trial exited " + str(p.returncode) + " " + stderr.splitlines()[-1][:145]
                           if stderr.strip() else "Trial failed")
    record = json.loads((OUT / "raw" / (spec["id"] + ".compact")).read_text())
    if spec["phase"] in ("audit", "confirm"):
        digests = re.findall(r"state (\d+) (\d+) ([0-9a-f]{64})", stderr)
        require(len(digests) == 1, "Expected a single cache digest")
        n, size, digest = digests[0]
        require(int(n) == spec["n"] and int(size) == spec["n"] * 40 * 8 * 2 * 72, "Wrong active bytes")
        record.update(active_bytes=int(size), cache_sha256=digest)
    return record


def matches(a, b):
    required = ["prompt_sha256", "n", "seed", "task", "token_ids", "answer", "expected",
                "correct_positions", "cache_allocated_bytes", "mlx_revision"]
    if a["phase"] in ("audit", "confirm"):
        required += ["active_bytes", "cache_sha256"]
    return all(a[k] == b[k] for k in required)


def measures(rows, phase, n, against="original"):
    """Only comparable completed pairs. Keep all mismatches in the totals."""
    blocks = defaultdict(dict)
    for row in rows:
        if row["phase"] == phase and row["n"] == n and row["ok"]:
            blocks[row["block"]][row["mode"]] = row
    out = defaultdict(list)
    for block in blocks.values():
        if against not in block:
            continue
        ref = block[against]
        for mode, cand in block.items():
            if mode == against or (against == "grouped" and mode == "original"):
                continue
            out[mode].append((ref, cand))
    summary = {}
    for mode, pairs in out.items():
        old, new = [statistics.mean(p[j]["ttft_s"] for p in pairs) for j in (0, 1)]
        delta = [100 * (1 - b["ttft_s"] / a["ttft_s"]) for a, b in pairs]
        summary[mode] = dict(
            pairs=len(pairs), different=sum(not matches(a, b) for a, b in pairs),
            original_mean=old, trial_mean=new, saving_pct=100*(1-new/old),
            median_paired_pct=statistics.median(delta), min_pct=min(delta), max_pct=max(delta),
            original_peak_gib=max(a["peak_gib"] for a, _ in pairs),
            trial_peak_gib=max(b["peak_gib"] for _, b in pairs),
            matches=sum(i == j for a,b in pairs for i,j in zip(a["token_ids"], b["token_ids"])),
            tested=sum(a["prediction_count"] for a,_ in pairs),
            decode_ref=statistics.median(a["decode_tps"] for a,_ in pairs),
            decode_trial=statistics.median(b["decode_tps"] for _,b in pairs),
            total_ref=statistics.mean(a["engine_seconds"] for a,_ in pairs),
            total_trial=statistics.mean(b["engine_seconds"] for _,b in pairs),
            late_ref=[a["late_gib"] for a,_ in pairs if a["late_gib"] is not None],
            late_trial=[b["late_gib"] for _,b in pairs if b["late_gib"] is not None],
            exact_original=sum(a["exact_answer"] for a,_ in pairs),
            exact_trial=sum(b["exact_answer"] for _,b in pairs),
            tasks=dict(Counter(row[0]["task"] for row in pairs)))
    return summary


def rejected(rows, n):
    blocked = set()
    blocks = defaultdict(list)
    for row in rows:
        if row["n"] != n:
            continue
        if not row["ok"]:
            if row["mode"] != "original":
                blocked.add(row["mode"])
            continue
        blocks[row["block"]].append(row)
    for trials in blocks.values():
        ref = next((r for r in trials if r["mode"] == "original"), None)
        if ref:
            blocked.update(r["mode"] for r in trials if not matches(ref, r))
    return blocked


def choose(rows, n):
    removed = rejected(rows, n)
    stats = measures(rows, "tune", n)
    valid = {m: v for m,v in stats.items() if m not in removed and v["pairs"] == 2 and not v["different"]}
    prompts = [m for m in valid if m not in DECODERS]
    if not prompts:
        return dict(prefill="original", decoder="standard", lean=None)
    fast = min(prompts, key=lambda m: valid[m]["trial_mean"])
    # Prefer a meaningful margin over the prior grouped path when it passes.
    if "grouped" in valid and valid[fast]["trial_mean"] > .995 * valid["grouped"]["trial_mean"]:
        fast = "grouped"
    light = [m for m in prompts if m in ("columns","compact")]
    budget = [m for m in light if valid[m]["trial_peak_gib"] <= valid[m]["original_peak_gib"] + 1.25]
    lean = (min(budget, key=lambda m: valid[m]["trial_mean"]) if budget else
            min(light, key=lambda m: valid[m]["trial_peak_gib"]) if light else None)
    decoders = [m for m in DECODERS if m in valid and "grouped" in valid]
    decoder = max(decoders, key=lambda m: valid[m]["decode_trial"]) if decoders else "standard"
    if decoder != "standard" and valid[decoder]["decode_trial"] < 1.005 * valid["grouped"]["decode_trial"]:
        decoder = "standard"
    return dict(prefill=fast, decoder=decoder, lean=lean)


def challenger(choice):
    if choice["decoder"] == "standard":
        return choice["prefill"]
    if choice["prefill"] == "grouped":
        return choice["decoder"]
    return "combined"


def describe(rows, choices):
    lines = ["# OS Inference overnight first reads", "",
             "Qwen3-14B 4-bit on a single AWS Apple M4. All performance trials start in a new process "
             "with a loaded session, token IDs prepared and zero prompt reuse. Selection uses 64 forced predictions. Held-out tests use 256 including any after the stop token.",
             "", "## Held-out documents", "",
             "| Input | Method | Pairs | Original TTFT s | Trial TTFT s | Less waiting | Median tok/s, original / trial | 256 tokens s, original / trial | Prediction matches | Exact answers, original / trial | Peak GiB, original / trial |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    data = {}
    for n in (SHORT, LONG):
        m = measures(rows, "holdout", n)
        data[n] = dict(holdout=m, tuning=measures(rows, "tune", n),
                       vs_grouped=measures(rows, "holdout", n, "grouped"),
                       rejected=sorted(rejected(rows, n)))
        for name, p in m.items():
            label = name if not p["different"] else name + " (mismatch)"
            lines.append(f"| {n:,} | {label} | {p['pairs']} | {p['original_mean']:.2f} | "
                         f"{p['trial_mean']:.2f} | {p['saving_pct']:.2f}% | "
                         f"{p['decode_ref']:.2f} / {p['decode_trial']:.2f} | "
                         f"{p['total_ref']:.2f} / {p['total_trial']:.2f} | {p['matches']}/{p['tested']} | "
                         f"{p['exact_original']} / {p['exact_trial']} | {p['original_peak_gib']:.2f} / "
                         f"{p['trial_peak_gib']:.2f} |")
    lines += ["", "Each comparison uses its own paired controls. A match includes predictions after the stop "
              "token. Exact answers count full responses that satisfy the requested format. "
              "A shared mistake counts as agreement and as an incorrect answer.",
              "", "## Screening and quality checks", ""]
    for n in (SHORT, LONG):
        x = data[n]
        no = ", ".join(x["rejected"]) or "none"
        choice = choices.get(str(n))
        selected = (f"Fast candidate uses {choice['prefill']} prefill and {choice['decoder']} decoding. "
                    f"Lower-memory alternative is {choice['lean'] or 'unavailable'}." if choice else "Selection pending.")
        lines += [f"- {n:,} tokens. {selected} Excluded modes so far include {no}."]
        for name, p in x["tuning"].items():
            lines.append(f"  - {name} took {p['trial_mean']:.2f} s on average over {p['pairs']} tuning pairs. "
                         f"Median decode was {p['decode_trial']:.2f} tok/s and peak was {p['trial_peak_gib']:.2f} GiB. "
                         f"{p['different']} differences.")
    lines += ["", "## Cache audits", ""]
    for n in (SHORT, LONG):
        audits = [r for r in rows if r["n"] == n and r["phase"] in ("audit", "confirm") and r["ok"]]
        ref = next((a for a in audits if a["mode"] == "original"), None)
        if ref:
            for a in audits:
                if a["mode"] != "original":
                    ref = next(r for r in audits if r["mode"] == "original" and r["block"] == a["block"])
                    lines.append(f"- {n:,} {a['mode']}. Cache and predictions "
                                 f"{'matched' if matches(a, ref) else 'differed'} across "
                                 f"{ref['active_bytes']:,} active bytes and 64 predictions.")
    lines += ["", "Audit and selection timings are excluded from held-out means. "
              "The test uses synthetic retrieval, conditional routing and program prompts. "
              "It cannot establish general equivalence, app response time or sustained speed on other devices. "
              "All changes remain experimental.", ""]
    return data, "\n".join(lines)


class Campaign:
    def __init__(self, hard_stop, bucket):
        self.hard_stop, self.bucket = hard_stop, bucket
        self.meta = OUT / "plan.json"
        (OUT / "raw").mkdir(exist_ok=True, parents=True)
        if self.meta.exists():
            self.plan = json.loads(self.meta.read_text())
            require(self.plan["source_sha"] == sha(Path(__file__)), "Different runner on resume")
        else:
            self.plan = dict(start=time.time(), hard_stop=hard_stop, choices={},
                             source_sha=sha(Path(__file__)), sha_by_mode={
                                 m: [sha(executable(m, audit)) for audit in [False, True]] for m in sorted(MODES)})
            atomic(self.meta, self.plan)
        self.start = self.plan["start"]
        self.end = min(self.start + MAX_S, hard_stop, self.plan["hard_stop"])
        self.choices = self.plan["choices"]
        self.rows = []
        if (OUT / "trials.json").exists():
            self.rows = json.loads((OUT / "trials.json").read_text())
        self.done = {r["id"] for r in self.rows}
        self.failed_uploads = 0
        self.final = None
        if len(self.rows) != len(self.done):
            raise ValueError("Duplicate trial IDs in checkpoint")

    def checkpoint(self, status, current="", full=False):
        now = time.time()
        good = [row for row in self.rows if row["ok"]]
        info = dict(state=status, current=current, started=utc(self.start), updated=utc(now),
                    target=utc(self.start+TARGET_S), hard_stop=utc(self.end),
                    wall_seconds=round(now-self.start), worker_seconds=round(sum(r["seconds"] for r in good)),
                    completed=len(good), failed=len(self.rows)-len(good), selected=self.choices,
                    recent=[(r["id"], round(r["ttft_s"], 2)) for r in good[-3:]],
                    upload_errors=self.failed_uploads)
        data, doc = describe(self.rows, self.choices)
        info["results"] = data
        atomic(OUT / "status.json", info)
        atomic(OUT / "trials.json", self.rows)
        atomic(OUT / "report.md", doc.replace("\n\n", f"\n\n{status.title()} · {utc(now)} · "
                                            f"{len(good)} completed trials · {info['failed']} failed\n\n", 1))
        paths = ["trials.json", "status.json"]
        if full:
            paths = ["plan.json", "trials.json", "report.md", "status.json"]
        for name in paths:
            try:
                subprocess.run(["aws", "s3", "cp", "--only-show-errors", str(OUT / name),
                                f"s3://{self.bucket}/results/night1/{name}"],
                               check=True, timeout=32, capture_output=True)
            except (OSError, subprocess.SubprocessError):
                self.failed_uploads += 1
        print(utc(now), status, current, len(good), info["failed"], flush=True)

    def should_end(self):
        now = time.time()
        if self.final:
            return True
        if (OUT / "STOP").exists():
            self.final = "stopped"
        elif self.end - now < 940:
            self.final = "complete" if now - self.start >= TARGET_S else "deadline"
        elif now - self.start >= TARGET_S and sum(x["seconds"] for x in self.rows if x["ok"]) > 8.15*3600:
            self.final = "complete"
        elif shutil.disk_usage(OUT).free < MIN_FREE:
            self.final = "disk_guard"
        elif len(self.rows) >= 6 and not any(r["ok"] for r in self.rows[-6:]):
            self.final = "error_guard"
        return self.final is not None

    def block(self, phase, index, n, task, seed, modes):
        block_id = f"{phase}-{index:03d}-{n}-{task}"
        order = list(modes)
        if phase not in ("audit", "confirm"):
            # Counterbalance original/grouped order, insert the challenger at a random location.
            if index % 2:
                order[:2] = order[1::-1]
            rng = random.Random(701+index+n)
            if len(order) > 2:
                more = order[2:]
                order = order[:2]
                rng.shuffle(more)
                for m in more:
                    order.insert(rng.randrange(len(order)+1), m)
        for mode in order:
            key = block_id + "-" + mode
            if key in self.done or mode in rejected(self.rows, n):
                continue
            if self.should_end():
                return
            spec = dict(id=key, block=block_id, phase=phase, n=n, mode=mode, task=task, seed=seed)
            spec["prefill"] = "grouped" if mode in DECODERS else mode
            spec["decoder"] = mode if mode in DECODERS else "standard"
            if mode == "combined":
                spec.update({k:self.choices[str(n)][k] for k in ("prefill", "decoder")})
            atomic(OUT / "active.json", dict(started=utc(time.time()), **spec))
            before = time.monotonic()
            try:
                report = run_child(spec)
                require(report["binary_sha256"] == self.plan["sha_by_mode"][mode][int(phase in ("audit", "confirm"))],
                        "Unexpected binary revision")
                row = dict(spec, **report, ok=True)
            except Exception as err:
                message = str(err).replace(str(ROOT), "<experiment>").replace(str(Path.home()), "~")
                row = dict(spec, ok=False, error=type(err).__name__ + " " + message[:180])
            row["seconds"] = time.monotonic() - before
            atomic(OUT / "active.json", {})
            self.rows.append(row)
            self.done.add(key)
            self.checkpoint("running", key, full=mode == order[-1] or not row["ok"] or len(self.rows)%4 == 1)
            if not row["ok"] and phase in ("audit", "confirm") and mode == "original":
                self.final = "audit_control_failed"
                return

    def run(self):
        self.checkpoint("running", "initializing", True)
        for n in (SHORT, LONG):
            self.block("audit", 0, n, "routing", 827401+n, ["original","grouped",*TRIALS[n]])
            if self.final:
                break
        if not self.final:
            for i in range(2):
                for n in (SHORT, LONG):
                    self.block("tune", i, n, ("logbook", "dictionary")[i], 902033+n+101*i,
                               ["original","grouped",*TRIALS[n]])
        if not self.final:
            for n in (SHORT, LONG):
                self.choices.setdefault(str(n), choose(self.rows,n))
            atomic(self.meta, self.plan)
            for n in (SHORT, LONG):
                if challenger(self.choices[str(n)]) == "combined":
                    self.block("confirm", 0, n, "program", 272009+n, ["original","combined"])
        for i in range(500):
            if self.should_end():
                break
            for n in ((SHORT, LONG) if i % 2 == 0 else (LONG, SHORT)):
                # Change task order independently of the arm that runs first.
                task_order = list(TASKS)
                random.Random(1325+n+i//len(TASKS)).shuffle(task_order)
                selection = self.choices[str(n)]
                modes = list(dict.fromkeys(m for m in ["original","grouped",challenger(selection),selection["lean"]] if m))
                self.block("holdout", i, n, task_order[i % len(TASKS)], 3000001+n+79*i, modes)
                if self.final:
                    break
        self.checkpoint(self.final or "plan_exhausted", "", True)
        if self.final != "complete":
            raise SystemExit("Run ended early: " + str(self.final))


if __name__ == "__main__":
    if sys.argv[1] == "trial":
        worker(json.loads(sys.argv[2]))
    elif sys.argv[1] == "validate":
        validate()
    elif sys.argv[1] == "run":
        require(sys.platform == "darwin" and os.uname().machine == "arm64", "Expected Apple Silicon")
        require(Path("profile/config.json").is_file() and SRC.exists(), "Use the M4 qwen workspace")
        require(os.environ["OSCILLA_MODEL_DIR"] == str(Path("profile").absolute()), "Wrong model directory")
        require(re.fullmatch(r"[a-z0-9.-]+", sys.argv[3]), "Unexpected results bucket")
        Campaign(float(sys.argv[2]), sys.argv[3]).run()
    else:
        raise SystemExit("Expected validate, trial or run")
