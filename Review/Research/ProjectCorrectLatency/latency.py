"""Secondary outcome for frozen AC-02. No tokenizer, prompt files or model needed."""
import ast
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
import runpy
from statistics import mean
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
BANK = ROOT / "docs/prefill/project-cycle2/evidence/ac-02"
INDEX = "707b523d0452a67d4f7ccab635e695c47973cba2a57dca1d0a6f7ec0ee94bc0b"
STOPS = (151645, 151643)
ARMS = ("original", "current")
TASKS = ("dictionary", "logbook")
NATIVE = {
    "8192": ["M5MORE", "naxlocal64,naxlocal64,naxlocal64,nax64,naxlocal64,naxlocal64,naxlocal64",
             "1092", "273"],
    "32704": ["M5UNIFIED", "resident-fused",
              "naxlocal64,naxlocal64,naxlocal64,naxlocal64,nax64,naxlocal64,naxlocal64",
              "3120", "195", "585", "39", "624"],
}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def completion(ids, exact, *, first_id_s, first_text_s=None, last_id_s=None, stop_s=None):
    """Classify a scored forced stream. All clocks share one origin, in seconds.

    Provide first_text_s only for a callback known to belong to the answer prefix.
    No inferred timing for missing callbacks or unsuccessful answers.
    """
    check(ids and type(exact) is bool and all(type(i) is int and i >= 0 for i in ids), "stream")
    k = next((j for j, t in enumerate(ids, 1) if t in STOPS), None)
    check(k is not None or stop_s is None, "clock without stop")
    if k == len(ids):
        check(stop_s is None or last_id_s is None or last_id_s == stop_s, "last stop")
        if stop_s is None:
            stop_s = last_id_s
    times = [x for x in (first_id_s, first_text_s, stop_s, last_id_s) if x is not None]
    check(first_id_s is not None and all(type(x) in (float, int) and math.isfinite(x) and x > 0
                                         for x in times) and times == sorted(times), "clock order")
    outcome = "truncated" if k is None else ("correct" if exact else "wrong")
    bounds = None
    if outcome == "correct":
        check(k > 1, "empty answer")
        if stop_s is not None:
            bounds = [stop_s, stop_s]
        elif last_id_s is not None:
            bounds = [first_text_s or first_id_s, last_id_s]
    return dict(outcome=outcome, stop_ordinal=k, stop_id=ids[k-1] if k else None,
                stop_s=stop_s, correct_stop_bounds_s=bounds,
                ttft_s=first_id_s, first_text_s=first_text_s, last_id_s=last_id_s)


def summarize(rows):
    """Retain every attempt. Only complete, correct answers enter the bounds."""
    check(rows and all(r["outcome"] in ("correct","wrong","truncated") for r in rows), "outcome")
    ok = [r for r in rows if r["outcome"] == "correct"]
    bounds = [r["correct_stop_bounds_s"] for r in ok]
    def avg(group, key):
        return mean(r[key] for r in group) if group and all(r[key] is not None for r in group) else None
    return dict(requests=len(rows), correct=len(ok),
                wrong=sum(r["outcome"] == "wrong" for r in rows),
                truncated=sum(r["outcome"] == "truncated" for r in rows),
                fields_correct=sum(r["fields_correct"] for r in rows), fields_total=8*len(rows),
                mean_ttft_s=avg(rows, "ttft_s"), mean_first_text_s=avg(rows, "first_text_s"),
                mean_forced64_s=avg(rows, "last_id_s"), mean_correct_stop_s=avg(ok, "stop_s"),
                mean_correct_stop_bounds_s=([mean(x) for x in zip(*bounds)] if ok and all(bounds) else None),
                samples=sum(r["samples"] for r in rows), sampled_peak_gib=max(r["peak_gib"] for r in rows),
                swapout_pages=sum(r["swapout_pages"] for r in rows), records=rows)


def pinned(path, pin):
    data = path.read_bytes()
    check(sha256(data).hexdigest() == pin, "digest " + path.name)
    return data


def inputs():
    index = json.loads(pinned(BANK/"index.json", INDEX))
    def read(name):
        key = "records/" + name + ".json"
        return json.loads(pinned(BANK/"data"/key, index["files"][key]))
    plan = read("plan")
    reference = json.loads(pinned(BANK/"verified.json", index["report_sha256"]))
    check(index["study"]["pin"] == reference["plan"] == index["files"]["records/plan.json"], "plan")
    # Only load the sampler and clock verifiers. Leave capture paths and model imports unused.
    src = ROOT / "scripts/first_read"
    for name in ("schedule_verify.py", "backend_verify.py", "memory_samples.py"):
        pinned(src/name, plan["scripts"][name])
    v = runpy.run_path(str(src/"schedule_verify.py"))
    source = pinned(ROOT/"scripts/long_context.py", plan["parent_files"]["long_context.py"])
    functions = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
                 and n.name in ("records_for_seed", "score")]
    ns = dict(random=random, re=re)
    exec(compile(ast.Module(functions, []), "long_context.py", "exec"), ns)
    return plan, reference, {k:read(k) for k in plan["schedule"]}, v, ns["score"]


def numeric_text(prefix, skip_special_tokens):
    # The sealed streams contain ASCII digit IDs 15..24 and spaces. The
    # truncated 32K log additionally contains labels and punctuation. Preserve
    # each such boundary as a non-digit, non-space for the two scorer tests.
    labels = {25, 32, 34, 39, 47, 68, 273, 641, 2227, 2303, 33215, 68326, 76869, 85839}
    check(skip_special_tokens and all(15 <= i <= 24 or i == 220 or i in labels for i in prefix),
          "unsupported answer alphabet")
    return "".join(str(i-15) if 15 <= i <= 24 else " " if i == 220 else "#" for i in prefix)


def analyze(plan, reference, entries, v, score, *, decode=numeric_text):
    check(set(entries) == set(plan["schedule"]) and len(entries) == 20, "coverage")
    accum, witnesses, audits, previous = {}, {}, {}, (0, 0)
    for name in plan["schedule"]:
        task, arm, size, rep = name.split("-")
        audit = task == "audit"
        doc = "dictionary" if audit else task
        spec = plan["variants"][size][("audit-" if audit else "")+arm]
        entry = entries[name]
        r = entry["row"]
        seed = 523617013 + int(size) + 193*TASKS.index(doc)
        alias = ("core" if audit else "reference") if arm == "current" else "original"
        v["fields"](r, name, document=doc, n=int(size), seed=seed, arm=alias, completed=True,
                    binary_sha256=spec["binary"], settings=spec["settings"], cache_bits=4,
                    marker=NATIVE[size] if arm == "current" else [],
                    reused_tokens=0, swapouts_pages=0, active_count=64, before=entry["readiness"][-1])
        ids = r["token_ids"]
        check(len(ids) == 64 and v["helpers"]["digest"](ids) == r["tokens_sha256"], "ID stream")
        witness = (r["prompt_sha256"], ids)
        check(witnesses.setdefault((size, doc), witness) == witness, "prompt or ID join")
        grade = score(SimpleNamespace(decode=decode), ids, seed)
        v["fields"](r, name, **{k:grade[k] for k in ("correct_positions", "exact_answer")})
        check(all(v["positive"](r.get(k)) for k in ("ttft_s","first_text_s","decode_tps")), "clocks")
        previous, power, _ = v["clocks"](entry["clock"], r, name, previous)
        check(power == "AC Power", "AC")
        if audit:
            check(entry["samples"] is None and r["active_bytes"] == int(size)*46080 and
                  audits.setdefault(size, r["cache_sha256"]) == r["cache_sha256"], "dictionary audit")
            continue
        gap = v["trace"](entry["samples"], r, name)
        summary = reference["lengths"][size]
        check(r["ttft_s"] == summary["per_document_s"][arm][f"{doc}-{size}-{rep}"], "timing join")
        # Invert the CLI's entire first-to-last span, never a partial token count.
        end = round(1e9*(r["ttft_s"] + (len(ids)-1)/r["decode_tps"]))/1e9
        check(end > r["ttft_s"] and (len(ids)-1)/(end-r["ttft_s"]) == r["decode_tps"],
              "last callback does not reproduce the recorded rate")
        record = completion(ids, grade["exact_answer"], first_id_s=r["ttft_s"],
                            first_text_s=r["first_text_s"], last_id_s=end)
        record.update(name=name, prompt_sha256=r["prompt_sha256"], tokens_sha256=r["tokens_sha256"],
                      fields_correct=grade["correct_positions"], answer_ids=grade["answer_tokens"],
                      reused=r["reused_tokens"], marker=r["marker"], fallback_count=None,
                      forced_decode_tps=r["decode_tps"],
                      samples=len(entry["samples"]), max_sample_gap_s=gap, peak_gib=r["peak_gib"],
                      swapout_pages=r["swapouts_pages"])
        accum.setdefault((size, arm), []).append(record)
    lengths = {}
    for size, ref in reference["lengths"].items():
        lengths[size] = {}
        for arm in ARMS:
            result = summarize(accum[size, arm])
            check(result["requests"] == 4 and result["mean_ttft_s"] == ref["mean_s"][arm] and
                  result["sampled_peak_gib"] == ref["peak_gib"][arm] < 12 and
                  result["fields_correct"] == 2*ref["correct_fields_per_panel"], "AC denominators")
            result.update(build=plan["variants"][size][arm]["build"],
                          unique_documents=2, fields_per_panel=ref["correct_fields_per_panel"])
            lengths[size][arm] = result
    return dict(study="ac-02", index_sha256=INDEX, plan=reference["plan"], lengths=lengths,
                dictionary_audit_pairs=len(audits), forced_ids=64, natural_stop_clocks=False,
                full_visible_answer_clocks=False, fallback_counters=False)


def review():
    return analyze(*inputs())


if __name__ == "__main__":
    print(json.dumps(review(), indent=2, allow_nan=False))
