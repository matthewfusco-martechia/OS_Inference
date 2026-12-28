"""Offline replay for the separate, short Qwen3 synthetic quality study."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy


HERE = Path(__file__).resolve().parent
support = runpy.run_path(str(HERE / "support.py"))
parse, check, compact = (support[k] for k in ("parse", "check", "compact"))
MANIFEST = HERE.parents[1] / "docs/prefill/project-heldout/manifest.json"
PIN = "761dac1e9fc1fa74aa86268346baeed6a56fdbdaa7cf313ebc99e2457857d21a"
LIMIT = 96


def digest(raw):
    return sha256(raw).hexdigest()


def manifest():
    raw = MANIFEST.read_bytes()
    check(digest(raw) == PIN, "changed held-out registration")
    plan = parse(raw)
    check(plan["forced_greedy_ids"] == LIMIT and len(plan["cases"]) == 6, "invalid schedule")
    for job in plan["cases"]:
        ids = job["prompt_ids"]
        check(0 < len(ids) < 2048 and digest(compact(ids).encode()) == job["prompt_sha256"], "prompt drift")
    return plan


def tokenizer(plan, path):
    raw = path.read_bytes()
    check(digest(raw) == plan["tokenizer_sha256"], "wrong tokenizer")
    tok = support["replay_tokenizer"](raw)
    for job in plan["cases"]:
        check(tok.encode(job["prompt"], add_special_tokens=False).ids == job["prompt_ids"],
              "prepared token IDs disagree with fixture")
    return tok


def header(plan, candidate_sha256=None):
    stock = plan["stock_sha256"]
    if candidate_sha256 is not None:
        check(re.fullmatch("[0-9a-f]{64}", candidate_sha256) and candidate_sha256 not in (stock, "0"*64),
              "expected a separately pinned candidate")
    return dict(schema=1, arm="stock" if candidate_sha256 is None else "candidate",
                binary_sha256=candidate_sha256 or stock, manifest_sha256=PIN,
                checkpoint_sha256=plan["checkpoint_sha256"])


def validate(job, row):
    ids = row["token_ids"]
    check(type(ids) is list and len(ids) == LIMIT and
          all(type(v) is int and 0 <= v < 151936 for v in ids), "invalid prediction sequence")
    pitch = ((len(job["prompt_ids"]) + LIMIT + 1024 + 511)//512)*512
    expected = dict(case=job["name"], prompt_ids=job["prompt_ids"], token_ids=ids,
                    engine="oscilla-cpp-metal", prefill="mlx", prefill_step=2048,
                    dense_prefill=False, split_prefill=False, grouped_prefill=False,
                    split_projections=0, overlapped_attention=0, reused_tokens=0, kv_bits=4,
                    kv_allocated_bytes=pitch*46080)
    check(compact(row) == compact(expected), "unexpected request or backend for " + job["name"])
    return ids


def score(tok, job, ids):
    # Never evaluate generated code, invoke a tool or use the CLI's full text.
    end = next((i for i, v in enumerate(ids) if v in (151643, 151645)), LIMIT)
    prefix = ids[:end]
    cut = prefix.index(151668)+1 if job["thinking"] and 151668 in prefix else 0
    hidden = prefix[:cut-1] if cut else prefix if job["thinking"] else []
    body = prefix[cut:] if cut or not job["thinking"] else []
    unexpected = any(v >= 151643 for v in hidden + body)
    answer = tok.decode(body, skip_special_tokens=False).strip(" \t\r\n")
    if not answer:
        outcome = "truncated_without_visible" if end == LIMIT else "stopped_without_visible"
    elif end == LIMIT:
        outcome = "truncated_with_visible"
    elif unexpected:
        outcome = "unexpected_control"
    elif job["scoring"] == "typed_json":
        try:
            # Canonical JSON preserves boolean, integer, float and string distinctions.
            outcome = "exact" if compact(parse(answer)) == compact(job["expected"]) else "wrong_arguments"
        except (ValueError, RecursionError):
            outcome = "malformed_json"
    else:
        outcome = "exact" if answer == job["expected"] else "wrong_text"
    return dict(outcome=outcome, exact=outcome == "exact", visible=bool(answer),
                answer_sha256=digest(answer.encode()), thinking_ids=len(hidden),
                thinking_closed=bool(cut) if job["thinking"] else None, unexpected_control=unexpected,
                reached_limit=end == LIMIT, stop_index=None if end == LIMIT else end,
                prediction_sha256=digest(compact(ids).encode()))


def arm(plan, tok, path, pin, candidate_sha256=None):
    raw = path.read_bytes()
    check(digest(raw) == pin, "wrong result pin")
    rows = [parse(line) for line in raw.splitlines()]
    check(len(rows) == 1+len(plan["cases"]), "missing or extra trial")
    check(compact(rows[0]) == compact(header(plan, candidate_sha256)), "unregistered run")
    outcomes, streams = {}, {}
    for job, row in zip(plan["cases"], rows[1:], strict=True):
        ids = validate(job, row)
        streams[job["name"]] = ids
        outcomes[job["name"]] = score(tok, job, ids)
    return dict(binary_sha256=rows[0]["binary_sha256"], results_sha256=pin,
                exact=sum(r["exact"] for r in outcomes.values()), total=len(outcomes),
                no_visible=sum(not r["visible"] for r in outcomes.values()),
                truncated_without_visible=sum(r["outcome"] == "truncated_without_visible" for r in outcomes.values()),
                cases=outcomes), streams


def replay(stock, pin, tokenizer_path, candidate=None, candidate_pin=None, candidate_sha256=None):
    supplied = [v is not None for v in (candidate, candidate_pin, candidate_sha256)]
    check(all(supplied) or not any(supplied), "candidate requires a file, result pin and binary pin")
    plan = manifest()
    tok = tokenizer(plan, tokenizer_path)
    ref, a = arm(plan, tok, stock, pin)
    result = dict(manifest_sha256=PIN, stock=ref, forced_ids_per_case=LIMIT,
                  scope="Five synthetic tasks. One reasoning question has two templates. Quality only.")
    if all(supplied):
        trial, b = arm(plan, tok, candidate, candidate_pin, candidate_sha256)
        result["candidate"] = trial
        changes = {}
        for name in a:
            wrong = [i for i, (x, y) in enumerate(zip(a[name], b[name], strict=True)) if x != y]
            before, after = ref["cases"][name], trial["cases"][name]
            changes[name] = dict(matching_ids=LIMIT-len(wrong), first_difference=wrong[0] if wrong else None,
                                 same_visible=before["answer_sha256"] == after["answer_sha256"],
                                 lost_exact=before["exact"] and not after["exact"])
        result["comparison"] = dict(matching_ids=sum(r["matching_ids"] for r in changes.values()),
                                    total_ids=LIMIT*len(changes), exact_delta=trial["exact"]-ref["exact"],
                                    regressions=[k for k, r in changes.items() if r["lost_exact"]], cases=changes)
    return result


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("stock", type=Path)
    p.add_argument("--pin", required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--candidate", type=Path)
    p.add_argument("--candidate-pin")
    p.add_argument("--candidate-sha256")
    args = p.parse_args()
    try:
        report = replay(args.stock, args.pin, args.tokenizer, args.candidate, args.candidate_pin, args.candidate_sha256)
    except support["Invalid"] as error:
        raise SystemExit(str(error)) from None
    except (ValueError, KeyError, TypeError, OSError, RecursionError):
        raise SystemExit("Unable to replay the registered short study") from None
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
