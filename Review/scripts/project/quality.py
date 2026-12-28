"""CPU-only registration and scoring for a fixed-length, 32K wording comparison."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import sys


HERE = Path(__file__).resolve().parent
DOCS = HERE.parents[1]/"docs/prefill"
REGISTERED = DOCS/"project-quality/manifest.json"
ORIGINAL = DOCS/"scheduling/m5/original"
WORK = runpy.run_path(str(HERE/"workload.py"))
check = WORK["check"]
parse, fields = (WORK["prior"]["helpers"][k] for k in ("parse", "fields"))
SOURCE = HERE.parent/"long_context.py"
SOURCE_PIN = "e4e83ff8fca7316e485ee8a4aabc7b63792a5bed5e3f88950effffa0ec306234"
check(sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_PIN, "changed generator or scorer")
prior = runpy.run_path(str(SOURCE))
stamp = prior["compare"]["fingerprint"]
N, LIMIT = 32704, 64
BASELINE = ". Reply with only the eight numbers separated by spaces."
REVISION = ". Output six-digit codes with spaces. No labels."
END = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
ANCHORS = {"dictionary": "c5ba3438af4e91efabf8071c271be4f817ec02cdfaac2fe8f6d95bc3a436a678",
           "logbook": "44674db0d46a0c7fc81ea5dff35416500d5bb81169a8ee28a4bb99c14bcbd3b9"}
PAIRS = (("archive", "dictionary", 523649717, False),
         ("archive", "logbook", 523649910, True),
         ("held_out", "dictionary", 731938404, True),
         ("held_out", "logbook", 731938597, False))


def render(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()


def anchor(document):
    raw = (ORIGINAL/f"{document}-original-{N}.json").read_bytes()
    check(sha256(raw).hexdigest() == ANCHORS[document], "changed archive " + document)
    return parse(raw)


def generate(tok):
    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids

    # The old generator sends the dictionary filler to the tokenizer as one string.
    # Intercept only that span for the held-out dictionary. Keep the generator's
    # exact ordering, cut positions and every token of both archived documents.
    words = [w for w in Path("/usr/share/dict/web2").read_text().splitlines()
             if w.isascii() and w.isalpha() and w.islower() and 5 <= len(w) <= 12]
    cut = N//2
    first, rest = words[:cut], words[cut:2*cut]
    check(len(rest) == cut and not set(first).intersection(rest), "dictionary vocabulary overlap")

    class NewWords:
        used = 0

        def encode(self, text, **kwargs):
            if text == "\n".join(first):
                self.used += 1
                text = "\n".join(rest)
            return tok.encode(text, **kwargs)

    filler = NewWords()
    tail, suffix = ids(BASELINE+END), ids(REVISION+END)
    check(len(tail) == len(suffix) and tail[11:] == suffix[11:] == ids(END), "unbalanced instructions")
    facts, orders, prompts, jobs = set(), set(), {}, []
    for split, doc, seed, reverse in PAIRS:
        source = filler if split == "held_out" and doc == "dictionary" else tok
        base, positions = prior["prompt"](source, N, seed, document=doc)
        codes, order = prior["records_for_seed"](seed)
        check(order not in orders and not facts.intersection(codes), "overlap in station codes or request order")
        facts.update(codes)
        orders.add(order)
        check(len(ids(" ".join(codes[j] for j in order))) == 55 and base[-len(tail):] == tail,
              "wrong expected length or question")
        for pos, name, code in zip(positions, prior["NAMES"], codes, strict=True):
            record = ids(f"\n[Station {name}] code = {code}\n")
            check(base[pos:pos+len(record)] == record, "changed source record")
        if split == "archive":
            ref = anchor(doc)
            fields(ref, doc, seed=seed, prompt_sha256=stamp(base), tokens_sha256=stamp(ref["token_ids"]),
                   active_count=64, completed=True, reused_tokens=0)
        revised = base[:-len(tail)] + suffix
        for arm in (("revised","original") if reverse else ("original","revised")):
            k = len(jobs)
            prompt = base if arm == "original" else revised
            prompts[f"{k:02}.ids.json"] = json.dumps(prompt, separators=(",", ":")).encode()
            jobs.append(dict(index=k, split=split, document=doc, seed=seed, arm=arm, record_starts=positions,
                             request_order=[prior["NAMES"][j] for j in order], prompt_sha256=stamp(prompt)))
    check(filler.used == 1 and len({r["prompt_sha256"] for r in jobs}) == len(jobs), "unseen document drift")
    manifest = dict(schema=1, generator_and_scorer_sha256=SOURCE_PIN, archived_sha256=ANCHORS,
                    profile=WORK["prior"]["PROFILE"], prompt_length=N, forced_predictions=LIMIT,
                    answer_ids=55, original=BASELINE, revised=REVISION, instruction_start=N-len(tail),
                    instruction_ids=11, selection="Held-out exact answers and original field counts only",
                    jobs=jobs)
    return manifest, prompts


def registered(tok):
    plan, prompts = generate(tok)
    raw = REGISTERED.read_bytes()
    check(raw == render(plan), "frozen quality manifest drift")
    return plan, prompts, raw


def prepare(folder, tok):
    plan, prompts, raw = registered(tok)
    folder.mkdir(parents=True, exist_ok=False)
    for name, data in {**prompts, "manifest.json": raw}.items():
        with (folder/name).open("xb") as f:
            f.write(data)
    return dict(manifest_sha256=sha256(raw).hexdigest(), jobs=len(plan["jobs"]))


def diagnose(tok, predicted, job):
    check(type(predicted) is list and len(predicted) == LIMIT and
          all(type(x) is int and 0 <= x < 151936 for x in predicted), "expected 64 model IDs")
    # Never alter the official six-digit extraction or exact-answer check.
    old = prior["score"](tok, predicted, job["seed"])
    answer, expected = old["answer"], old["expected"]
    runs = re.findall("[0-9]+", answer)
    at_limit = old["answer_tokens"] == LIMIT
    valid_shape = bool(re.fullmatch(r"[0-9]{6}(?:\s+[0-9]{6}){7}", answer))
    slots = []
    for j, (station, target) in enumerate(zip(job["request_order"], expected, strict=True)):
        offset = job["record_starts"][prior["NAMES"].index(station)]
        zone = ("beginning", "middle", "end")[3*offset//N]
        seen = runs[j] if j < len(runs) else None
        if seen is None:
            kind = "absent"
        elif seen == target:
            kind = "correct"
        elif len(seen) != 6:
            prefix = at_limit and j == len(runs)-1 and answer.endswith(seen) and target.startswith(seen)
            kind = "unfinished_prefix" if prefix else "malformed"
        else:
            kind = "other_station" if seen in expected else "unknown_code"
        slots.append(dict(station=station, zone=zone, expected=target, observed=seen, kind=kind))
    return dict(correct_positions=old["correct_positions"], exact_answer=old["exact_answer"],
                visible_ids=old["answer_tokens"], reached_limit=at_limit, well_formed=valid_shape,
                includes_labels=bool(re.search(r"[A-Za-z]+\s*:", answer)), extra_runs=len(runs[8:]),
                slots=slots)


def summary(rows):
    slots = [s for row in rows for s in row["slots"]]
    return dict(documents=len(rows), fields=len(slots),
                correct_positions=sum(r["correct_positions"] for r in rows),
                exact_documents=sum(r["exact_answer"] for r in rows),
                well_formed=sum(r["well_formed"] for r in rows),
                limit_reached=sum(r["reached_limit"] for r in rows),
                diagnostic_counts=dict(Counter(s["kind"] for s in slots)),
                by_source_position={zone: dict(Counter(s["kind"] for s in slots if s["zone"] == zone))
                                    for zone in ("beginning", "middle", "end")})


def score(folder, tok):
    plan, prompts, raw = registered(tok)
    check((folder/"manifest.json").read_bytes() == raw, "changed measurement manifest")
    check({p.name for p in folder.glob("*.ids.json")} == prompts.keys(), "incomplete inputs")
    check({p.name for p in folder.glob("*.result.json")} ==
          {k.replace(".ids.", ".result.") for k in prompts}, "incomplete or extra results")
    rows = []
    for job in plan["jobs"]:
        name = f"{job['index']:02}"
        path = name+".ids.json"
        check((folder/path).read_bytes() == prompts[path], "changed stimulus " + name)
        output = (folder/(name+".result.json")).read_bytes()
        result = parse(output)
        fields(result, name, engine="oscilla-cpp-metal", prefill="mlx", kv_bits=4, dense_prefill=False,
               split_prefill=False, grouped_prefill=False, prefill_step=2048, reused_tokens=0,
               split_projections=0, overlapped_attention=0, prompt_ids=parse(prompts[path]))
        check("independent" not in result and "follow_up" not in result, "multiple requests in one probe")
        ids = result["token_ids"]
        values = diagnose(tok, ids, job)
        if job["split"] == "archive" and job["arm"] == "original":
            ref = anchor(job["document"])
            fields(ref, "archived control drift", token_ids=ids, correct_positions=values["correct_positions"],
                   exact_answer=values["exact_answer"])
        rows.append(dict(index=job["index"], split=job["split"], document=job["document"], arm=job["arm"],
                         output_sha256=sha256(output).hexdigest(), tokens_sha256=stamp(ids), **values))
    groups = {split: {arm: summary([r for r in rows if r["split"] == split and r["arm"] == arm])
                      for arm in ("original", "revised")} for split in ("archive", "held_out")}
    a, b = groups["held_out"]["original"], groups["held_out"]["revised"]
    gains = {k: b[k]-a[k] for k in ("exact_documents", "correct_positions")}
    advance = all(v >= 0 for v in gains.values()) and any(v > 0 for v in gains.values())
    return dict(manifest_sha256=sha256(raw).hexdigest(), anchor_matched_ids=128, groups=groups,
                held_out_delta=gains, decision="confirm_on_more_documents" if advance else "retain_original",
                trials=rows, scope="Quality only. Eight forced 64-ID trials. The primary outcomes use the frozen "
                "scorer. Diagnostic slots count all digit runs in sequence, including malformed runs. "
                "Two unseen documents cannot establish generalization or isolate an internal cause.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "score"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    try:
        tokenizer = WORK["tokenizer"](args.tokenizer)
        data = (prepare if args.action == "prepare" else score)(args.folder, tokenizer)
    except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError) as exc:
        sys.exit("INVALID  " + str(exc))
    print(json.dumps(data, indent=2, allow_nan=False))
