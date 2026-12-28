"""Join just the two published AC and K32 station questions, without a model."""
import ast
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import json
import random
import re
import runpy

ROOT = Path(__file__).resolve().parents[2]
BANK = ROOT / "docs/prefill/project-cycle2/evidence"
PINS = {"ac-02": "707b523d0452a67d4f7ccab635e695c47973cba2a57dca1d0a6f7ec0ee94bc0b",
        "k32-02": "94a76b8a8bdac96859684776123919b6c6cae624873c6fbfca2f17c38f1f606b"}
VIEWS = ("frozen", "raw_slot", "anywhere")
PCT = (3, 16, 30, 43, 57, 70, 84, 97)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def pinned(path, digest):
    data = path.read_bytes()
    check(sha256(data).hexdigest() == digest, "unregistered file " + path.name)
    return data


def package(bank, name, plan):
    root = bank / name
    index = json.loads(pinned(root / "index.json", PINS[name]))
    check(index["files"][plan] == index["study"]["pin"], "plan binding")

    def read(key):
        return json.loads(pinned(root / "data" / key, index["files"][key]))

    return read(plan), json.loads(pinned(root / "verified.json", index["report_sha256"])), read


def scorers(ac):
    # Load only the two pure functions of the frozen score source. Avoid its
    # Mac-specific top-level imports, generator I/O and benchmark entry point.
    src = pinned(ROOT / "scripts/long_context.py", ac["parent_files"]["long_context.py"])
    tree = ast.parse(src)
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name in ("records_for_seed", "score")]
    ns = dict(random=random, re=re)
    exec(compile(ast.Module(body=funcs, type_ignores=[]), "long_context.py", "exec"), ns)
    path = ROOT / "Research/ProjectRecoveryReview/review.py"
    pinned(path, "0b296aab760cce155f09cdebbf7afbbcd03dcb06948ecced2a0ce7c0dde8b6f5")
    return ns, runpy.run_path(str(path))


def grade(ns, rr, name, row, ids):
    digest = sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    check(len(ids) == 64 and digest == row["predictions_sha256"], "full predictions")
    seed = rr["SEEDS"][name]
    codes, _ = ns["records_for_seed"](seed)
    check(row["expected"] == dict(zip(rr["STATIONS"], codes)), "seeded answer key")

    def decode(prefix, skip_special_tokens):
        # Only visible text in the sealed report is used. Re-read ASCII digit
        # runs directly from the predictions before the first stop.
        end = len(prefix)
        check(skip_special_tokens and end == row["visible_ids"] and
              (ids[end] if end < len(ids) else None) == row["stop_id"], "first stop")
        digits = "".join(str(i - 15) if 15 <= i <= 24 else " " for i in prefix)
        check(digits.split() == row["raw_runs"], "digits through stop")
        return row["visible_text"]

    frozen = ns["score"](SimpleNamespace(decode=decode), ids, seed)
    view = rr["decompose"](name, row)
    check(frozen["correct_positions"] == view["frozen"] and frozen["exact_answer"] == view["exact"]
          and frozen["expected"] == [row["expected"][s["label"]] for s in view["slots"]],
          "original scorer")
    return view


def witness(row, variant, doc, seed, prompt, ids, score, digest):
    check((row["n"], row["document"], row["seed"], row["prompt_sha256"]) ==
          (32704, doc, seed, prompt), "different question")
    check(row["completed"] and row["active_count"] == 64 and row["token_ids"] == ids and
          row["tokens_sha256"] == digest, "different G64 predictions")
    check(row["binary_sha256"] == variant["binary"] and row["settings"] == variant["settings"]
          and row["cache_bits"] == 4 and row["cache_allocated_bytes"] == 33792 * 46080 and
          row["prefill_step"] == 2048 and row["reused_tokens"] == 0 and
          row["rope_scaling"] == dict(factor=4, original_max_position_embeddings=32768, rope_type="yarn"),
          "different control profile")
    check((row["correct_positions"], row["exact_answer"]) == (score["frozen"], score["exact"]),
          "different AC score")


def delta(pairs):
    return {key: [sum(a[key] for a, b in pairs), sum(b[key] for a, b in pairs),
                  sum(b[key] and not a[key] for a, b in pairs),
                  sum(a[key] and not b[key] for a, b in pairs)] for key in VIEWS}


def review(bank=BANK):
    ac, ac_report, read_ac = package(bank, "ac-02", "records/plan.json")
    k, k_report, read_k = package(bank, "k32-02", "plan.json")
    ns, rr = scorers(ac)
    cp = ac["checkpoint"]
    check(cp["inputs_sha256"] == k["inputs"] and cp["checkpoint_sha256"] == k["checkpoint"] and
          cp["execution"] == "qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-g64-v1",
          "checkpoint or execution")
    variants = ac["variants"]["32704"]
    check(variants["original"]["settings"] == {} and
          cp["binary_sha256"] == variants["original"]["binary"], "reference registration")
    pct = dict(zip(rr["STATIONS"], PCT))
    docs, fields = {}, []
    for doc, pair_index in (("dictionary", 5), ("logbook", 6)):
        pair = k_report["pairs"][pair_index]
        name = "archive_" + doc
        check((pair["n"], pair["name"]) == (32704, name), "case name")
        arms = {}
        for i in (2 * pair_index, 2 * pair_index + 1):
            job, raw = k["jobs"][i], read_k(f"{i}.result.json")
            group = job["group"]
            ref = group == 64
            score = pair["control" if ref else "candidate"]
            check((job["n"], job["name"], job["index"], score["group"]) == (32704, name, i, group)
                  and raw["kv_bits"] == 4 and raw["kv_group_size"] == (64 if ref else rr["GROUPS"])
                  and raw["kv_allocated_bytes"] == job["allocated"] == 33792 * (46080 if ref else 48640)
                  and raw["prefill"] == "mlx" and raw["prefill_step"] == 2048 and
                  raw["reused_tokens"] == raw["split_projections"] == raw["overlapped_attention"] == 0
                  and not raw["grouped_prefill"] and not raw["dense_prefill"] and not raw["split_prefill"],
                  "KV or prefill profile")
            ids = raw["token_ids"]
            arms[group] = grade(ns, rr, name, score, ids)
            digest = pair["control"]["predictions_sha256"]
            check(job["control"]["ids_sha256"] == digest, "registered G64 anchor")
            if ref:
                for role in ("original", "current"):
                    for rep in (1, 2):
                        row = read_ac(f"records/{doc}-{role}-32704-{rep}.json")["row"]
                        check((row["arm"] == "original" and row["marker"] == []) if role == "original"
                              else (row["arm"] == "reference" and row["marker"][:2] ==
                                    ["M5UNIFIED", "resident-fused"]), "AC route")
                        witness(row, variants[role], doc, rr["SEEDS"][name], job["prompt_file_sha256"],
                                ids, arms[group], digest)
        check(k["jobs"][2*pair_index]["prompt_file_sha256"] == k["jobs"][2*pair_index+1]["prompt_file_sha256"],
              "arm prompt drift")
        a, b = arms[64], arms["k32"]
        slots = list(zip(a.pop("slots"), b.pop("slots")))
        check(len(slots) == 8 and all(x["label"] == y["label"] for x, y in slots), "slot join")
        check(pair["gained"] == [x["label"] for x, y in slots if y["frozen"] and not x["frozen"]]
              and pair["lost"] == [x["label"] for x, y in slots if x["frozen"] and not y["frozen"]],
              "changed official delta")
        fields.extend(slots)
        docs[doc] = dict(g64=a, k32=b, prompt_sha256=job["prompt_file_sha256"],
                         g64_predictions_sha256=digest, delta=delta(slots), facts=[
            dict(label=x["label"], filler_pct=pct[x["label"]], slot=x["slot"],
                 g64=[x[key] for key in VIEWS], k32=[y[key] for key in VIEWS]) for x, y in slots])
    check(delta(fields)["frozen"][0] == ac_report["lengths"]["32704"]["correct_fields_per_panel"],
          "AC denominator")
    regions = {k: delta([(x, y) for x, y in fields if lo <= pct[x["label"]] <= hi])
               for k, lo, hi in (("early", 3, 30), ("middle", 43, 57), ("late", 70, 97))}
    return dict(documents=docs, all=delta(fields), regions=regions)


if __name__ == "__main__":
    result = review()
    print("Each view shows G64 / K32 / gained / lost")
    print("sample       positional    numeric slot  anywhere")
    for key, vals in [(k, v["delta"]) for k, v in result["documents"].items()] + [
            ("all", result["all"]), *result["regions"].items()]:
        print(f"{key:12}", "  ".join("/".join(map(str, vals[v])).ljust(12) for v in VIEWS).rstrip())
    print("case         arm    pre-stop IDs   stop    format   exact")
    for doc, obs in result["documents"].items():
        for arm in ("g64", "k32"):
            a = obs[arm]
            print(f"{doc:12} {arm:6} {a['visible_ids']:12}   {str(a['stop_id']):7} "
                  f"{str(a['well_formed']):8} {a['exact']}")
    print("First-stop content changes, with source filler percentage and requested slot")
    for doc, obs in result["documents"].items():
        for field in obs["facts"]:
            old, new = field["g64"], field["k32"]
            if old[2] != new[2]:
                kind = "newly present" if new[2] else "lost"
            elif old[0] != new[0] and new[0]:
                kind = "already in raw slot" if old[1] else "already elsewhere"
            elif not new[2]:
                kind = "absent from both"
            else:
                continue
            print(f"{doc:12} {field['label']:6} {field['filler_pct']:2}%  #{field['slot']}  {kind}")
