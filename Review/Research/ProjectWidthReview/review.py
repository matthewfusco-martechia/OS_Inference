"""Supplement sealed catalog replay. Opens only explicitly pinned studies, without a model."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import mean

ROOT = Path(__file__).resolve().parents[2] / "docs/prefill/project-cycle2/evidence/k32-02"
INDEX = "94a76b8a8bdac96859684776123919b6c6cae624873c6fbfca2f17c38f1f606b"
ACTIVE = "e8cb845763b58f2f78758d12436a119219ee13ba37de9c0063b2e28de2b8b3de"
FAST = "ef211da71b490b0f26e3e89410e8a28bcd00e2baa56d670b05d479ceaf718976"
NATIVE = dict(g64="553e79b2b975579cdbbec596a5957292910d0733ffbff9a7fca17c4d6c954024",
              k32="9c55e2dd7129c628973b0236fa9281e5bcbb969107b5ca23b4cd989fdcd688c5")
KINDS = dict(screen="selective", repeat="repeat", active="active-kv", fast="fast-k32", native="native-width")
# Each index selects a K32-02 row, including its precise arithmetic profile, input and original 64 IDs.
ORDER = dict(screen=list(range(18)), repeat=[i ^ 1 for i in range(18)], active=[1, 3, 3, 1],
             fast=[14, 14, 4, 4, 12, 12, 11, 11] * 2, native=[i ^ 1 for i in range(2, 18)])
K32 = {"key": 32, "value": 64}
PITCH = {8192: 9728, 32704: 33792}


def need(value, message):
    if not value:
        raise ValueError(message)


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def digest(raw):
    return sha256(raw).hexdigest()


def fields(obj, **expected):
    for k, v in expected.items():
        need(k in obj and encode(obj[k]) == encode(v), "different " + k)


def load(kind, path, index_sha):
    """Check public file linkage before using each already replayed package."""
    root = Path(path)
    need(not root.is_symlink() and not (root / "data").is_symlink(), "linked archive")

    def read(name, pin):
        p = root / name
        need(not p.is_symlink() and p.is_file() and p.stat().st_size < 2**21, "missing or unbounded record")
        raw = p.read_bytes()
        need(digest(raw) == pin, "changed " + name)
        return json.loads(raw)

    index = read("index.json", index_sha)
    files, meta = index["files"], index["study"]
    count = len(ORDER[kind])
    expected = {f"{i:02}.{s}.json" for i in range(count) for s in ("attempt", "result", "trace")}
    need(set(files) == expected | {"plan.json"}, "unexpected archive membership")
    fields(meta, kind=KINDS[kind], stopped=False, pin=files["plan.json"], evidence=digest(encode(files) + b"\n"))
    report = read("verified.json", index["report_sha256"])
    fields(report, plan_sha256=meta["pin"], evidence_sha256=meta["evidence"], processes=count,
           failures=[], partial=False, release_qualified=False)
    fields(report, **({"same_profile_repeatable": True} if kind == "active" else {"complete": True}))
    plan = read("data/plan.json", meta["pin"])
    rows = []
    previous = meta["pin"]
    for i in range(count):
        a, b, c = [f"{i:02}.{k}.json" for k in ("attempt", "result", "trace")]
        attempt, row, trace = [read("data/" + f, files[f]) for f in (a, b, c)]
        fields(attempt, index=i, plan=meta["pin"], previous=previous)
        # Trace binds the original stdout. The index separately binds the redacted copy.
        fields(trace, index=i, previous_sha256=previous)
        need(re.fullmatch("[0-9a-f]{64}", trace["result_sha256"]), "missing stdout receipt")
        rows.append((row, trace))
        previous = files[c]
    return plan, report, rows


def registration(kind, study, screen):
    plan, report, _ = study
    old, first, _ = screen
    fields(plan, **{k: old[k] for k in ("host", "checkpoint", "inputs")})
    pin, receipt = first["plan_sha256"], first["evidence_sha256"]
    if kind == "repeat":
        fields(plan, first_pin=pin, first_evidence=receipt, registered_cli=old["registered_cli"],
               stage=old["stage"], objects=old["objects"], groups=K32, profile="k32")
        fields(report, first_plan=pin, first_evidence=receipt, forced_ids_checked_against_first=1152)
    elif kind != "screen":
        fields(plan["screen"], plan=pin, evidence=receipt, rows_bound=18)
        fields(report, prior=plan["screen"])
        objects = plan["objects"]
        fields(old["build_inputs"], k32=digest(encode(dict(objects=objects, stage=old["stage"]["k32"])) + b"\n"))
        if kind == "native":
            fields(plan, stage=NATIVE, fast_parent=FAST)
            fields(plan["screen"], executables=old["registered_cli"], rows_replayed=18)
        else:
            fields(plan["screen"], executable=old["registered_cli"]["k32"],
                   rows_replayed=[0, 1, 2, 3] if kind == "active" else [4, 5, 10, 11, 12, 13, 14, 15])
            if kind == "active":
                fields(plan, profile="k32", groups=K32, stage=ACTIVE)
                fields(report, profile="k32", groups=K32, executable=plan["registered_cli"]["k32"])
            else:
                fields(plan, stage=FAST, stage_parent=old["stage"]["k32"])
    need(len(plan["jobs"]) == len(ORDER[kind]), "incomplete schedule")


def active(proof, checkpoint, prompt, n):
    """Rebuild salted roots from observed plane hashes. No cache bytes are archived."""
    fields(proof, schema=1, profile="k32", key=32, value=64, checkpoint=checkpoint,
           prompt_sha256=prompt, pitch=PITCH[n])
    roots, seen = [], set()
    for stage, rows in (("prefill", n), ("final", n + 63)):
        record = proof[stage]
        planes = record["planes"]
        need(len(planes) == 240 and all(re.fullmatch("[0-9a-f]{64}", p) and p != "0"*64 for p in planes)
             and len(set(planes)) == 240 and seen.isdisjoint(planes), "missing or reused planes")
        seen.update(planes)
        prefix = f"oscilla-kv-v1|{checkpoint}|{prompt}|{n}|{rows}|40|8|4|32|64\nroot\n"
        roots.append(digest((prefix + "\n".join(planes) + "\n").encode()))
        fields(record, active_tokens=rows, active_bytes=rows * 48640, sha256=roots[-1])
    fields(proof, prefix_after_decode=roots[0])
    return dict(prompt_rows=n, final_rows=n+63, active_bytes=(n+63)*48640,
                prefill_sha256=roots[0], final_sha256=roots[1])


def route(kind, i, job, trace, row, prompt, n, group):
    if kind == "active":
        fields(row, native_active_rows=n+63)
        need("route" not in trace, "unexpected route")
        return row["active_kv"]
    need("active_kv" not in row, "unregistered cache")
    if kind not in ("native", "fast"):
        need("route" not in trace, "unexpected route")
        return None
    info = trace["route"]
    audit = kind == "fast" and i < 8
    if kind == "fast":
        arm = ("reference", "native")[(i + i//2 + i//8) % 2]
        fields(job, arm=arm, audit=audit, env=dict(OS_FAST_K32=arm, OS_FAST_K32_AUDIT=str(int(audit))))
        prefix = b"M5_K32 "
    else:
        arm = "native"
        profile = "g64" if group == 64 else "k32"
        fields(job, arm=profile, env={"OS_NATIVE_WIDTH": profile})
        fields(info, profile=profile)
        prefix = b"M5_WIDTHS "
    flag = int(arm == "native")
    fields(info, schema=1, arm=arm, audit=audit, n=n, reused=0, limit=64, width=2044, chunks=16,
           pitch=PITCH[n], kg=64 if group == 64 else 32, vg=64, active=n+63, appends=680,
           projections=3120*flag, tails=195*flag, histories=585*flag, history_tails=39*flag,
           fused=624*flag, prompt_sha256=prompt)
    fields(trace, exit_code=0, stderr_sha256=digest(prefix + encode(info) + b"\n"))
    need(audit == (info["active_kv"] is not None), "unobserved or unexpected cache")
    return info["active_kv"]


def output(kind, i, prior, row, report, screen, proof, job, peak):
    _, old, history = screen
    original, t = history[prior]
    ids = row["token_ids"]
    need(len(ids) == 64 and all(type(x) is int and 0 <= x < 151936 for x in ids), "invalid IDs")
    end = next((j+1 for j, x in enumerate(original["token_ids"]) if x in (151643, 151645)), 64)
    need(ids[:end] == original["token_ids"][:end], "changed through first stop")
    need(ids[end:] == original["token_ids"][end:], "changed after first stop")
    stamp = digest(encode(ids))
    side = "control" if row["kv_group_size"] == 64 else "candidate"
    anchor = old["pairs"][prior//2][side]
    fields(anchor, predictions_sha256=stamp)
    if kind in ("screen", "repeat"):
        fields(report["pairs"][i//2], name=job["name"], n=job["n"])
        score = report["pairs"][i//2][side]
        fields(score, **{k: anchor[k] for k in ("group", "fields", "raw_slot_correct", "exact", "format_ok",
                       "predictions_sha256", "stopped", "visible_ids", "stop_id", "correct_positions")})
    else:
        score = report["rows"][i]
        fields(score, index=i, ids_sha256=stamp)
        if kind == "active":
            fields(job, prior=dict(index=prior, output=t["result_sha256"], ids=stamp))
            fields(score, first_changed_id=None, prompt_sha256=screen[0]["jobs"][prior]["prompt_file_sha256"],
                   prior=dict(index=prior, output=t["result_sha256"], ids=stamp), **proof)
        else:
            fields(job["prior"], index=prior)
            fields(job["prior"]["score"], ids_sha256=stamp, through_stop_sha256=digest(encode(ids[:end])))
            fields(score, arm=job["arm"], case=job["name"], prior_index=prior, matched_anchor=True, matched_through_stop=True,
                   matching_ids=64, failures=[], through_stop_sha256=digest(encode(ids[:end])),
                   stop_id=anchor["stop_id"], visible_ids=anchor["visible_ids"], strict=anchor["exact"],
                   fields=anchor["fields"], raw_slots=anchor["raw_slot_correct"], correct=anchor["correct_positions"])
            if kind == "fast":
                fields(job["prior"], result=t["result_sha256"])
                fields(score, audit=i < 8, cache=proof)
    fields(score, sampled_peak_gib=peak / (1 << 30))
    if proof is None:
        fields(score, ttft_s=row["ttft_s"], forced_completion_s=row["ttft_s"]+63/row["decode_tps"])
    return end


def timing(timed):
    """Ratio of means separately by length and comparator. Never sum across studies."""
    summary = {}
    for n in sorted({r[0] for r in timed}):
        rows = [r for r in timed if r[0] == n]
        result = {}
        for k, label in enumerate(("ttft", "forced_64"), 3):
            pairs = [sorted(rows[j:j+2], key=lambda v: v[1]) for j in range(0, len(rows), 2)]
            need(all(a[1] == 0 and b[1] == 1 and a[2] == b[2] for a, b in pairs), "unmatched timing pair")
            changes = [b[k] - a[k] for a, b in pairs]
            result[label] = dict(pairs=len(pairs), wins=sum(x < 0 for x in changes),
                                 delta_pct=100*(mean(b[k] for _, b in pairs)/mean(a[k] for a, _ in pairs)-1))
        summary[str(n)] = result
    return summary


def audit(kind, study, screen):
    registration(kind, study, screen)
    p, r, rows = study
    caches, timed = {}, []
    through, peak = 0, 0
    last = screen[2][-1][1]
    end_ns = 0 if kind == "screen" else last["spawn_ns"] + round(last["wall_s"]*1e9)
    for i, (j, (row, t), prior) in enumerate(zip(p["jobs"], rows, ORDER[kind], strict=True)):
        source = screen[0]["jobs"][prior]
        n, prompt, group = (source[k] for k in ("n", "prompt_file_sha256", "group"))
        case = f"baseline_{i}" if kind == "active" else source["name"]
        alloc = PITCH[n]*(46080 if group == 64 else 48640)
        fields(j, index=i, group=group, n=n, name=case, prompt_file_sha256=prompt, allocated=alloc,
               command=["probe", case+".ids.json", "--kv-bits", "4", "--max-tokens", "64"])
        binary = p["binary"] if kind == "fast" else p["registered_cli"][j["arm"] if kind == "native" else str(group)]
        fields(t, binary_sha256=binary, checkpoint_sha256=p["checkpoint"], command=j["command"],
               preflight_swapouts=0, swapouts=0, power_start="AC Power", power_end="AC Power")
        need(t["spawn_ns"] > end_ns and t["wall_s"] > 0 and 0 < t["sampled_peak_bytes"] < 12 << 30,
             "overlap or resource limit")
        end_ns = t["spawn_ns"] + round(t["wall_s"]*1e9)
        peak = max(peak, t["sampled_peak_bytes"])
        fields(row, kv_bits=4, kv_group_size=64 if group == 64 else K32,
               kv_allocated_bytes=alloc, reused_tokens=0, prompt_ids=None, text=None)
        proof = route(kind, i, j, t, row, prompt, n, group)
        record = None
        if proof is not None:
            record = active(proof, p["checkpoint"], prompt, n)
            caches.setdefault((prompt, n), []).append(proof)
        else:
            side = j["arm"] == "native" if kind == "fast" else group == "k32"
            a, b = row["ttft_s"], row["decode_tps"]
            need(all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in (a, b)), "invalid clock")
            timed.append((n, int(side), prompt, a, a+63/b))
        through += output(kind, i, prior, row, r, screen, record, j, t["sampled_peak_bytes"])
    for observations in caches.values():
        need(len(observations) == 2 and observations[0] == observations[1], "different observed KV planes")
    need(len(caches) == {"active": 2, "fast": 4}.get(kind, 0), "wrong number of audit pairs")
    clocks = timing(timed)
    return dict(processes=len(rows), ids_through_first_stop_or_limit=through, ids_after_stop=len(rows)*64-through,
                active_pairs=len(caches), peak_gib=peak/(1<<30), timing=clocks), caches


def original_pairs(screen):
    """Count each published task once. Never count a repeat as another answer."""
    _, report, rows = screen
    output = {}
    for i, pair in enumerate(report["pairs"]):
        a, b = (rows[j][0]["token_ids"] for j in (2*i, 2*i+1))
        first = next((j for j in range(64) if a[j] != b[j]), 64)
        end = next((j for j in range(first) if a[j] in (151643, 151645)), 64)
        category = "identical" if first == 64 else "only_after_stop" if end < first else "through_stop_or_limit"
        data = output.setdefault(str(pair["n"]), dict(identical=0, only_after_stop=0, through_stop_or_limit=0,
                                 total_fields=0, g64_fields=0, k32_fields=0, g64_strict=0, k32_strict=0))
        data[category] += 1
        data["total_fields"] += len(pair["control"]["fields"])
        for key, label in (("control", "g64"), ("candidate", "k32")):
            data[label+"_fields"] += sum(pair[key]["fields"].values())
            data[label+"_strict"] += int(pair[key]["exact"])
    return output


def review(root=ROOT, *, repeat=None, active=None, fast=None, native=None):
    screen = load("screen", root, INDEX)
    packages = dict(repeat=repeat, active=active, fast=fast, native=native)
    result, observed = {}, set()
    result["screen"], _ = audit("screen", screen, screen)
    result["original_pairs"] = original_pairs(screen)
    binaries = set(screen[0]["registered_cli"].values())
    for kind, location in packages.items():
        if location is None:
            result[kind] = None
            continue
        study = load(kind, *location)
        result[kind], states = audit(kind, study, screen)
        need(observed.isdisjoint(states), "unexpected shared KV domain")
        observed.update(states)
        if kind != "repeat":
            p = study[0]
            new = [p["binary"]] if kind == "fast" else list(p["registered_cli"].values())
            need(len(new) == len(set(new)) and binaries.isdisjoint(new), "reused diagnostic executable")
            binaries.update(new)
    result["original_no_mean_loss_both_lengths"] = all(
        v["delta_pct"] <= 0 for n in result["screen"]["timing"].values() for v in n.values())
    result["cross_study_active_pairs"] = 0
    result["release_qualified"] = False
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT)
    for option in ("repeat", "active", "fast", "native"):
        parser.add_argument("--" + option, nargs=2, metavar=("PACKAGE", "INDEX_SHA256"))
    print(json.dumps(review(**vars(parser.parse_args())), indent=2, allow_nan=False))
