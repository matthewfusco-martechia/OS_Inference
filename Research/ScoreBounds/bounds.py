"""Read four fixed published score summaries. No runner, model, prompts or path input."""
import hashlib
import json
from pathlib import Path
import struct


ROOT = Path(__file__).resolve().parents[2] / "Review"
PINS = {
    "k32-02": "dc6b05ce96b42ef14dead9a7ea8bcf234dc64442cfb2c2860052a71713058f6b",
    "order-01": "435204c687c9fe3b87193452433836ea941a341de5072dbee9ba53e831eedd04",
    "choice-01": "81c781c13d61c96bbfbef221cc101d14ccc3cd4a716855fc749d956420a4dcc3",
    "digit-01": "bfec8b873a963b3f7459c0f5ee068b81fbf4c7f41c85350bfcdf2d596fd7bfea",
}
TIE_SOURCE = "33221b25d34c8395ede120f9d2e9576f9c6533f33008407029b967e167320ea2"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def pinned(path, digest):
    require(path.resolve(strict=True) == path and path.is_file(), "redirected source")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, "pin")
    return raw


def read():
    pinned(ROOT / "Sources/OscillaKernels/Metal/Argmax.metal.swift", TIE_SOURCE)
    evidence = ROOT / "docs/prefill/project-cycle2/evidence"
    return {k: json.loads(pinned(evidence / k / "verified.json", v)) for k, v in PINS.items()}


def score(word):
    # All contenders examined here are strictly positive finite normal BF16.
    require(type(word) is int and 0x80 <= word < 0x7f80, "outside score domain")
    return struct.unpack(">f", struct.pack(">HH", word, 0))[0]


def radius(winner, challenger, strict=False):
    """Exact minimum of the larger of two movements, in two independent metrics."""
    hi, lo = winner["bf16"], challenger["bf16"]
    require(score(hi) == winner["score"] and score(lo) == challenger["score"]
            and hi > lo and winner["id"] != challenger["id"], "score or winner")
    # Lower token ID wins ties. k is the lowered winner. An extra step
    # is needed for strict separation or if the challenger loses the tie.
    extra = int(strict or challenger["id"] > winner["id"])
    steps = (hi - lo + extra + 1) // 2
    raw = min(max(score(hi) - score(k), score(k + extra) - score(lo))
              for k in range(lo, hi - extra + 1))
    return dict(steps=steps, raw=raw)


def cost():
    # Charge the full mixed observed-mode budget through hand-off, including
    # its larger private tail and chat reserve. There is only one native tail.
    page = lambda n: (n + 16383) // 16384 * 16384
    pitch, heads, layers, rows, m = 33792, 8, 4, 32704, 2044
    planes = (64, 4, 4)  # 128 V64 nibbles, two BF16 scales and two biases
    mixed = 54528 * (pitch + 512 + 2560) + 458489856 + 352256 + 4210688
    require(mixed == 2473172992, "mixed budget")
    mapping = layers * sum(page(pitch * heads * w) for w in planes)
    temporary = sum(page(m * heads * w) for w in (256, *planes))
    total = mixed + mapping + temporary
    return dict(mixed=mixed, extra_mapping=mapping, one_chunk=temporary,
                modeled_bytes=total, unallocated=(2560 << 20)-total,
                logical_repack_input=rows*heads*layers*256,
                logical_repack_output=rows*heads*layers*sum(planes),
                fewer_logical_operand_bytes={str(n): layers*heads*(256-sum(planes)) *
                    (rows*n+n*(n+1)//2) for n in (27, 48, 55, 63)},
                measured_bytes=None, time_saved=None)


def decision(q, ids, expected):
    i = q["index"]
    first = next((j for j, t in enumerate(expected) if ids[j] != t), None)
    prior = first if first is not None and first < i else None
    require(q["eligible"] is True and q["emitted"] == ids[i] and i <= ids.index(151645)
            and q["expected"] == expected[i] and q["prior_error"] == prior
            and q["first_error_here"] is (first == i)
            and q["prefix"] == ("already_wrong" if prior is not None else "correct"), "history")
    if prior is not None:
        return dict(index=i, role="downstream", after=prior, minimum=None)
    items = q["selected"]
    by_id = {x["id"]: x for x in items}
    best, = [x for x in items if x["rank"] == 1]
    second, = [x for x in items if x["rank"] == 2]
    require(len(items) == len(by_id) and best["id"] == ids[i] and best["tied"] == second["tied"] == 1
            and second["bf16"] == q["runner_up_bf16"], "ranking")
    target = by_id[expected[i]] if first == i else second
    minimum = radius(best, target)
    # A third-ranked target must also beat the runner-up. In the one such
    # record it can do so at the two-score radius, leaving the runner fixed.
    if target != second:
        require(score(second["bf16"]) == second["score"]
                and target["bf16"] + minimum["steps"] > second["bf16"]
                and target["score"] + minimum["raw"] > second["score"]
                and best["score"] - minimum["raw"] > second["score"], "intervening alternative")
    return dict(index=i, role="repair" if first == i else "retain",
                challenger_rank=target["rank"], minimum=minimum,
                strict_minimum=radius(best, target, True))


def stream(pair, name, arm, n):
    require([c["mode"] for c in pair] == ["off", "on"], "observer pair")
    a, b = pair
    ids = a["token_ids"]
    require(len(ids) == 64 and all(type(t) is int and 0 <= t < 151936 for t in ids), "trajectory")
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    for c in pair:
        s = c["state"]
        require(c["name"] == name and c["arm"] == arm and c["token_ids"] == ids
                and c["predictions_sha256"] == digest and not c["failures"]
                and s["prompt_rows"] == 32704 and s["final_rows"] == 32767
                and s["stop_index"] == c["visible_ids"] == n and ids[n] == c["stop"] == 151645
                and not {151643, 151645}.intersection(ids[:n]), "observer drift")
    require(all(a["state"][k] == b["state"][k] for k in
                ("prefill_sha256", "final_sha256", "active_bytes")), "observer state")
    return ids


def audit(data):
    core, order, choice, digit = (data[k] for k in PINS)
    require(all(d["complete"] is True and not d["failures"] for d in data.values()), "partial")
    for kid, parent in ((order, core), (choice, order), (digit["parents"]["choice-01"], choice)):
        require(kid.get("parent_pin", kid.get("plan")) == parent["plan_sha256"]
                and kid.get("parent_evidence", kid.get("evidence")) == parent["evidence_sha256"], "parent")
    require(all(d["assisted"] is False and d["units"] == "pre_argmax_bf16_logits"
                for d in (choice, digit)), "observation units")
    rows = {x["name"]: x["candidate"] for x in core["pairs"] if x["n"] == 32704}
    original = rows["archive_logbook"]
    grades = {}
    for name, size in (("baseline", 4), ("held_out_dictionary", 8)):
        r = rows[name]
        require(r["group"] == "k32" and r["exact"] and r["stopped"] and r["stop_id"] == 151645
                and r["correct_positions"] == size and r["visible_ids"] == 7*size-1, "sentinel")
        grades[name] = dict(correct=size, fields=size, strict_stopped=True)
    orders = {r["name"]: r for r in order["cases"] if r["arm"] == "k32"}
    require(orders["original"]["predictions_sha256"] == original["predictions_sha256"]
            and [p["name"] for p in choice["pairs"]] == ["sham", "original", "exchange"], "scope")
    out = {}
    for p in choice["pairs"]:
        name = p["name"]
        r = orders[name]
        pair = [choice["cases"][x] for x in p["indices"]]
        ids = stream(pair, name, "k32", r["visible_ids"])
        require(all(c["predictions_sha256"] == r["predictions_sha256"]
                    and c["slots"] == r["slots"] and c["state"]["anchor_match"] is True
                    for c in pair), "control link")
        names = sorted(r["slots"], key=lambda k: r["slots"][k]["slot"])
        text = " ".join(original["expected"][k] for k in names)
        expected = [220 if x == " " else int(x)+15 for x in text] + [151645]
        require(len(expected) == 56 and [q["index"] for q in p["decisions"]] == [42, 48], "scope")
        n = r["visible_ids"]
        right = sum(7*i+6 <= n and ids[7*i:7*i+6] == expected[7*i:7*i+6] for i in range(8))
        require(right == r["correct_positions"] == p["correct_positions"]
                and r["exact"] is (ids[:n+1] == expected), "score drift")
        grades[name] = dict(correct=right, fields=8, strict_stopped=r["exact"])
        out[name] = [decision(q, ids, expected) for q in p["decisions"]]
        if name == "original":
            require(ids == stream(digit["cases"][:2], name, "k32", 48)
                    and all(pair[1]["state"][k] == digit["cases"][1]["state"][k]
                            for k in ("prefill_sha256", "final_sha256")), "digit anchor")
            other = stream(digit["cases"][2:], name, "g32", 55)
            a, b = [digit["cases"][i]["decision"] for i in (1, 3)]
            require(ids[:43] == other[:43] == expected[:43] and a["index"] == b["index"] == 43
                    and a["emitted"] == ids[43] and b["emitted"] == other[43]
                    and ids[43] == expected[43] == a["birch"]["id"] == b["birch"]["id"]
                    and other[43] == a["cedar"]["id"] == b["cedar"]["id"] != ids[43]
                    and a["runner_up_bf16"] == a["cedar"]["bf16"] and b["runner_up_bf16"] == b["birch"]["bf16"]
                    and all(x["tied"] == 1 and score(x["bf16"]) == x["score"]
                            for x in (a["birch"], a["cedar"], b["birch"], b["cedar"])),
                    "different first split")
            out[name].insert(1, dict(index=43, role="retain", challenger_rank=2,
                minimum=radius(a["birch"], a["cedar"]), strict_minimum=radius(a["birch"], a["cedar"], True)))
            observed = {k:b[k]["score"]-a[k]["score"] for k in ("birch", "cedar")}
    valid = [m for decisions in out.values() for m in decisions if m["minimum"]]
    need = max(m["minimum"]["steps"] for m in valid if m["role"] == "repair")
    protect = min(m["minimum"]["steps"] for m in valid if m["role"] == "retain")
    return dict(official=grades, decisions=out, necessary_steps_for_both=need,
                necessary_steps_without_ties=max(m["strict_minimum"]["steps"] for m in valid if m["role"] == "repair"),
                first_protected_flip_possible_at_steps=protect, value_width_43_raw_deltas=observed,
                handoff_estimate=cost(), candidate_measured=False, launch_allowed=False)


if __name__ == "__main__":
    print(json.dumps(audit(read()), sort_keys=True, indent=2))
