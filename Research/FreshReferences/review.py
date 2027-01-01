"""In-memory verifier for three independent fresh controls. Never accepts a run."""
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy

ROOT = Path(__file__).resolve().parents[2]
ARMS = {
    "edit8192": (8192, "edit_before", "orchard"),
    "foreign8192": (8192, "foreign_scope", "willow"),
    "foreign32704": (32704, "foreign_scope", "willow"),
}
PROFILE = b"qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-g64-v1"
CHECKPOINT = "19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754"
SNAPSHOT = "87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7"
FIELDS = set(("arm role project scope binding prompt length grant processed reused selectedBytes "
              "allocatedBytes active audited state auditedState ids start arrival completed "
              "checked retired predicted").split())
ROW = 46080


def require(ok, why):
    if not ok:
        raise ValueError(why)


def source(name, expected):
    p = ROOT / name
    require(p.resolve(strict=True) == p, "path")
    raw = p.read_bytes()
    require(sha256(raw).hexdigest() == expected, name)
    return raw


def assessor():
    source("scripts/project/verify.py", "f9bc231eddc25c3961ede3b296646b96e2eeaf078a12aabd38272bfe3257c64b")
    source("scripts/project/workload.py", "b13f8c72861114dcdb6981be78320d0639d35be4460ed08f3558431a69b90841")
    source("scripts/project/support.py", "44577168cb5936ff7b20f0a2dfa3c9f86338138e5ee9a9b8814b8d4ceb89dc51")
    verifier = runpy.run_path(str(ROOT / "scripts/project/verify.py"))
    require(verifier["MANIFEST_PIN"] == SNAPSHOT, "manifest")
    return verifier


V = assessor()
STOPS = V["STOPS"]


def frame(*parts):
    return sha256(b"".join(len(p).to_bytes(4, "big") + p for p in parts)).digest()


def binding(project):
    scope = frame(b"synthetic", project.encode())
    return scope.hex(), frame(b"oscilla-research-prefix-v1", scope,
                              bytes.fromhex(CHECKPOINT), PROFILE).hex()


def reference(arm):
    require(type(arm) is str and arm in ARMS, "unregistered control")
    n, role, project = ARMS[arm]
    raw = source("docs/prefill/project-verification/manifest.json", SNAPSHOT)
    cases = json.loads(raw)["cases"]
    def case(name):
        found = [c for c in cases if (c["size"], c["name"]) == (n, name)]
        require(len(found) == 1, "ambiguous")
        return found[0]
    item = case(role)
    donor = case("baseline")
    require(item["project"] == project and item["session"] == "owner" and
            item["length"] == n and donor["project"] == "orchard", "identity")
    if role == "foreign_scope":
        require(item["project_tokens"] == item["expected_reuse"] == 0
                and item["sha256"] == donor["sha256"], "foreign")
    else:
        require(item["common_tokens"] == 4095 and item["expected_reuse"] == 2048
                and item["sha256"] != donor["sha256"], "edit")
    return item


# Versioned receipt. No defaults for missing observations.
USAGE = ("width generated prefixUsed activeBytes sharedTokens sharedBytes "
         "privateTokens agentPrivateBytes privateBytes").split()
FIELDS.update(USAGE)


def fresh_usage(row, n):
    # No donor or prior branches. Validate actual usage against the committed rows.
    active = n + len(row["ids"]) - 1
    chunks = (n - 1 + 2047) // 2048
    wanted = dict(width=(n - 1 + chunks - 1) // chunks,
                  generated=len(row["ids"]), prefixUsed=0, activeBytes=active*ROW,
                  sharedTokens=0, sharedBytes=0, privateTokens=active,
                  agentPrivateBytes=active*ROW, privateBytes=active*ROW)
    require(all(type(row[k]) is int and row[k] == wanted[k] for k in USAGE),
            "usage disagrees with reader")


def trace_checks(row, tokenizer):
    # The callback records an inclusive stop, never decodes it, then returns false.
    ids, times = row["ids"], row["predicted"]
    end = next((i for i, t in enumerate(ids) if t in STOPS), len(ids))
    shape = end == len(ids) - 1 or end == len(ids) == 64
    observed = row.get("visible")
    for i in range(end):
        text = tokenizer.decode(ids[:i+1], skip_special_tokens=True)
        if text.strip() and not text.endswith("\ufffd"):
            upper = times[i+1] if i+1 < len(ids) else row["completed"] + 1
            return shape, observed is not None and times[i] <= observed < upper
    return shape, observed is None


def review(expected_arm, observed, tokenizer):
    """Trusted caller supplies the prior arm, immutable JSON bytes and verified tokenizer."""
    require(type(observed) is bytes and 0 < len(observed) <= 16384, "size")
    def unique(items):
        require(len(dict(items)) == len(items), "duplicate")
        return dict(items)
    row = json.loads(observed, object_pairs_hook=unique)
    require(type(row) is dict and row.keys() in (FIELDS, FIELDS | {"visible"}), "fields")
    case = reference(expected_arm)
    n, role, project = ARMS[expected_arm]
    require((row["arm"], row["length"], row["role"], row["project"], row["prompt"]) ==
            (expected_arm, n, role, project, case["sha256"]), "wrong arm")
    require((row["scope"], row["binding"]) == binding(project), "wrong owner")
    ids, times = row["ids"], row["predicted"]
    require(type(ids) is type(times) is list and 1 <= len(ids) == len(times) <= 64, "length")
    numeric = "length grant processed reused selectedBytes allocatedBytes active audited".split()
    require(all(type(row[k]) is int for k in numeric), "accounting type")
    require(row["grant"] == row["reused"] == row["selectedBytes"] == 0 and
            row["processed"] == n and row["allocatedBytes"] == ((n+64+511)//512)*512*ROW,
            "not a full fresh read")
    require(row["active"] == row["audited"] == n + len(ids) - 1 and
            row["state"] == row["auditedState"], "branch audit")
    sequence = [row["start"], row["arrival"], *times, row["completed"],
                row["checked"], row["retired"]]
    require(all(type(x) is int and 0 < x < 2**64 for x in sequence) and
            all(x < y for x, y in zip(sequence, sequence[1:])), "clock")
    visible = row.get("visible")
    require("visible" not in row or (type(visible) is int and times[0] <= visible <= row["completed"]),
            "visibility")
    require(all(type(t) is int and 0 <= t < 151936 for t in ids), "prediction")
    state = row["state"]
    require(type(state) is str and re.fullmatch("[0-9a-f]{64}", state)
            and state != "0"*64, "cache fingerprint")
    fresh_usage(row, n)
    scored = V["score"](tokenizer, ids, case)
    natural = ids[-1] in STOPS and not STOPS.intersection(ids[:-1])
    leaked = bool(scored["foreign_anywhere"] or scored["foreign_visible"])
    correct = scored["exact"] is True and scored["visible"] and natural and not leaked
    possible, visibility = trace_checks(row, tokenizer)
    if correct:
        require(possible and visibility and visible is not None, "first visible interval")
    return dict(arm=expected_arm, stopped=natural, foreign_field=leaked, exact=correct,
                callback_shape_consistent=possible, visibility_consistent=visibility,
                predictions=len(ids), active_rows=row["active"], allocated_kv=row["allocatedBytes"],
                qualified=False, launch=False)
