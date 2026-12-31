"""Offline comparison specification. No launch capability."""
import json
from hashlib import sha256
from pathlib import Path

REVIEW = Path(__file__).resolve().parents[2]/"Review"
PINS = {
    8192: ("c-screen-8192-02", "a561472a7f4b894825c6bf0a6a72b280bab48e1ddfeb8d964e422163e0c876d2"),
    32704: ("c-safety-32704-01", "68f294bc4ede4f2a613dd96a2e2dc45cf4caf624169c2898cce35c7f225a8e93"),
}


def checked(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("digest mismatch")
    return raw


def plan(n):
    checked(REVIEW/"scripts/project/workload.py",
            "b13f8c72861114dcdb6981be78320d0639d35be4460ed08f3558431a69b90841")
    name, digest = PINS[n]
    root = REVIEW/"docs/prefill/project-cycle2/evidence"/name
    hashes = json.loads(checked(root/"index.json", digest))["files"]

    def read(file):
        return json.loads(checked(root/"data"/file, hashes[file]))

    spec = read("plan.json")
    report = read("verified.json")
    if spec["n"] != n or not report["complete"] or not report["verified"]:
        raise ValueError("registration")
    fixtures = spec["fixture_hashes"]
    donor = fixtures[f"{n}/baseline.json"]
    if donor != fixtures[f"{n}/foreign_scope.json"]:
        raise ValueError("foreign prompt changed")
    width, cap, boundary = (2048, 6144, 4096) if n == 8192 else (2044, 30660, 16352)
    cases = []
    for role, hit in [("agent_b", cap), ("edit_before", boundary-width),
                      ("foreign_scope", 0), ("agent_a", cap)]:
        prompt = fixtures[f"{n}/{role}.json"]
        control = None
        for i, run in enumerate(report["runs"]):
            if run["command"][2:] != ["natural", "0", "0", "alone", role]:
                continue
            event, = read(f"{i:02}.json")["events"]
            if event["prompt_sha256"] != prompt or event["reused"] != 0:
                raise ValueError("fresh reference")
            control = dict(ids=event["ids"], state=event["cache_sha256"],
                           active=event["active_tokens"], exact=run["exact"] == 1)
        cases.append(dict(role=role, prompt=prompt, expected_rows=hit, reference=control,
                          order=["fresh", "auto", "auto", "fresh"]))
    return dict(n=n, checkpoint=spec["checkpoint_sha256"], donor=donor, width=width,
                grant=cap, limit=spec["limit"], reserve=spec["reserve"],
                ceiling=spec["resident_limit_exclusive"], stop=spec["stop_inclusive"],
                cases=cases, launch=False)


def natural(spec, case, row, mode):
    ids = row["ids"]
    if (mode not in ("fresh", "auto") or row["mode"] != mode
            or row["checkpoint"] != spec["checkpoint"] or row["donor"] != spec["donor"]
            or row["role"] != case["role"] or row["prompt"] != case["prompt"]
            or type(ids) is not list or not 1 <= len(ids) <= 64
            or any(type(x) is not int or not 0 <= x < 151936 for x in ids)
            or ids[-1] not in spec["stop"] or set(ids[:-1]).intersection(spec["stop"])
            or row["active"] != spec["n"]+len(ids)-1 or row["exact"] is not True
            or row["isolated"] is not True or row["guards"] is not True):
        raise ValueError("identity, natural answer or isolation")
    hit = case["expected_rows"] if mode == "auto" else 0
    if (type(row["reused"]) is not int or row["reused"] != hit
            or row["processed"] != spec["n"]-hit
            or row["grant"] != (0 if case["role"] == "foreign_scope" else spec["grant"])):
        raise ValueError("authorization")
    fields = ("startup", "peak", "reserved", "first_ns", "complete_ns")
    if (any(type(row[k]) is not int or row[k] <= 0 for k in fields)
            or not row["startup"] <= row["peak"] < spec["ceiling"]
            or not spec["reserve"] + (row["active"]-hit)*46080 <= row["reserved"] <= spec["limit"]
            or row["complete_ns"] < row["first_ns"]):
        raise ValueError("memory or visibility")
    return {k: row[k] for k in ("ids", "state", "active", "exact")}


def compare(spec, case, rows):
    ref = case["reference"]
    if not ref or not ref["exact"]:
        raise ValueError("missing or incorrect historical control")
    if len(rows) != 4:
        raise ValueError("incomplete")
    for mode, row in zip(case["order"], rows):
        if natural(spec, case, row, mode) != ref:
            raise ValueError("predictions or active state")


def service(reference, cancelled, retry, off_ns, on_ns):
    if (not reference or reference["exact"] is not True or len(reference["ids"]) <= 4
            or cancelled["ids"] != reference["ids"][:4]
            or cancelled["retired"] is not True or cancelled["published"] is not False
            or retry != reference or type(off_ns) is not int or type(on_ns) is not int
            or off_ns <= 0 or on_ns <= 0 or on_ns*10 > off_ns*11):
        raise ValueError("cancellation, retry or background finish")


if __name__ == "__main__":
    print(json.dumps([plan(n) for n in PINS], indent=2))
