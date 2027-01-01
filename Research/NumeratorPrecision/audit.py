"""Validate a published aggregate. This module has no authority to run a benchmark."""
from pathlib import Path
import hashlib
import json
import re
import runpy

D = Path(__file__).parent
P = runpy.run_path(str(D / "probe.py"))
PRIOR = "ad741db0f6c01cf5f228ba28bef22d655a15d85264eef67f123589810478cfd3"
CURRENT = "7d98af32e009c587e90f2549b5b6a158e4e29171b3ea5b5105fcc1a2039f4b6d"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def exact(x, y):
    return json.dumps(x, sort_keys=True, allow_nan=False) == json.dumps(y, sort_keys=True)


def integer(n, low=0, high=2**63):
    return type(n) is int and low <= n <= high


def read(path, digest):
    b = path.read_bytes()
    need(hashlib.sha256(b).hexdigest() == digest, "aggregate digest")
    return json.loads(b)


def evidence():
    return read(D / "observed.json", CURRENT), read(D.parent / "ServiceBoundary/counts.json", PRIOR)


def audit(r, earlier):
    need(exact(r["schema"], 1) and r["device"] == "M5 Pro" and r["power"] == "AC" and
         r["timing"] is r["model"] is False and r["decision"] == "hold_divergence", "scope")
    need(len(r["gpu"]) == len(r["cpu"]) == 4 and all(integer(p, 0, 15) for p in r["gpu"]) and
         all(len(t) == 2 and all(integer(n, 65, 100) for n in t) for t in r["cpu"]), "admission")
    need(exact(r["swaps_delta"], [0, 0]) and integer(r["peak_bytes"], 1, (12 << 30) - 1),
         "resource")
    need(exact(r["status"], dict(child=0, reap=0, supervisor=0, wrapper=0, review=0,
         registration_review=0, first_scoring_process=1, first_scoring_accepted=False,
         review_byte_match=True, offline_scoring=0, recount=0)), "review")
    events = r["events_ns"]
    names = [k for k, _ in events]
    need(names == ["R", "startup", "G", "poll", "poll", "D", "final", "E", "eof",
                   "reap", "outer"] and integer(r["samples"], 4, 4), "handshake")
    last = sample = 0
    for k, t in events:
        need(integer(t, last + 1), "clock")
        if k != "outer":
            need(t - sample <= 1_500_000_000, "sample spacing")
        if k in ("startup", "final", "poll"):
            sample = t
        last = t
    stamps = dict(events)
    need(stamps["R"] <= 10**9 and stamps["reap"] - stamps["E"] <= 10**9, "bounds")
    need(r["input_bytes"] == 67108864 and r["output_bytes"] == 93323264, "size")
    host, shader = P["material"](r["input"], mode=P["MODE"])
    need(P["sha"](host) == r["host"] and P["sha"](shader) == r["shader"], "renderer")
    hashes = r["stock"] + r["strict"] + r["plain"]
    need(len(r["stock"]) == len(r["strict"]) == len(r["plain"]) == 2 and
         all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes) and
         len(set(hashes)) == 6 and r["observer"] == r["plain"], "contexts")
    need(exact(r["native_linked"], [0, 0]) and exact(r["nonfinite"], [0] * 4) and
         exact(r["trace_fields"], dict(records=2816, absent=256, linked=131072, sums=2816,
              reciprocal_errors=0, first_token_words=5120)), "trace")
    need(exact([p["head"] for p in r["two_key"]], [0, 4, 5, 39]), "heads")
    for p in r["two_key"]:
        need(p["channels"] == 128 and exact(p["carry"], [0] * 4) and exact(p["rtz"], 0)
             and exact(p["stock"], {k: p[k] for k in ("half", "rtz", "full")})
             and all(integer(p[k], 0, 128) for k in ("half", "full", "triple"))
             and p["triple"] <= min(p["half"], p["full"]), "two keys")
    need(sum(p["triple"] for p in r["two_key"]) == 3, "discrimination")
    total = before = after = repaired = added = 0
    for c, (part, old) in enumerate(zip(r["chunks"], earlier["contexts"], strict=True)):
        n, b, d = part["words"], part["baseline"], part["different"]
        need(integer(part["chunk"], c, c) and n == old["words"] == 10485760 and
             integer(b, 1, n) and b == old["unequal"] and integer(d, 1, n), "same denominator")
        need(all(integer(part[k], 0, n) for k in ("corrected", "shared", "introduced", "all_distinct",
             "adjacent", "sign", "affected_rows", "affected_head_rows")), "counts")
        need(part["corrected"] + part["shared"] == b and part["introduced"] + part["shared"] == d
             and part["all_distinct"] <= part["shared"] and part["introduced"] <= n - b
             and part["adjacent"] + part["sign"] <= d, "partition")
        row, head, channel = part["first"]
        need(integer(row, c * 2048, (c + 1) * 2048 - 1) and integer(head, 0, 39) and
             integer(channel, 0, 127), "first")
        hist = part["channels_per_head"]
        need(all(integer(k, 1, 128) and integer(v, 1, 81920) for k, v in hist) and
             len(dict(hist)) == len(hist) and sum(k * v for k, v in hist) == d and
             sum(v for k, v in hist) == part["affected_head_rows"] and
             0 < part["affected_rows"] <= min(part["affected_head_rows"], 2048), "histogram")
        total += n
        before += b
        after += d
        repaired += part["corrected"]
        added += part["introduced"]
    need(total == 20971520 and after == before - repaired + added, "coverage")
    return dict(words=total, prior=before, corrected=repaired, introduced=added,
                different=after, reduction=1 - after / before,
                decision="hold_divergence", timed=False, eligible=False)


if __name__ == "__main__":
    print(json.dumps(audit(*evidence()), sort_keys=True))
