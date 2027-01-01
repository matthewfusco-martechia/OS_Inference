"""Check the two linked aggregates and regenerate the diagnostic source."""
from pathlib import Path
from hashlib import sha256
import json
import runpy

D = Path(__file__).resolve().parent
RENDER = runpy.run_path(str(D / "render.py"))
PRIOR = "7d98af32e009c587e90f2549b5b6a158e4e29171b3ea5b5105fcc1a2039f4b6d"
CURRENT = "22f4ff71047c4297a933514ce7033f3914248ce469a595bb559726d2159366f5"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def identical(a, b):
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def whole(n, lo, hi):
    return type(n) is int and lo <= n <= hi


def load(path, digest):
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == digest, "aggregate")
    return json.loads(raw)


def evidence():
    return load(D / "observed.json", CURRENT), load(D.parent / "NumeratorPrecision/observed.json", PRIOR)


def admission(a):
    need(len(a["cpu"]) == len(a["gpu"]) == 4 and
         all(len(p) == 2 and all(whole(n, 65, 100) for n in p) for p in a["cpu"]) and
         all(whole(n, 0, 15) for n in a["gpu"]) and identical(a["swaps_delta"], [0, 0]), "admission")


def audit(d, p):
    need(identical(d["schema"], 1) and d["device"] == "M5 Pro" and d["power"] == "AC" and
         d["decision"] == "pass_frozen_context_only" and p["decision"] == "hold_divergence", "scope")
    need(d["model"] is d["timing"] is d["service"] is d["qualified"] is d["intermediate_approval"] is False,
         "unsupported claim")
    b = d["build"]
    admission(d)
    admission(b)
    need(identical({k: v for k, v in b.items() if k not in ("cpu", "gpu", "swaps_delta")},
         dict(commands=3, guards=17, outer=0, supervisor=0, first_check=1,
              issue="previous_shader_recovery_on_wrong_variant", replay=0, replay_checks=8)), "build")
    need(identical(d["exits"], dict(child=0, reap=0, supervisor=0, wrapper=0, review=0,
         queue_check=0, arithmetic=0, recount=0)), "exits")
    need(whole(d["peak_bytes"], 1, (12 << 30) - 1) and identical(d["samples"], 4), "samples")
    events = d["events_ns"]
    need([k for k, t in events] == "R startup G poll poll D final E eof reap outer".split(), "event order")
    last = sample = 0
    for k, t in events[:-1]:
        need(whole(t, last, 60 * 10**9) and t - sample <= 1_500_000_000, "clock")
        if k in ("startup", "poll", "final"):
            sample = t
        last = t
    times = dict(events)
    need(times["R"] <= 10**9 and times["reap"] - times["E"] <= 10**9 and
         whole(times["outer"], last + 1, 2**63), "bounds")
    host, metal = RENDER["material"]()
    need(d["host"] == p["host"] == sha256(host).hexdigest() and
         d["shader"] == sha256(metal).hexdigest() != p["shader"] and
         d["original_helper"] == RENDER["PLAIN"] and
         d["input"] == p["input"] == RENDER["STIMULUS"] and
         d["input_bytes"] == 67108864 and d["output_bytes"] == 93323264, "render")
    need(d["direct_match"] is True and d["plain"] == d["observer"] == p["stock"]
         and len(set(p["stock"] + p["strict"] + p["plain"])) == 6
         and identical(d["nonfinite"], [0] * 4), "context")
    need(identical(d["trace"], dict(populated=2816, absent=256, bf16_stores=131072, denominators=2816,
         reciprocal_errors=0, first_token_words=5120)), "trace")
    total = recovered = 0
    for i, (v, prior) in enumerate(zip(d["chunks"], p["chunks"], strict=True)):
        n = prior["words"]
        need(whole(n, 10485760, 10485760) and identical(v, dict(chunk=i, words=n,
             strict=prior["baseline"], prior=prior["different"], recovered=prior["different"],
             introduced=0, vs_mlx=0, vs_instrumented=0, first=None)), "chunk")
        total += n
        recovered += v["recovered"]
    need(total == d["words"] == 20971520 and recovered == 9206, "coverage")
    coords = [[15, 21, 29], [16, 32, 77], [22, 9, 126], [2048, 4, 13]]
    need(identical([v["coordinate"] for v in d["sites"]], coords), "sites")
    need(identical([v["head"] for v in d["two_key"]], [v[1] for v in coords]), "heads")
    for t in d["two_key"]:
        a = t["disagreements"]
        need(identical(a, t["observed"]) and identical(a["rtz"], 0) and
             identical(t["first_carries"], [0] * 4) and
             all(whole(a[k], 0, 128) for k in ["half", "full"]) and
             whole(t["all_distinct"], 0, min(a["half"], a["full"])), "two keys")
    need([sum(v["disagreements"][k] for v in d["two_key"]) for k in ("full", "half")] == [23, 6]
         and sum(v["all_distinct"] for v in d["two_key"]) == 1, "discriminating inputs")
    good = {"chop_once", "full_once", "chop_pairwise", "chop_serial", "half_rtz_once"}
    active = unresolved = 0
    for j, v in enumerate(d["sites"]):
        need(identical(v["earlier_keys"], 2016 if j == 3 else 0) and
             len(v["panels"]) == (6 if j == 3 else 4) and
             identical(v["midpoint_distance"], [22, 38, 1, 9][j]), "slabs")
        for panel in v["panels"]:
            names = panel["matches"]
            need(type(panel["nonzero_term"]) is bool and type(names) is list and len(set(names)) == len(names)
                 and set(names) <= good and identical(panel["subnormal_candidates"], 0), "panel")
            active += int(panel["nonzero_term"])
            unresolved += int(not names)
            need(panel["nonzero_term"] or bool(names), "zero contribution")
    need(active == 8 and unresolved == 4, "unresolved carries")
    return dict(words=total, recovered=recovered, different=0, active_panels=active,
                unexplained=unresolved, decision=d["decision"], timing=False, eligible=False)


if __name__ == "__main__":
    print(json.dumps(audit(*evidence()), sort_keys=True))
