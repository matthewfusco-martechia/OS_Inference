"""Offline verification of the scoped observations and optional private byte replay."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import re
import runpy
import struct

HERE = Path(__file__).resolve().parent
LEDGER = "98c84c01f3cb68051e8923cd8fd3040205bd6367aadd39071ae58e532b70888d"
OUTPUT = "67884d2f25a452e2d9fac6ad77a171adc40e11a0d2f3bb2815d4ada6206e5a21"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def equal(a, b):
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def module(name, pin):
    path = HERE / name
    need(path.resolve(strict=True) == path and digest(path.read_bytes()) == pin, "source drift")
    return runpy.run_path(str(path))


A = module("attention40.py", "bf992b3d10e8339e2fac076700c67f5b7a13d0f2a75d6255e5af1119dcda815e")
B = module("independent.py", "f12c81051b6608e640d1ba8705b09f93e54075b52ab842aed1292b4d93e39477")
P = module("precision.py", "a80ef7fb9885872f5202fe74c8bfa3949daf203a1b1b93d07c2be2b86e815503")


@lru_cache(maxsize=1)
def inputs():
    host, source = A["material"]()
    B["inspect"](*A["compose"]())
    need(digest(host) == A["COMPILED_HOST"], "host")
    strict = P["strict"](source)
    stimulus, ideal = A["fixture"]()
    need(stimulus == B["stimulus"]() and ideal == B["expected"](), "independent arithmetic")
    ownership = B["ownership"]()
    need(ownership == dict(fp_writes=131072, bf_writes=32768, poison=294912), "write scope")
    return (host, source, strict), (stimulus, ideal)


def validate_guards(row):
    g = row["guards"]
    for prefix in ("build_", ""):
        cpu, gpu = (g[prefix+k] for k in ("idle_pct", "gpu_pct"))
        need(len(cpu) == len(gpu) == 4 and all(len(v) == 2 for v in cpu), "admissions")
        need(all(type(n) is int and 65 <= n <= 100 for v in cpu for n in v), "CPU")
        need(all(type(n) is int and 0 <= n <= 15 for n in gpu), "GPU")
    need(equal([g["swapins_delta"], g["swapouts_delta"]], [0, 0]), "swap")
    offsets, memory = g["sample_offset_s"], g["process_bytes"]
    need(len(memory) == len(offsets) >= 2 and all(type(n) is int and 0 < n < (12 << 30)
         for n in memory) and g["peak_sampled_bytes"] == max(memory), "sampled peak")
    need(all(type(t) in (float, int) and 0 < t < 60 for t in offsets) and
         all(0 < t-p <= 1.5 for p, t in zip([0] + offsets[:-1], offsets, strict=True)), "sample gaps")
    need(row["events"] == ["R", "startup", "G"] + ["poll"] * (len(offsets)-2) +
         ["D", "final", "E", "eof", "reap", "outer"], "event order")
    names = "build_supervisor build_wrapper child reap supervisor wrapper reader scorers".split()
    need(equal(row["exits"], dict.fromkeys(names, 0)), "exit")


def compare(row, wire):
    need(type(wire) is bytes and len(wire) == A["SIZE"] == row["output_bytes"], "length")
    need(digest(wire) == row["output_sha256"], "stream digest")
    x = A["score"](wire)
    y = B["score"](wire, diagnose=True)
    need(equal(x["different"], y["counts"]) and equal(y["counts"], row["counts"]), "totals")
    need(equal(y["first"], row["first"]) and
         equal(y.get("distance_to_narrowed_P"), row["rne_distances"]), "location or diagnostic")
    if x["first"] is not None:
        first = dict(x["first"])
        stage = first.pop("stage")
        need(equal(first, y["first"][stage]), "first divergence")
    exact = wire == inputs()[1][1]
    need(x["exact"] is y["exact"] is exact and row["decision"] ==
         ("pass_fragment_only" if exact else "reject_timing"), "disposition")
    need(x["timing"] is y["service_eligible"] is False, "scope")
    return exact


def recorded():
    data = (HERE / "observed.json").read_bytes()
    need(digest(data) == LEDGER, "record identity")
    return json.loads(data)


def validate(rec):
    """Replay public summaries. The immutable ledger binds the physical measurements."""
    need(equal(rec, recorded()), "aggregate changed")
    (host, control, strict), (wire, ideal) = inputs()
    need(rec["source"] == dict(host=digest(host), service=A["BASE"], input=digest(wire),
         ideal=digest(ideal)), "inputs")
    need(all(v is False for v in rec["scope"].values()), "scope")
    stop = rec["prior_stop"]
    need(stop["ticket"] is stop["child"] is False and stop["arithmetic"] is
         stop["counters_at_refusal"] is stop["supervisor_exit"] is stop["wrapper_exit"] is None
         and stop["exit"] == 1, "refusal")
    prediction = P["predict_truncated"]()
    for role, source in (("control", control), ("correction", strict)):
        row = rec[role]
        validate_guards(row)
        build = row["build"]
        need(build["commands"] == 3 and build["guards"] >= 6 and
             all(re.fullmatch("[0-9a-f]{64}", build[k+"_sha256"])
                 for k in ("air", "library", "source", "host")), "build")
        need(build["source_sha256"] == digest(source) and
             build["host_sha256"] == rec["control"]["build"]["host_sha256"], "binary binding")
    need(rec["control"]["build"]["library_sha256"] !=
         rec["correction"]["build"]["library_sha256"], "distinct libraries")
    need(digest(prediction) == OUTPUT and compare(rec["control"], prediction) is False,
         "original precision signature")
    need(equal(P["infer"](prediction), rec["diagnosis"]), "inferred coefficients")
    row = rec["correction"]
    need(row["decision"] == "reject_timing" and
         row["counts"] == dict(qk=0, pv=64500, bf16=32204, poison=0), "unresolved failure")
    sig = row["signature"]
    first = row["first"]["pv"]
    need([first[k] for k in ("head", "panel", "row", "column")] == [0, 0, 0, 16],
         "scope of first mismatch")
    for field in ("expected", "observed"):
        value = struct.unpack("<f", struct.pack("<I", first[field]))[0]
        need(value == sig["first_" + field], "one-hot control")
    need(sig["matches_in_each_32"] == [16, 0] and sig["tested_rows"] == [0, 1] and
         sig["opposite_signs"] == 24311, "correction summary")
    return dict(control=rec["control"]["decision"], correction=row["decision"],
                timing=False, service=False, private_replay=False)


def pattern(raw):
    """Check the corrected run's first two rows across all tested heads and both panels."""
    gold = inputs()[1][1]
    for h in range(4):
        for panel in range(2):
            for row in (0, 1):
                offset = h * 131072 + 65536 + panel * 32768 + 512 * row
                target = struct.unpack_from("<128I", gold, offset)
                observed = struct.unpack_from("<128I", raw, offset)
                need([x == y for x, y in zip(observed, target, strict=True)] ==
                     [c % 32 < 16 for c in range(128)], "column structure")
    signed = sum(x < 0 < y or x > 0 > y for x, y in zip(
        struct.unpack_from("<131072f", raw), struct.unpack_from("<131072f", gold), strict=True))
    need(signed == 24311, "opposite signs")


def replay(mode, data, *, stimulus, binary, metallib):
    """Inspect supplied raw receipts without launching anything or changing the gate."""
    rec = recorded()
    need(mode in ("control", "correction"), "unknown role")
    row = rec[mode]
    validate_guards(row)
    need(stimulus == inputs()[1][0] and type(stimulus) is bytes, "stimulus")
    for key, payload in (("host", binary), ("library", metallib)):
        need(type(payload) is bytes and digest(payload) == row["build"][key+"_sha256"], "binary or library")
    exact = compare(row, data)
    if mode == "control":
        need(data == P["predict_truncated"]() and equal(P["infer"](data), rec["diagnosis"]), "signature")
    else:
        pattern(data)
    return dict(exact=exact, private_replay=True, service=False, timing=False)


if __name__ == "__main__":
    print(json.dumps(validate(recorded()), sort_keys=True))
