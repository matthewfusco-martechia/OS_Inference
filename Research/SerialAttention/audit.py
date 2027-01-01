"""Replay published aggregate checks. No device or checkpoint required."""
from hashlib import sha256
from pathlib import Path
import json
import re
import runpy


D = Path(__file__).resolve().parent
T = runpy.run_path(str(D.parent / "TraceAgreement/audit.py"))
P = T["P"]
need, same, whole = P["need"], P["identical"], P["whole"]
OBSERVED = "ebe7cda17b338885968b3cb627d884f55d108efc0763f031083910d857170c71"
PRIOR = "bdae429c50463c314952b5799bebf76edea1cf9bf4b1da88c4aa302f69379a42"
HOST = "06fd9c0d485a2a044b28de98718ee81d728ee3fee4d306ea873a6716d526dc12"
BINARY = "7ee00695141230d93c43e5a624808eab9347cdc60fcdc7061a34faae8bcb35bb"
SOURCE = "e5467b086e38e2a8859a1b5eca3e645daf66a128f241c9868ea85e227d70dd3d"
PROGRAM = "602a2b99e5dce7e10003522b44ae0e0b971c4d7d9d7619dfbffd287b967860f7"
HEADERS = "1cff310c3fced5635578b97af3dbf1ed9e31360457784cf2392f3ed5eed1db23"
LIBRARIES = (
    "858414d4243ba9a12f09f5e1d076f8431899ee6570231fb4da208ba8b9349cff",
    "865964e2f087864650da7836c0db3012b79a9358b168ea7c86b4d8ad1d64ec08",
    "7e98657565c9c21b34d673063f310fe5af8d706c496120ca31bc490c8ba40976",
    "30e334ec4f574845547f39507e575048a9b3532422f3557e65a16390a31d680f",
)
OPERANDS = [
    "b450a0ddb5a6409d2cadefd797a018a3583d76b7fd041404eb2687be1f456f8e",
    "0ee27698dd6b6f147abfe8e524b5474fe03a7faf3f8a513246d265a8ade0cc12"
]
TARGETS = [
    "cf5105370fdc76aab84b564ec30a293a6fc6e6371531b1a0c901de4320f383c2",
    "d742c406b652a3c9c2d87cc7e70e9fae0284a35da45a65ca44a8bed4ab3ad882"
]
BLOCKS = ["254f813cf6b3b9a70f144159d9edf88e5165e9c850558d3ca817e9265f3f6b83", "d220ed6139345059b767e481a18387234c6c75ff916ebb205ed0e63aef26d70d"]


def evidence():
    d = P["load"](D / "observed.json", OBSERVED)
    old, = P["load"](D.parent / "ServiceBoundary/comparison.json", PRIOR)
    x, y = T["evidence"]()
    trace = T["audit"](x, y)
    need(trace["unexplained_panels"] == 4 and not trace["qualified"], "trace scope")
    return d, old, x["contexts"]


def clock(r, peer):
    stamps, readings, events = r["sample_ns"], r["sample_bytes"], r["events"]
    n = len(stamps)
    need(2 <= n <= 200 and len(readings) == n and
         all(whole(x, 1, (12 << 30) - 1) for x in readings), "memory")
    names = ["R", "startup", "G"] + ["poll"] * (n - 2) + ["D", "final", "E", "eof", "exit", "reap"]
    need([name for name, _ in events] == names, "lifecycle")
    last = sample = idx = 0
    for name, end in events:
        need(whole(end, last + 1, 60_000_000_000), "event order")
        if name in ("startup", "poll", "final"):
            stamp = stamps[idx]
            need(whole(stamp, last + 1, end + 1000) and
                 0 < stamp - sample <= 1_500_000_000, "sample coverage")
            sample = stamp
            idx += 1
        last = end
    t = dict(events)
    need(t["R"] <= 10**9 and t["reap"] - t["E"] <= 10**9
         and 0 < t["reap"] - sample <= 1_500_000_000, "tail")
    names = ["child", "reap", "supervisor", "wrapper", "reviewer"]
    if peer:
        names.append("score")
    need(same(r["exits"], dict.fromkeys(names, 0)), "exits")
    P["admission"](dict(cpu=r["cpu"], gpu=r["gpu"], swaps_delta=r["swap_delta"]))
    return max(readings)


def blocks(row, layer):
    hashes = row["blocks"]
    need(same(row["layer"], layer) and same(row["bytes"], 148242432)
         and row["binary"] == PROGRAM and row["input"] == OPERANDS[layer], "MLX layer")
    need(len(hashes) == 24 and all(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x)
         for x in hashes) and row["operands"] == hashes[:3] + hashes[12:15], "operand order")
    need(sha256("".join(hashes).encode("ascii")).hexdigest() == BLOCKS[layer], "block sequence")
    return hashes


def audit(d, old, contexts):
    need(same(d["schema"], 1) and d["device"] == "M5 Pro 48 GiB" and d["power"] == "AC"
         and same(d["schedule"], [0, 2, 1, 3]) and same(d["chunks"], [2048, 2048]), "fixture")
    need(same(d["claims"], dict.fromkeys([
        "speed", "quality", "overlap", "hidden_truth", "model", "promotion"], False)), "claims")
    a, b = d["native"], d["initial"]
    need(old["decision"] == b["decision"] == "hold_divergence" and b["matched"] is False and
         old["expected"] == b["expected"] != b["wire"] == old["observed"] == TARGETS[0] and
         old["input"] == b["input"] and b["source"] != SOURCE and
         same(b["changes"], old["changes"]) and len(b["changes"]) == 2 and
         [x["field"] for x in b["changes"]] == ["context"] * 2, "earlier mismatch")
    original = blocks(b, 0)
    need([original[5], original[17]] == contexts, "isolated comparison")
    original_peak = clock(b, True)
    need(original_peak == old["sample_high_bytes"], "prior memory")
    peak = clock(a, False)
    need(a["decision"] == "control_only" and a["wire"] == SOURCE and a["binary"] == BINARY and
         a["host"] == HOST and tuple(a["libraries"]) == LIBRARIES and same(a["bytes"], 261101056)
         and sha256((a["parameters"] + a["outputs"]).encode("ascii")).hexdigest() == HEADERS
         and a["targets"] == TARGETS and a["inputs"] == OPERANDS, "native control")
    need(len(d["fresh"]) == 2 and d["independent_replay"] is True and
         d["decision"] == "serial_attention_only", "pair")
    peaks = []
    for k, row in enumerate(d["fresh"]):
        peaks.append(clock(row, True))
        values = blocks(row, k)
        need(row["source"] == SOURCE and row["expected"] == row["wire"] == TARGETS[k] and
             row["decision"] == "exact_boundary" and row["matched"] is True
             and same(row["changes"], []), "comparison")
        if k == 0:
            need(values == original, "new first layer")
    nodes = len(d["chunks"]) * len(d["fresh"])
    count = nodes * 2048
    checks = dict(bindings=nodes * 17, residual=count * 5120, hidden=count * 5120, product=count * 17408)
    need(same(d["checks"], checks), "link coverage")
    reads = 6 * (checks["residual"] + checks["hidden"] + checks["product"])
    need(same(d["logical_link_read_bytes"], reads), "traffic")
    return dict(decision=d["decision"], historical_blocks=len(original) - len(b["changes"]),
                fresh_blocks=sum(len(z["blocks"]) for z in d["fresh"]), context_words=count * 5120,
                native_peak_bytes=peak, peer_peak_bytes=peaks, logical_link_read_bytes=reads,
                latency_measured=False, quality_measured=False, promoted=False)


if __name__ == "__main__":
    print(json.dumps(audit(*evidence()), sort_keys=True))
