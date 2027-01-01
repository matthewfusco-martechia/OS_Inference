"""Offline byte comparison only. Collectors, authentication and scheduling are separate."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
C = runpy.run_path(str(HERE / "compare.py"))
E = runpy.run_path(str(HERE / "explain.py"))
require, sha = C["need"], C["sha"]
OBSERVED = "8ce0de39169e22471be794172709a1d50e74b2cd5140a86f04d0f067550a386e"
TAGS = ("q", "k", "v", "dk", "dv", "context", "k_codes", "k_scales", "k_biases",
        "v_codes", "v_scales", "v_biases")


def recorded():
    wire = (HERE / "observed.json").read_bytes()
    require(sha(wire) == OBSERVED, "changed aggregate")
    return json.loads(wire)


def controls(report):
    """Check the frozen run conditions without treating the aggregate as a live receipt."""
    raw = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    require(sha(raw) == OBSERVED, "different run")
    build = report["build"]
    m = report["measurements"]
    t = report["transport"]
    require(report["synthetic"] and report["ac"] and build["exits"] == [0, 0] and
            build["commands"] == 13 and build["repeat_match"] == 6 and build["guards"] == 60 and
            t["swap_delta"] == build["swap_delta"] == [0, 0] and t["stderr_bytes"] == 0 and
            all(code == 0 for code in t["exit"].values()), "scope")
    require(len(m["cpu"]) == len(m["gpu"]) == 4 and m["window_ns"] >= 7_500_000_000 and
            all(len(pair) == 2 and min(pair) >= 65 for pair in m["cpu"]) and
            all(0 <= g <= 15 for g in m["gpu"]), "load")
    require(len(m["memory"]) == len(t["samples_ns"]) == 3 and
            max(m["memory"]) == t["peak_estimate_bytes"] < 12 << 30 and
            all(0 < u - v <= 1_500_000_000 for v, u in zip([0] + t["samples_ns"], t["samples_ns"])), "samples")
    require(report["native"] == C["NATIVE"] and report["decision"] == "exact_synthetic" and
            not any(report[k] for k in ("stock_model", "verified_fused_dispatch", "speed_credit")), "claims")


def review(report, wire, native_input, native_output):
    """Accept only immutable blobs, provided by the caller. Never launches a workload."""
    controls(report)
    require(all(type(blob) is bytes for blob in (wire, native_input, native_output)), "bytes")
    require(sha(wire) == report["sha256"] == C["WIRE"] and
            sha(native_input) == C["NATIVE"]["input"] and
            sha(native_output) == C["NATIVE"]["output"], "capture")
    native = C["O"]["score"](native_input, native_output)
    checked = C["check"](wire, stock_sha=report["sha256"], native=report["native"])
    diagnosis = E["explain"](wire, stock_sha=report["sha256"], expected=C["expected"]())
    require(checked["active"] == report["active_digests"] and diagnosis == report["diagnosis"] and
            diagnosis["exact"] and diagnosis["active_exact"] == [True, True] and
            all(p["padding_exact"] for p in diagnosis["planes"]), "planes or context")

    data = memoryview(wire)
    ordered = []
    ctx = []
    entries = []
    offset = 0
    for i, (ch, role, length) in enumerate(E["layout"]()):
        block = data[offset:offset+length]
        entries.append(dict(chunk=ch, name=TAGS[i % 12], length=length, start=offset, sha256=sha(block)))
        if role in ("Q", "denseK", "denseV"):
            ordered.append(block)
        if role == "context":
            ctx.append(block)
        offset += length
    require(entries == report["blocks"] and len(entries) == 24 and offset == len(data), "layout")
    require(b"".join(ordered) == native_input and len(native_input) == report["measurements"]["input_bytes"],
            "dense operands")
    expected = b"".join(ctx)
    width = 41_943_040
    require(len(expected) == report["measurements"]["context_bytes_each_path"] == width and
            sha(expected) == report["measurements"]["contexts"] and
            native_output[:width] == native_output[width:2*width] == expected, "direct context")
    return dict(blocks=len(entries), context_words_per_copy=width//2,
                native_trace_words=native["trace_words"], decision="exact_synthetic",
                promotion=False, timing_credit=False)


def reconstruct():
    """Regenerate mathematical references. No physical records are opened here."""
    inputs = C["O"]["fixture"]()
    out = b"".join(C["O"]["reference"]())
    wire = b"".join(part for _, _, part in C["expected"]())
    return review(recorded(), wire, inputs, out)


if __name__ == "__main__":
    print(json.dumps(reconstruct(), sort_keys=True))
