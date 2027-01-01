"""Offline receipt consistency and two independent encoder references."""
from hashlib import sha256
import json
from pathlib import Path
import struct

HOME = Path(__file__).resolve().parent
PIN = "b37e587310709338916ec6f8419395858e68b5677cf5cc9da9db2da73485ac22"
SWIFT = "11ca2679bc50e066c45e479944547fa909b295af45b8e787478febf59d58d55f"
REVISION = "5ebe8ddd92987253a1e0182407a104f73160104e"


def require(valid, message):
    if not valid:
        raise ValueError(message)


def same(a, b):
    return json.dumps(a, allow_nan=False) == json.dumps(b, allow_nan=False)


def read():
    data = (HOME / "observed.json").read_bytes()
    require(sha256(data).hexdigest() == PIN, "aggregate")
    return json.loads(data), (HOME.parent / "NaturalSource/FrameFixture.swift").read_bytes()


def vectors():
    for pre, message, words in [
        (bytes([90]) * 32, b"{}\n", [0] * 326),
        (bytes(range(32)), b'{"test":1}\n', [0x01020304 + i * 65539 for i in range(326)]),
    ]:
        yield b"FITEND01" + pre + sha256(message).digest() + struct.pack("<326I", *words)


def audit(r, source):
    require(r["decision"] == "pass_disabled_syntax_and_synthetic_only" and
            r["source_revision"] == REVISION and r["power"] == "AC" and r["device"] == "M5 Pro", "scope")
    require(r["fixture"] == sha256(source).hexdigest() == SWIFT, "fixture")
    require(r["disabled_maps"] == ["a9c4706ceeefb1fb338fa41a1f1eb12a0e18dcb297b1b80f4f5484037fe02244","56a270969e4dddf45f547fbeca3d6dfddcae199b43a89433b654f4bf71152882"] and
            same([r["template_files"], r["staged_files_per_map"]], [12, 9]), "source")
    expected = []
    for raw in vectors():
        require(same(len(raw), r["fixture_bytes"]) and len(raw) == 1376, "size")
        digest = sha256(raw).hexdigest()
        require(source.count(digest.encode()) == 1, "vector")
        expected.append(digest)
    require(r["vectors"] == expected, "both cases")
    require(r["roles"] == ["original_swift_parse", "original_cpp_syntax", "bound_swift_parse",
           "bound_cpp_syntax", "synthetic_build", "synthetic_execute"], "order")
    require(same(r["exit_codes"], [0] * 6) and same(r["log_bytes"], [0] * 6) and
            same([r["wrapper"], r["supervisor"], r["verification"]], [0] * 3), "commands")
    last = -1
    for (begin, end), seconds in zip(r["command_intervals_ns"], [30, 30, 30, 30, 45, 5], strict=True):
        require(type(begin) is type(end) is int and last < begin < end <= 60 * 10**9 and
                end - begin <= seconds * 10**9, "interval")
        last = end
    require(r["command_intervals_ns"][0][0] == 0 and same(r["guards"], 29)
            and same(r["swap_changes"], [0, 0]), "resource")
    require(len(r["admission"]) == 4 and
            all(type(g) is int and 0 <= g <= 15 and len(c) == 2 and
                all(type(i) is int and 65 <= i <= 100 for i in c) for c, g in r["admission"]), "load")
    require(r["live_model"] is r["collector_executed"] is r["transport"] is False and
            same([r["forced"], r["natural"]], [0, 0]), "no live run")
    return dict(decision=r["decision"], vectors=len(expected), live_eligible=False)


if __name__ == "__main__":
    print(json.dumps(audit(*read()), sort_keys=True))
