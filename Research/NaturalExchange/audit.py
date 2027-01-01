"""Public synthetic exchange. Byte and event consistency only, with no execution interface."""
from hashlib import sha256
import json
from pathlib import Path

SOURCE = "bb2992568a75e368d17640679ca7859ce3512d34bcb9e261b72584a76ffa1dc3"
FRAME = "734a7bebf9428cb1c8c5697c1538610d919208b4f75ce28b3e0653bb4e04cd2c"
RETAINED = "d35fbdc93d6396256025e9fae2d2ee9174948f8822e2982b7d9dd6cd4c811f49"
WIRE = ("handoff", "frame_eof", "readback", "before_ack_close", "stdout_observed", "stdout_eof")
EXIT = ("before_ack_close", "direct_exit", "reap", "clear", "closed")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def vectors():
    stdout = bytes.fromhex("7b7d0a")
    frame = b"FITEND01" + bytes([0x5a])*32 + sha256(stdout).digest() + bytes(326*4)
    ack = b"FITACK01" + bytes.fromhex(FRAME)
    return frame + ack, stdout, b""


def check_bytes(retained, stdout, stderr):
    source = Path(__file__).with_name("Exchange.swift").read_bytes()
    need(sha256(source).hexdigest() == SOURCE, "source")
    need(all(type(raw) is bytes for raw in (retained, stdout, stderr)), "bytes")
    need(stdout == b"{}\n" and stderr == b"", "terminal")
    need(len(retained) == 1416, "extent")
    frame, ack = retained[:1376], retained[1376:]
    need(frame[:8] == b"FITEND01" and frame[8:40] == b"Z"*32, "identity")
    need(frame[40:72] == sha256(stdout).digest() and frame[72:] == bytes(1304), "payload")
    need(sha256(frame).hexdigest() == FRAME, "known answer")
    need(ack == b"FITACK01" + sha256(frame).digest(), "ack")
    need(sha256(retained).hexdigest() == RETAINED, "retention")
    return {key: sha256(data).hexdigest() for key, data in (
        ("source", source), ("frame", frame), ("ack", ack), ("retained", retained),
        ("stdout", stdout), ("stderr", stderr))}


def audit(retained, stdout, stderr, *, times, direct, reaped, group_live, cancelled,
          closed, diagnostic_eof):
    """Use separately authenticated observations. Raw or handoff-relative monotonic ns."""
    hashes = check_bytes(retained, stdout, stderr)
    need(type(direct) is type(reaped) is int and direct == reaped == 0, "status")
    need(group_live is cancelled is False and closed is diagnostic_eof is True, "cleanup")
    need(type(times) is dict and set(times) == set(WIRE + EXIT + ("deadline",))
         and all(type(t) is int and t >= 0 for t in times.values()), "clock fields")
    for path in (WIRE, EXIT):
        need(all(times[a] <= times[b] for a, b in zip(path, path[1:])), "order")
    need(times["stdout_eof"] < times["deadline"] <= times["handoff"] + 2_000_000_000,
         "exchange deadline")
    need(times["stdout_eof"] <= times["closed"] <= times["handoff"] + 5_000_000_000,
         "close bound")
    return dict(hashes=hashes, credit=False, timing_eligible=False, launch_allowed=False)


if __name__ == "__main__":
    print(json.dumps(dict(expected_sha256=check_bytes(*vectors())), sort_keys=True, indent=2))
