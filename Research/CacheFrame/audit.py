"""Replay only the public three-frame synthetic fixture. No worker or model access."""
import hashlib
import json
from pathlib import Path
import struct

SOURCE = "28ca29fc8223bba2a18a162c4d83c9b3e04494f156348d2c1d92589585634da4"
BODY = "9f3eeef0bdb76301c7422328b7c2b80fef539156d23ce3e1d981a7ca346207c7"
STDOUT = "8c7051d0c790f4ceab3044740b341b4b5fcdff8abc0584a726f2b840388fd9d9"
FRAMES = (
    "1a37c949ffa53be48c60f1c35f5a347dc004938d45a3b2df6ef0cb145d3250f2",
    "cc94d58a4ea0fca082e9d5b4919026ebadbe6120e3d9d63a41b3e999a29bdeb7",
    "b3153340ba783513b431d0ae5027ed03054172d089d0f1cced7aa588b24426b0",
)
STAGES = (99, 0, 1, 2, 3, 12, 13)
OFFSETS_MS = (620, 640, 650, 690, 1750, 1880, 1890)
ORIGINAL = 2 << 30
CAP = 192 << 20
LIMITS = (
    (0,) * 7,
    (0,) + (ORIGINAL,) * 6,
    (0, ORIGINAL, CAP, CAP, CAP, CAP, ORIGINAL),
)
HEADER = struct.Struct("<8s7Q32s")
MARK = struct.Struct("<12Q")
SIZE = 776


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_source(data):
    """Check the shared Swift guard-through-return body including its closing brace."""
    require(type(data) is bytes and sha(data) == SOURCE, "fixture source")
    start = data.index(b"    guard arm < 3,")
    body = data[start:data.index(b"\n\n@main", start) + 1]
    require(body.count(b"300 + arm") == 1, "fixture field")
    reference = body.replace(b"300 + arm", b"UInt64(getpid())")
    require(sha(reference) == BODY, "encoder body")


def expected():
    """Construct all fields independently of Swift and any observed output."""
    output = bytearray()
    for i, limits in enumerate(LIMITS):
        output.extend(HEADER.pack(b"OS144V1\0", i, 300 + i, 4097, 4096, 5632,
                                  5632 * 46080, 4096 * 46080, bytes(range(32))))
        for code, ms, limit in zip(STAGES, OFFSETS_MS, limits):
            t = ((1000, 5000, 9000)[i] + ms) * 1_000_000
            output.extend(MARK.pack(code, t, t + 1, limit, 200, 10, 260,
                                    150, 310, 200, 270, t + 5))
        output.extend(b"END144V1")
    return bytes(output)


def verify(raw):
    """Check byte equality and return only public synthetic lengths and digests."""
    require(type(raw) is bytes and len(raw) == 3 * SIZE, "stdout length or type")
    check_source(Path(__file__).with_name("WireFixture.swift").read_bytes())
    reference = expected()
    digests = []
    for i, pin in enumerate(FRAMES):
        start = i * SIZE
        frame = raw[start:start + SIZE]
        require(frame == reference[start:start + SIZE], f"frame {i} differs")
        digests.append(sha(frame))
        require(digests[-1] == pin, f"frame {i} reference drift")
    require(sha(raw) == STDOUT, "stdout digest")
    return dict(source_sha256=SOURCE, stdout_bytes=len(raw), stdout_sha256=STDOUT,
                frame_sha256=digests)


if __name__ == "__main__":
    print(json.dumps({"offline_reference": verify(expected())}, indent=2))
