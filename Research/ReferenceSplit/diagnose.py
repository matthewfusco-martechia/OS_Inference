"""Reconstruct the isolated M5 failure from synthetic inputs. Never a passing control."""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import runpy
import struct

HERE = Path(__file__).resolve().parent
RECORD = "ef9b9af9c4e2c15b0cc50e5f2863cf50bca4ffc81ff0f552993629ddc2b7c0f0"
REFERENCE = "225956bea24c0544ff32e178238b2b3b837027f05f0bb1602c4ce693c6839d01"
PACKED = "6f3d9c08b82be07b74719928ad43cd4ec55d9188e24b6e40b450fc1aec40d51a"
SPLIT = "2a033a822c2fe00118ffae66de99baea0062ae11772c12dd0298829442aeba6b"
UNIT = 1 << 23


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def canonical(row):
    return json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)


def load():
    src = HERE.parent / "ReferenceControl/reference.py"
    need(digest(src.read_bytes()) == REFERENCE, "reference drift")
    return runpy.run_path(str(src))


def record(path, pin):
    raw = path.read_bytes()
    need(digest(raw) == pin, "record drift")
    return json.loads(raw)


def operands(raw):
    """BF16 to exact integers, with exponents -7 for A and -16 for B."""
    need(type(raw) is bytes and len(raw) == 1536, "tile size")
    values = []
    for i, (half,) in enumerate(struct.iter_unpack("<H", raw)):
        value, = struct.unpack("<f", struct.pack("<I", half << 16))
        scaled = value * (128 if i < 256 else 65536)
        need(scaled.is_integer(), "grid")
        values.append(int(scaled))
    rows = [values[i:i+16] for i in range(0, 768, 16)]
    return rows[:16], rows[16:]


def compact(matrix):
    """An empirical map for this one fixture. It discards half the source rows."""
    need(len(matrix) in (16, 32) and all(len(row) == 16 for row in matrix), "shape")
    out = []
    for i in range(len(matrix)):
        row = matrix[8 * (i // 16) + i % 8]
        out.append([x for k, x in enumerate(row) if (k // 2) % 2 == (i // 8) % 2])
    return out


def product(left, right):
    return [[sum(x*y for x, y in zip(a, b, strict=True)) for b in right] for a in left]


def wire(matrix):
    need(len(matrix) == 16 and all(len(r) == 32 for r in matrix), "result shape")
    words = [v for row in matrix for v in row]
    need(all(type(x) is int and abs(x) <= 2**24 for x in words), "FP32 grid")
    return struct.pack("<512f", *(v / UNIT for v in words))


def rank(matrix):
    """Rational rank, independent of an SVD tolerance."""
    basis = {}
    for values in matrix:
        row = list(map(Fraction, values))
        for j, x in enumerate(row):
            if not x:
                continue
            if j not in basis:
                basis[j] = [v / x for v in row]
                break
            for k in range(j, len(row)):
                row[k] -= x * basis[j][k]
    return len(basis)


def verify_observation(row, ref, reconstructed, ideal):
    """Consistency check on the redacted record. Raw receipts were reviewed separately."""
    need(row["input"] == ref["INPUT"], "wrong input")
    need(row["hardware"]["shape"] == [16, 32, 16] and row["hardware"]["threads"] == 32, "geometry")
    compiler = row["compiler"]
    need(compiler["source"] == ref["CONTROL"] and compiler["host_source"] == ref["HOST"], "build")
    need(compiler["math"] == "-fno-fast-math" and compiler["mode"] == "offline", "compiler mode")
    first = row["first_attempt"]
    need(first["child"] == -25 and first["signal"] == "SIGXFSZ" and first["arithmetic"] is None
         and first["stdout_bytes"] == 0 and first["final_sample"] is None
         and first["terminal_swap"] is None and first["wrapper"] == first["supervisor"] == 1,
         "lost interruption")
    done = row["completed"]
    need(canonical(done["exits"]) == canonical(dict(child=0, wrapper=0, supervisor=0, reap=0,
                                                    arithmetic_verifier=1)), "process status")
    need(done["contained"] is done["lock_released"] is True and done["stderr_bytes"] == 0
         and done["stdout_bytes"] == len(reconstructed) == 2048, "incomplete process")
    need(done["ac"] is True and min(done["charge_percent"], done["memory_free_percent"]) >= 32
         and done["swap_delta_pages"] == [0, 0], "power, memory or swap")
    cpu, gpu = done["cpu_idle_percent"], done["gpu_busy_percent"]
    need(len(cpu) == len(gpu) == 4 and all(len(x) == 2 and 65 <= min(x) <= max(x) <= 100 for x in cpu)
         and all(0 <= x <= 15 for x in gpu), "load")
    names, ns = zip(*done["events_ns"], strict=True)
    need(names == ("R", "startup", "G", "D", "final", "E", "eof", "reap", "outer")
         and all(type(n) is int for n in ns) and all(a < b for a, b in zip(ns, ns[1:]))
         and 0 < ns[0] <= 10**9 and ns[7] <= 20*10**9 and ns[7]-ns[5] <= 10**9
         and max(ns[2]-ns[0], ns[5]-ns[3]) <= 1_500_000_000, "barriers")
    samples = done["samples_us_resident_wired_mapped_compressed"]
    need(len(samples) == 2, "sample count")
    prev = 0
    for (us, rss, wired, mapped, compressed), slot in zip(samples, (0, 3), strict=True):
        t = us * 1000
        need(ns[slot] < t < ns[slot+1] and 0 < t-prev <= 1_500_000_000, "sample coverage")
        need(0 <= mapped <= rss < 12 << 30 and 0 <= wired <= rss and compressed == 0, "memory")
        prev = t
    need(ns[7]-prev <= 1_500_000_000, "last gap")
    result = ref["arithmetic"](16, reconstructed, ideal)
    need(digest(reconstructed) == SPLIT and canonical(result) == canonical(row["arithmetic"])
         and result["different_words"] == 512 and result["finite"] and not result["exact"],
         "unexpected arithmetic")
    need(canonical(row["decision"]) == canonical(dict(reference="reject", k5120="blocked",
         role="retired", mixed_timing=False, model=False, service=False)), "promotion")
    return max(s[1] for s in samples)


def replay():
    ref = load()
    ref["sources"]()
    row = record(HERE / "observed.json", RECORD)
    packed = record(HERE.parent / "QueryTile/observed.json", PACKED)
    raw, ideal = ref["fixture"](16)
    need(digest(raw) == packed["inputs"]["tile_sha256"]
         and digest(ideal) == packed["observed"]["sha256"], "packed control")
    a, b = operands(raw)
    full = product(a, b)
    split = product(compact(a), compact(b))
    need(wire(full) == ideal, "scalar disagreement")
    peak = verify_observation(row, ref, wire(split), ideal)
    # The two diagonal quadrants retain complementary inner products.
    pairs = 0
    for i in range(8):
        for j in range(16):
            c = 16 * (j // 8) + j % 8
            need(full[i][j] == split[i][c] + split[i+8][c+8], "diagonal pair")
            pairs += 1
    common = set(sum(full, [])) & set(sum(split, []))
    changes = sum(x*y < 0 for x, y in zip(sum(full, []), sum(split, []), strict=True))
    return dict(output_sha256=digest(wire(split)), reconstructed=512, incorrect=512,
                shared_values=len(common), opposite_signs=changes, paired_entries=pairs,
                rank_full=rank(full), rank_split=rank(split), sampled_resident_max=peak,
                disposition="reject")


if __name__ == "__main__":
    print(canonical(replay()))
