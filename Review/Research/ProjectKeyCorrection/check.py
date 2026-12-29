"""One exact post-RoPE K coordinate per group. Synthetic arithmetic only."""
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import runpy
import struct


HERE = Path(__file__).resolve().parent
PINS = {
    "ProjectRecoveryCriteria/fit.py": "86f1d2f983e3c769165f4c9cc3fa4dd0457fcfd29b5edc7e65d982e5d80facfa",
    "ProjectG32Metal/probe.py": "2d74c2676d800763b7386618d8570bc71a753e1eb8b6cb1fba36ca9150e92fed",
    "ProjectG32Metal/stage.py": "8c249f43a33f157e0138fcfec505309873f591947d86e5f0355267a3d9f5fe64",
}
for name, pin in PINS.items():
    path = HERE.parent / name
    if path.resolve(strict=True) != path or sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError("changed synthetic arithmetic helper")
F = runpy.run_path(str(HERE.parent / "ProjectRecoveryCriteria/fit.py"))
P = F["pinned"]("ProjectG32Metal/probe.py", F["PACKER"])
bf, read, bits, f32, paths = (F[k] for k in ("bf", "read", "bits", "f32", "PATHS"))
N, PITCH, LAYERS, HEADS, GROUPS, ROW = 32704, 33792, 40, 8, 4, 48640
PREFILL = tuple(range(0, 30661, 2044)) + (32703,)
FLAG = 1 << 31
QUERY_SEED = 6413982
QUERIES = 8


def require(ok, message):
    if not ok:
        raise ValueError(message)


def offset(layer, head, row, group):
    """Byte offset for the prompt-only extension in a pitched, head-major layout."""
    for v, bound in zip((layer, head, row, group), (LAYERS, HEADS, N, GROUPS)):
        require(type(v) is int and 0 <= v < bound, "sidecar bounds")
    return (((layer * HEADS + head) * PITCH + row) * GROUPS + group) * 4


def history(stage, start):
    """Eligible half-open interval [0, return value). Decode start is the append row."""
    require(type(start) is int, "row cursor")
    if stage == "prefill":
        require(start in PREFILL, "prefill start")
        return start
    require(stage == "decode" and N <= start < N + 63, "decode start")
    return N


def location(stage, start, layer, query_head, row, group):
    """Return no address for current prompt rows or generated feedback."""
    stop = history(stage, start)
    require(type(layer) is int and 0 <= layer < LAYERS and
            type(group) is int and 0 <= group < GROUPS and
            type(query_head) is int and 0 <= query_head < HEADS * 5 and
            type(row) is int and row >= 0, "attention address")
    if stage == "prefill":
        end = N if start == N-1 else min(start + 2044, N-1)
        require(row < end, "future row")
    else:
        require(row <= start, "future row")
    return offset(layer, query_head // 5, row, group) if row < stop else None


def budget():
    # One 32-bit field per group. No model tensors or large arrays are allocated here.
    extra = LAYERS * HEADS * GROUPS * 4
    require(PITCH == P["CAPACITY"] and PITCH * HEADS * GROUPS * 4 % 16384 == 0, "pitch")
    require(ROW == LAYERS * HEADS * (64 + 8 + 8 + 64 + 4 + 4), "K32/V64 layout")
    full = PITCH * (ROW + extra)
    reserve = 2560 * (ROW + extra)
    nominal = full + reserve
    require(nominal < 2560 << 20, "nominal KV ceiling")
    selections = N * extra // 4
    return dict(prompt_rows=N, forced_final_rows=N + 63, pitch_rows=PITCH,
                slots_per_row=extra // 4, correction_bytes_per_row=extra,
                selections=selections, candidate_coordinates=selections * 32,
                stored_prompt_bytes=N * extra, inactive_sidecar_bytes=(PITCH - N) * extra,
                pitched_sidecar_bytes=PITCH * extra, stock_kv_bytes=PITCH * ROW,
                corrected_kv_bytes=full, stock_reserve_bytes=2560 * ROW,
                total_with_stock_reserve_bytes=full + 2560 * ROW,
                corrected_reserve_bytes=reserve, total_with_corrected_reserve_bytes=nominal,
                nominal_headroom_bytes=(2560 << 20) - nominal,
                prefill_bytes_one_read_per_historical_slot=sum(history("prefill", s)
                                                                for s in PREFILL) * extra,
                decode_bytes_one_read_per_historical_slot=sum(history("decode", N + s)
                                                               for s in range(63)) * extra,
                measured_peak_bytes=None, measured_latency_s=None)


def stock(words):
    """Use both frozen scalar encoders and both possible BF16 evaluation orders."""
    require(type(words) in (list, tuple) and len(words) == 32, "input shape")
    src = [read(w) for w in words]
    require(not any(0 < (w & 0x7fff) < 128 for w in words), "unsupported subnormal")
    try:
        packed, scale, bias, native = P["oracle"](words)
        require((packed, scale, bias) == P["release_fields"](words), "packer disagreement")
        old = F["reconstruct"](F["unpack"](packed), scale, bias)
        require(list(map(bits, old[0])) == native, "unpacker disagreement")
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError("unsupported range") from exc
    return src, (tuple(packed), scale, bias), old


def choose(words, native):
    """Before seeing a query, select the first largest FP32 absolute error."""
    error = [abs(f32(read(w) - v)) for w, v in zip(words, native, strict=True)]
    require(len(error) == 32 and all(map(math.isfinite, error)), "operand")
    j = error.index(max(error))
    return (FLAG | j << 16 | words[j]) if error[j] else 0


def apply(old, word):
    """A zero word leaves dense operands intact. Reject invalid flag and spare bits."""
    require(type(word) is int and 0 <= word < 2**32, "sidecar dtype")
    if word == 0:
        return old
    require(word & 0xffe00000 == FLAG, "sidecar tag")
    lane, raw = (word >> 16) & 31, word & 65535
    require(not 0 < (raw & 0x7fff) < 128, "unsupported subnormal")
    value = read(raw)
    return tuple([*v[:lane], value, *v[lane + 1:]] for v in old)


def replay(words, fields, mode, word):
    """Audit a local synthetic receipt. All modes retain the original affine fields."""
    require(mode in ("off", "shadow", "correct"), "mode")
    _, original, old = stock(words)
    require(type(fields) is tuple and len(fields) == 3 and type(fields[0]) is tuple and
            all(type(x) is int for x in (*fields[0], *fields[1:])) and fields == original,
            "modified affine fields")
    require(type(word) is int and word == (0 if mode == "off" else choose(words, old[0])),
            "changed selection")
    return apply(old, word if mode == "correct" else 0)


def address_probe():
    """Touch a few synthetic groups across pitch boundaries without allocating a cache."""
    slots = {}
    for layer in (0, LAYERS - 1):
        for head in range(HEADS):
            for pos in (0, 2043, 2044, 30659, 30660, 32702, 32703):
                for group in range(GROUPS):
                    index = offset(layer, head, pos, group)
                    require(index not in slots, "overlapping addresses")
                    slots[index] = (layer, head, pos, group)
    reads = 0
    for (layer, head, pos, group) in slots.values():
        for q in range(head * 5, (head + 1) * 5):
            for stage, start in (("prefill", N-1), ("decode", N), ("decode", N+62)):
                idx = location(stage, start, layer, q, pos, group)
                if stage == "prefill" and pos == N-1:
                    require(idx is None, "overwritten live row")
                else:
                    require(slots[idx] == (layer, head, pos, group), "wrong group")
                    reads += 1
    return dict(unique_slots=len(slots), checked_reads=reads)


def dot(q, x):
    """Fixed synthetic FP32 tree, with no assumption about a device reduction order."""
    return F["tree"](f32(a*b) for a, b in zip(q, x, strict=True))


def counterexample():
    # Equal lanes cancel exactly under q. Correcting only the first breaks cancellation.
    q = [1., -1.] + [0.] * 30
    a = list(map(bf, [0.375] * 30 + [0., 1.]))
    b = list(map(bf, [0., 1/128] + [0.] * 30))
    result = {}
    for words in (a, b):
        src, fields, old = stock(words)
        word = choose(words, old[0])
        new = replay(words, fields, "correct", word)
        for path, x, y in zip(paths, old, new):
            r = result.setdefault(path, dict(exact=[], stock=[], corrected=[]))
            for label, vec in (("exact", src), ("stock", x), ("corrected", y)):
                r[label].append(dot(q, vec))
    for r in result.values():
        require(r["exact"][0] == r["stock"][0] == 0 and r["exact"][1] < 0 and
                r["stock"][1] < 0 and r["corrected"][0] < r["corrected"][1],
                "missing cancellation reversal")
    return result


def analyze():
    stats = {p:dict(sse_before=0., sse_after=0., changed=0, dot_better=0,
                    dot_equal=0, dot_worse=0, worse_coordinates=0) for p in paths}
    rng = random.Random(QUERY_SEED)
    checksum = sha256()
    groups = selected = 0
    for words in F["synthetic"]():
        src, fields, old = stock(words)
        word = choose(words, old[0])
        groups += 1
        selected += int(word != 0)
        checksum.update(struct.pack("<4IHHI", *fields[0], fields[1], fields[2], word))
        for mode in ("off", "shadow"):
            plain = replay(words, fields, mode, word if mode == "shadow" else 0)
            require([list(map(bits, v)) for v in plain] == [list(map(bits, v)) for v in old],
                    "control drift")
        new = replay(words, fields, "correct", word)
        queries = [[read(bf(rng.randrange(-256, 257) / 128)) for _ in range(32)]
                   for _ in range(QUERIES)]
        for path, x, y in zip(paths, old, new):
            s = stats[path]
            before = F["error"](src, x)[1]
            after = F["error"](src, y)[1]
            changed = [j for j in range(32) if bits(y[j]) != bits(x[j])]
            require(not changed or (word and changed == [(word >> 16) & 31]
                                    and bits(y[changed[0]]) == words[changed[0]] << 16),
                    "replacement scope")
            s["worse_coordinates"] += sum(abs(a-c) > abs(a-b)
                                          for a, b, c in zip(src, x, y, strict=True))
            require(after <= before and not s["worse_coordinates"], "worse component")
            s["sse_before"] += before
            s["sse_after"] += after
            s["changed"] += bool(changed)
            for q in queries:
                target = dot(q, src)
                e, f = abs(dot(q, x) - target), abs(dot(q, y) - target)
                s["dot_better" if f < e else "dot_worse" if f > e else "dot_equal"] += 1
    require(groups == 160 and 0 < selected < groups, "fixture coverage")
    for s in stats.values():
        s["sse_saved_pct"] = 100 * (1 - s["sse_after"] / s["sse_before"])
    return dict(schema=1, scope="synthetic only", groups=groups, selected=selected,
                helpers=PINS, query_seed=QUERY_SEED, queries_per_group=QUERIES,
                affine_and_extension_sha256=checksum.hexdigest(), arithmetic=stats,
                rank_reversal=counterexample(), storage=budget(), addresses=address_probe(),
                model_executed=False,
                physical_trial_authorized=False, quality_claim=False)


if __name__ == "__main__":
    print(json.dumps(analyze(), allow_nan=False, sort_keys=True, indent=2))
