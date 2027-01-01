"""Compare two full, position-tagged layer-zero traces without a Metal device."""

from hashlib import sha256
import struct


HEADS = (21, 32, 9, 4)
WORDS = 768
SLOTS = 2 * 2 * 4 * 64 * 3
BYTES = 4 * WORDS * SLOTS
CONTEXT = 2048 * 40 * 128 * 2
RECORD = struct.Struct("<768I")
FILL = 0xFFFFFFFF
FIELD = (("header", 16), ("logits", 48), ("masked", 80), ("probabilities", 112),
         ("previous", 240), ("scaled", 368), ("first_carry", 496),
         ("last_carry", 624), ("normalized", 752), ("unused", WORDS))


def require(value, name):
    if not value:
        raise ValueError(name)


def coordinate(i):
    require(type(i) is int and 0 <= i < SLOTS, "record index")
    block, slot = divmod(i, 3)
    sub, lane = divmod(block, 64)
    band, rank = divmod(sub, 4)
    chunk, tail = divmod(band, 2)
    origin = chunk * 2048 + tail * 1984
    return chunk, origin + lane, HEADS[rank], slot, origin + (slot - 1) * 32


def record(counts, index, ref, trial):
    """Check both streams independently, then compare uint32 words including signed zeros."""
    c, row, h, slot, start_key = coordinate(index)
    for values in (ref, trial):
        require(len(values) == WORDS, "record width")
        if start_key < 0:
            require(values == (FILL,) * WORDS, "absent slot was written")
            continue
        tags = (0x61363257, c, row, h, start_key, int(slot != 0), slot, h // 5)
        require(values[:8] == tags, "stale or reordered position")
        last = 752 if slot == 2 else 624
        require(values[last:] == (FILL,) * (WORDS - last), "overrun")
        if slot != 2:
            require(values[14] == FILL, "early reciprocal")
        for k in range(8, last):
            if k != 14 or slot == 2:
                require((values[k] & 0x7f800000) != 0x7f800000, "nonfinite field")
    if start_key < 0:
        return None
    first = None
    begin = 0
    for name, end in FIELD:
        width = 0 if name == "unused" or (name == "normalized" and slot < 2) else end - begin
        counts["active_fields"][name] += width - int(name == "header" and slot < 2)
        if ref[begin:end] != trial[begin:end]:
            for offset in range(begin, end):
                if ref[offset] != trial[offset]:
                    counts["different"][name] += 1
                    if first is None:
                        first = [row, h, slot, name, offset - begin]
        begin = end
    counts["occupied"] += 1
    return first


def counters():
    return dict(occupied=0, active_fields=dict.fromkeys(dict(FIELD), 0),
                different=dict.fromkeys(dict(FIELD), 0))


def compare(ref, trial):
    require(type(ref) is bytes and type(trial) is bytes and len(ref) == len(trial) == BYTES,
            "two complete traces required")
    out = counters()
    first = None
    for index, (a, b) in enumerate(zip(RECORD.iter_unpack(ref), RECORD.iter_unpack(trial), strict=True)):
        mismatch = record(out, index, a, b)
        if first is None:
            first = mismatch
    same = not any(out["different"].values())
    require(same == (first is None) == (ref == trial), "direct equality")
    require(out["occupied"] == 2816 and sum(out["active_fields"].values()) == 1886464, "coverage")
    return dict(out, first=first, same=same, total_words=SLOTS * WORDS,
                digests=[sha256(x).hexdigest() for x in (ref, trial)])


def check_outputs(stock, native, rebuilt):
    """Require plain and observed output on both paths to match the actual MLX contexts."""
    require(len(stock) == 2 and all(type(x) is bytes and len(x) == CONTEXT for x in stock), "MLX blocks")
    size = 4 * CONTEXT
    for output in (native, rebuilt):
        require(type(output) is bytes and len(output) == size + BYTES, "output extent")
        for i in range(4):
            require(memoryview(output)[i * CONTEXT:(i + 1) * CONTEXT] == stock[i % 2],
                    "context mismatch")
    result = compare(native[size:], rebuilt[size:])
    require(result["same"] == (native == rebuilt), "output comparison")
    return result
