"""Stdlib supplement to SharedReceiverCheck. Counts and admission, never a launch or result seal."""
import argparse
import json
from pathlib import Path
import re

STAGE = "37f99c52db96135a7353cda40f32580c401c0170d10b8ad2e7ef73d9ba53474b"
PROFILE = "qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-k32v64-shared-v1"
NAMES = ("agent_a", "agent_b", "chat_short")
SLOTS = ((0,), (1,), (2,), (0, 1, 2), (1, 0, 2))
PROMPTS = (
    "52558da3ef355969ae5cbf86b9425cb0d6677e839a7cc6b01dd4362805ac1e23",
    "541d71c0db95154ad460e0c92db3fea2292990133c277c617d750829e731a3b7",
    "94031ac13a24bbea0fc7181a480e6f104f2b566f7ea6f4f5ef8bae54bc392391",
)
ROW = 40 * 8 * (64 + 8 + 8 + 64 + 4 + 4)
RESERVE = 2560 * ROW
HIT = 15 * 2044


def require(ok, why):
    if not ok:
        raise ValueError(why)


def encode(o):
    return (json.dumps(o, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def expected(index, arm):
    require(type(index) is int and 0 <= index < 5 and arm in ("stock", "packed"), "unknown arm or case")
    packed = arm == "packed"
    slots = SLOTS[index]
    order = slots if index < 3 else (slots[0], 2, slots[1], slots[1])
    attempts = []
    for i, slot in enumerate(order):
        match = HIT if i >= 2 else 0
        n = 0 if slot == 2 else (32704 - 1 - match + 2043) // 2044
        active = n if packed else 0
        attempts.append(dict(slot=slot, matched=match, creating=index >= 3 and i == 0, chunks=n,
                             stock=n-active, products=39*5*active, fused=39*active))
    return dict(schema=1, run=f"32704-receiver-{index:03d}", arm=arm,
                execution=PROFILE + ("-m5-projections-fused-v1" if packed else ""), attempts=attempts)


def check_marker(raw, index, arm):
    obj = expected(index, arm)
    require(type(raw) is bytes and raw == b"M5_SHARED_PACKED " + encode(obj),
            "unexpected projection receipt, missing line or other stderr")
    return obj


def admission(loaded, sequence, slot):
    """Independent KV forecast at allocation and retention. Amounts in bytes."""
    chat = slot == 2
    shared = HIT if loaded and not chat else 0
    candidate = 30720 if loaded and sequence == 0 else 0
    paused = 33280 if loaded and chat else 0
    held = paused + (33792 if loaded and sequence == 1 else 0)
    n = 160 if chat else 32704
    tail = ((n - shared + 64 + 511) // 512) * 512
    chunk = 2048 if candidate else 0
    extra = candidate + max(tail, chunk)
    peak = (held + extra) * ROW
    receipt = dict(held=held*ROW, paused=paused*ROW, shared_rows=shared, reserve=RESERVE,
                   page=16384, limit=2560 << 20, candidate=candidate*ROW, chunk=chunk*ROW,
                   tail=tail*ROW, extra=extra*ROW, peak=peak, required=peak+(0 if chat else RESERVE))
    retained = (33792, 36352, 512)[sequence] if loaded else tail
    return receipt, retained * ROW


def fields(event, **items):
    require(type(event) is dict and all(k in event and encode(event[k]) == encode(v)
                                        for k, v in items.items()), "unexpected route, audit or admission")


def check_route(raw, index, arm, events):
    """Cross-check the receipt against the normal events before the parent service verifier."""
    receipt = check_marker(raw, index, arm)
    slots, loaded = SLOTS[index], index >= 3
    require(type(events) is list and len(events) == len(slots), "wrong turn count")
    final, required = {}, []
    for seq, (slot, row) in enumerate(zip(slots, events)):
        q, allocated = admission(loaded, seq, slot)
        required.append(q["required"])
        n = 160 if slot == 2 else 32704
        fields(row, schema=1, route="combined", run=receipt["run"], sequence=seq, case=NAMES[slot],
               size=32704, length=n, slot=slot, prompt_sha256=PROMPTS[slot], forced=False,
               share=loaded, priority=loaded, reuse_enabled=loaded and slot != 2,
               eligible=loaded, service="layer" if loaded else "alone", sharing="shared" if loaded else "alone",
               trigger="contract" if loaded else "alone", owner_denied=True, deferral=None, boundary_rows=0,
               reused=HIT if loaded and seq == 1 else 0, allocated_bytes=allocated, admission=q)
        ids, h = row.get("ids"), row.get("cache_sha256")
        stops = {151643, 151645}
        require(type(ids) is list and len(ids) == (7 if slot == 2 else 28) and
                all(type(i) is int and 0 <= i < 151936 for i in ids) and ids[-1] in stops
                and not stops.intersection(ids[:-1]) and type(h) is str and re.fullmatch("[0-9a-f]{64}", h)
                and h != "0" * 64 and all(v["cache_sha256"] != h for v in final.values()),
                "invalid stopped IDs or active digest")
        fields(row, active_tokens=n+len(ids)-1)
        final[str(slot)] = dict(active_tokens=row["active_tokens"], cache_sha256=h)
    tx = None
    if loaded:
        a, b, ticket = events
        tx = a.get("contract")
        held = {str(slot): final[str(slot)] for slot in (slots[0], 2)}
        fields(tx, before=held, after=held, admission=b["admission"], ids=b["ids"][:4], removals=1, revoked_calls=3)
        polls = a.get("layer_events_ns")
        require(type(polls) is list and 1 <= len(polls) <= 39, "missing foreground polling")
        fields(ticket, start_ns=polls[-1])
    for row in events:
        fields(row, final=final, contract=tx)
    return dict(receipt=receipt, retained_bytes=events[1 if loaded else 0]["allocated_bytes"],
                max_required_bytes=max(required), reserve_bytes=RESERVE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stderr", type=Path, required=True)
    parser.add_argument("--events", type=Path, help="JSON array of the original decoded combined rows")
    parser.add_argument("--arm", choices=["stock", "packed"], required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    raw = args.stderr.read_bytes()
    r = (check_route(raw, args.index, args.arm, json.loads(args.events.read_bytes()))
         if args.events else check_marker(raw, args.index, args.arm))
    print(encode(r).decode(), end="")
