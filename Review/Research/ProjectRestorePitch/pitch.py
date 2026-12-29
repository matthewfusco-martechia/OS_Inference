"""Read-only byte arithmetic for the 32K midpoint restore. No dispatch API."""
from hashlib import sha256
import json
from math import gcd
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]/"docs/prefill/project-cycle2/evidence"
PINS = {
    "rc-32704-01": "35be0132fc24f603a25101901b34755811039f45b706bbd65bbde21ab98074da",
    "inventory-32704-01": "e3e9ed62ef14e50fef751b3ca8919760d61b92747b0122ea813f4ff4fa4d6ac9",
}
PAGE, LAYERS, HEADS, DIM = 16384, 40, 8, 128
N, STEP, OUT, CHAT_OUT = 32704, 2048, 64, 256
WIDTH, MATCH, PUBLIC = 2044, 16352, 30660
LIMIT = 2560 << 20
AGENT, CHAT = N-MATCH+OUT, STEP+CHAT_OUT
ALL = range(6)
CODES, V_META = (0, 3), (4, 5)
OLD_PITCH, CHAT_PITCH = 16896, 2560


def check(ok, why):
    if not ok:
        raise ValueError(why)


def rounded(n, size):
    return (n+size-1)//size*size


def widths(key_group=32):
    check(type(key_group) is int and key_group in (32, 64), "precision")
    return tuple(b for group in (key_group, 64) for b in (DIM//2, DIM//group*2, DIM//group*2))


def geometry(rows, key_group=32):
    """A plane spans all eight heads. Round *each* of the 240 distinct extents."""
    check(type(rows) is int and 0 < rows <= 131072, "capacity")
    result = []
    for width in widths(key_group):
        head = rows*width
        payload = HEADS*head
        result.append(dict(width=width, head_stride=head, payload=payload,
                           alignment_rows=PAGE//gcd(PAGE, HEADS*width),
                           whole_plane=rounded(payload, PAGE), individually_mapped_heads=HEADS*rounded(head, PAGE),
                           native_extent_aligned=payload % PAGE == 0))
    return result


def bank(pitch, indices=ALL, group=32, basis="whole_plane"):
    planes = geometry(pitch, group)
    return LAYERS*sum(planes[i][basis] for i in indices)


def copied_intervals(source, destination, active, width):
    """Offsets in two separately owned extents. Never use the old head pitch for the copy target."""
    check(all(type(n) is int for n in (source, destination, active, width)) and width in widths()
          and 0 < active < min(source, destination) <= max(source, destination) <= 131072, "active rows")
    return tuple((h*source*width, h*destination*width, active*width) for h in range(HEADS))


def _registered(name, row):
    root = ROOT/name

    def read(p, pin):
        check(p.resolve() == p and p.is_file() and p.stat().st_size < 16<<20, "file")
        data = p.read_bytes()
        check(sha256(data).hexdigest() == pin, "changed public receipt")
        return data

    index = json.loads(read(root/"index.json", PINS[name]))
    report = json.loads(read(root/"verified.json", index["report_sha256"]))
    meta, files = index["study"], index["files"]
    check(meta["stopped"] is False and report["complete"] and not report["release_qualified"]
          and meta["pin"] == files["plan.json"] == report["pin"]
          and meta["evidence"] == report.get("stamp", report.get("evidence")), "incomplete")
    key = f"{row:02}.json"
    plan = json.loads(read(root/"data/plan.json", files["plan.json"]))
    return plan, json.loads(read(root/"data"/key, files[key])), report


def reference():
    p, raw, report = _registered("rc-32704-01", 9)
    n = p["size"]
    row = raw["row"]
    piece = (n-1+STEP-1)//STEP
    check(n == N and (n-1+piece-1)//piece == WIDTH and PUBLIC == 15*WIDTH and MATCH == 8*WIDTH
          and row["plan"] == report["pin"] and row["action"] == "fit-edited"
          and row["boundary"] == MATCH+WIDTH and row["disk"]["restored_tokens"] == MATCH
          and p["ceiling_bytes"] == LIMIT, "wrong G64 fixture")
    mapping, agent, ticket = (bank(x, group=64) for x in (rounded(MATCH, 512), OLD_PITCH, CHAT_PITCH))
    restore, a, t, b, replace = row["admissions"]
    check([x["accepted"] for x in row["admissions"]] == [True]*4+[False]
          and restore["candidate_rows"] == a["shared_rows"] == b["shared_rows"] == MATCH
          and restore["candidate_bytes"] == a["held_prefix_bytes"] == b["held_prefix_bytes"] == mapping
          and a["tail_bytes"] == b["tail_bytes"] == t["in_flight_bytes"] == agent
          and t["shared_rows"] == 0 and t["tail_bytes"] == b["chat_reserve_bytes"] == ticket
          and b["held_private_bytes"] == agent+ticket
          and b["required_bytes"] == mapping+2*agent+2*ticket
          and replace["required_bytes"] == b["required_bytes"]+agent
          and [len(x["ids"]) for x in row["turns"]] == [CHAT_OUT, OUT, OUT, 0], "G64 bill")
    k, rec, verification = _registered("inventory-32704-01", 3)
    obs, = (e["inventory"] for e in rec["events"] if "inventory" in e)
    check(k["key_group"] == 32 and k["value_group"] == 64 and k["kv_bits"] == 4
          and k["pitch_rows"] == 512 and k["n"] == N and k["limit"] == LIMIT
          and k["prefix_rows"] == PUBLIC and k["reserve"] == bank(CHAT_PITCH)
          and k["row_bytes"] == obs["row_bytes"] == LAYERS*HEADS*sum(widths())
          and verification["inventory_verified"] and not verification["dispatch_authorized"], "inventory")
    held = obs["samples"][-1]["held"]
    check([x["pitch"] for x in held] == [30720, 2560, 2560, 512]
          and all(x["planes"] == LAYERS*6 and x["widths"] == list(widths()) and
                  x["bytes"] == bank(x["pitch"]) for x in held), "K32 extents")
    return dict(g64_observed_b=b["required_bytes"], g64_failed_controls=report["agent_quality_failures"],
                k32_inventory_pitches=[x["pitch"] for x in held], k32_row_bytes=k["row_bytes"],
                k32_restore_observed=False)


def budget(total, limit=LIMIT):
    check(type(total) is int and 0 < total < 1 << 64 and type(limit) is int and 0 < limit <= LIMIT, "bytes")
    return dict(bytes=total, remaining=limit-total, within_kv=total <= limit)


def migration(kinds):
    """Copy the completed ticket after A while holding the full future KV reserve."""
    check(kinds in (ALL, CODES), "unknown layout")
    old = bank(CHAT_PITCH, kinds)
    new = bank(CHAT, kinds)
    moved = bank(CHAT-1, kinds, basis="payload")
    before = bank(16384)+bank(OLD_PITCH)+2*bank(CHAT_PITCH)
    pending = before+new
    b = pending+bank(OLD_PITCH)
    return dict(planes=LAYERS*len(kinds), old_charge=old, new_charge=new,
                copy_active_bytes=moved, copy_read_plus_write_bytes=2*moved,
                unused_new_bytes=new-moved, old_and_new_before_b=budget(pending),
                b_while_unsettled=budget(b), b_after_independent_retirement=budget(b-old),
                retained_chat_after_retirement=bank(CHAT_PITCH)-old+new,
                a_replacement_after_b=budget(b-old+bank(OLD_PITCH)))


def retirement_bill(expected, current, *, old, new, returned, ack, active_equal, drained, authorized):
    """Conditional CPU calculation for just the 80 chat codes. Never issues a receipt.

    expected/current are a trusted scope, reader, lease, generation, old ledger, slot,
    public cap, authenticated match, private rows, branch version, private owner,
    checkpoint and execution profile. Allocation
    identities include each plane's layer position. No pointer-based identity.
    """
    m = migration(CODES)
    pending = m["b_while_unsettled"]

    def invalid():
        return dict(outcome="quarantine", b=pending, credit_granted=False)

    def valid(key):
        return (type(key) is tuple and len(key) == 13
                and all(type(x) is int and 0 < x < 1 << 64 for x in key)
                and key[5:9] == (2, PUBLIC, MATCH, CHAT-1))

    def ids(items, count):
        return (type(items) is tuple and len(items) == count and
                all(type(x) is int and 0 < x < 1 << 64 for x in items)
                and len(set(items)) == count)

    if (not valid(expected) or not valid(current) or current != expected or
            not (authorized is True and drained is True and active_equal is True) or
            not ids(old, 240) or not ids(new, 80) or set(old).intersection(new)):
        return invalid()
    selected = {(i, token) for i, token in enumerate(old) if i % 6 in CODES}
    if (type(returned) is not tuple or
            any(type(item) is not tuple or len(item) != 2 or any(type(x) is not int for x in item)
                for item in returned) or len(set(returned)) != len(returned)
            or not set(returned) <= selected):
        return invalid()
    if ack is None:
        return dict(outcome="wait_for_all_returns_and_ack", b=pending, credit_granted=False)
    # Require the same old generation, both ordered allocation inventories,
    # the exact returned bytes and a strictly newer ledger after all returns.
    if (type(ack) is not tuple or len(ack) != 5 or not valid(ack[0]) or
            not ids(ack[1], 240) or not ids(ack[2], 80) or type(ack[3]) is not int
            or type(ack[4]) is not int or not current[4] < ack[4] < 1 << 64 or
            set(returned) != selected or ack[:4] != (current, old, new, m["old_charge"])):
        return invalid()
    return dict(outcome="conditional_only", b=m["b_after_independent_retirement"], credit_granted=False)


def assessment():
    measured = reference()
    public = bank(rounded(MATCH, 512))
    agent = bank(rounded(AGENT, 512))
    reserve = bank(rounded(CHAT, 512))
    check((rounded(AGENT, 512), rounded(CHAT, 512)) == (OLD_PITCH, CHAT_PITCH), "pitches")
    base = public + 2*agent + reserve
    dual = bank(CHAT) + bank(CHAT, V_META)
    # Independent ceilings for complete allocations, with no deduction for
    # allocator cache, process samples, timing, or an apparently dead owner.
    return dict(schema=1, units="bytes", evidence=PINS, observed=measured,
                hypothetical_k32=dict(public=public, a=agent, b=agent, ticket=reserve,
                    future_ticket=reserve, ceiling=LIMIT, active_chat=bank(CHAT-1, basis="payload"),
                    active_agent=bank(AGENT-1, basis="payload"),
                    edited_without_fit=budget(bank(30720)+2*agent+2*reserve),
                    a_with_reserve=budget(public+agent+reserve), b_original=budget(base+reserve),
                    invalid_omission_of_prior_ticket=dict(incorrect_bytes=base, omitted=reserve),
                    b_if_every_head_mapped=budget(sum(bank(p, basis="individually_mapped_heads")
                                                     for p in (16384,OLD_PITCH,OLD_PITCH,CHAT_PITCH,CHAT_PITCH))),
                    after_a_code_copy=migration(CODES), after_a_full_copy=migration(ALL),
                    dual_v_metadata=dict(chat_main=bank(CHAT), extra=bank(CHAT,V_META),
                        during_a=budget(public+agent+max(dual,reserve)),
                        b_no_release_credit=budget(base+dual), b_after_return=budget(base+bank(CHAT))),
                    b_code_only_tight_new_shader=budget(base+reserve-agent+bank(AGENT,CODES)+
                                                       bank(OLD_PITCH,(1,2,4,5))),
                    b_by_plane_lower_bound=budget(base+reserve-agent+bank(AGENT))),
                planes={str(p):geometry(p) for p in (16384, OLD_PITCH, AGENT, CHAT_PITCH, CHAT)},
                process_bound=None, dispatch_allowed=False, credit_granted=False)


if __name__ == "__main__":
    print(json.dumps(assessment(), sort_keys=True, indent=2))
