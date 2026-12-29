"""Independent row accounting for the 14 K32/V64 combined commands.

Without --data, report planned KV only. With --data, cross-check the events
after independent evidence replay. This does not certify a capture, model,
clock, answer, GPU memory peak or cache digest.
"""

import argparse
import json
from pathlib import Path
import re


N, STEP, LIMIT = 32704, 2048, 64
PAGE, CEILING = 16384, 2560 << 20
HEADS, LAYERS, DIM = 8, 40, 128
# Two 4-bit payloads, each with its own BF16 scale and bias per group.
PLANES = tuple(b for g in (32, 64) for b in (DIM // 2, 2 * (DIM // g), 2 * (DIM // g)))
ROW = HEADS * LAYERS * sum(PLANES)
SLOTS = ("agent_a", "agent_b", "chat_short")
LENGTHS = (N, N, 160)
PROMPT = (
    "52558da3ef355969ae5cbf86b9425cb0d6677e839a7cc6b01dd4362805ac1e23",
    "541d71c0db95154ad460e0c92db3fea2292990133c277c617d750829e731a3b7",
    "94031ac13a24bbea0fc7181a480e6f104f2b566f7ea6f4f5ef8bae54bc392391",
)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _ceil(n, d):
    return (n + d - 1) // d


def _pitch(n, quantum=512):
    return _ceil(n, quantum) * quantum


# Reserve the last prompt token for logits and allow only complete authorized
# chunks through the end of the public project. The chat has no public cap.
WIDTH = _ceil(N - 1, _ceil(N - 1, STEP))
PUBLIC = (30660 // WIDTH) * WIDTH
MAP_ROWS = _pitch(PUBLIC, PAGE // (HEADS * min(PLANES)))
RESERVE = _pitch(STEP + 256) * ROW


def commands():
    """Reconstruct the allowlist without importing any staging/collector code."""
    schedule = [("forced", "0", "0", "alone", slot) for slot in SLOTS]
    schedule += [("natural", "0", "0", "alone", slot) for slot in SLOTS]
    schedule += [("forced", "1", "1", trigger, *SLOTS) for trigger in ("read-250", "decode-8")]
    schedule += [("natural", a, b, trigger, *SLOTS) for a, b, trigger in (
        ("1", "1", "contract"), ("0", "0", "read-250"), ("1", "1", "read-250"),
        ("1", "0", "read-250"), ("0", "1", "read-250"), ("1", "1", "decode-8"))]
    return [["combined", f"32704-sharedk32-{i:03d}", *s] for i, s in enumerate(schedule)]


def _charge(slot, sharing, retained, paused=0):
    """Inputs in rows. Match a Reservation's published units, including bytes."""
    public = PUBLIC if sharing and slot != 2 else 0
    candidate = MAP_ROWS if slot == 0 and public else 0
    chunk = STEP if candidate else 0
    tail = _pitch(LENGTHS[slot] + LIMIT - public)
    # The creation chunk is released before the final private tail exists.
    extra = candidate + max(chunk, tail)
    peak = (retained + paused + extra) * ROW
    return dict(candidate=candidate * ROW, chunk=chunk * ROW, tail=tail * ROW,
                held=(retained + paused) * ROW, paused=paused * ROW, extra=extra * ROW,
                peak=peak, required=peak + (0 if slot == 2 else RESERVE),
                shared_rows=public, reserve=RESERVE, page=PAGE, limit=CEILING)


def plan(index, counts=None):
    """Return per-turn charges in report order. Counts include the last ID.

    Retention is at the final all-slot audit before the contract's revocation.
    Natural active rows are unknown until supplied with observed counts.
    """
    _check(type(index) is int and 0 <= index < 14, "unregistered command")
    cmd = commands()[index]
    _, run, mode, s, p, trigger, *names = cmd
    share, priority, forced = s == "1", p == "1", mode == "forced"
    slots = [SLOTS.index(name) for name in names]
    alone = len(slots) == 1
    if counts is None and forced:
        counts = [LIMIT] * len(slots)
    if counts is not None:
        _check(isinstance(counts, (list, tuple)) and len(counts) == len(slots) and
               all(type(c) is int and 1 <= c <= LIMIT and (not forced or c == LIMIT)
                   for c in counts), "invalid emitted counts")
        _check(trigger != "decode-8" or counts[0] > 8, "missing resumed ID")
        _check(trigger != "contract" or counts[1] >= 4, "short retry")
    # Model admissions and publications separately. The nested chat publishes
    # first; A's unpublished, paused work is charged but does not belong to T.
    charges, allocated, retained = {}, {}, {}
    denied = None

    def commit(slot, charge):
        _check(charge["required"] <= CEILING, "admitted over capacity")
        retained[slot] = (charge["candidate"] + charge["tail"]) // ROW
        allocated[slot] = sum(retained.values()) * ROW
        charges[slot] = charge

    first = _charge(slots[0], share, 0)
    if priority:
        commit(2, _charge(2, False, 0, first["extra"] // ROW))
    commit(slots[0], first)
    if not alone:
        attempt = _charge(1, share, sum(retained.values()))
        _check((attempt["required"] > CEILING) == (not share), "unexpected admission")
        if attempt["required"] > CEILING:
            denied = attempt
            del retained[0]  # Explicit owner release after a denied B.
            attempt = _charge(1, False, sum(retained.values()))
        # The contract first cancels B. It never commits this branch and
        # repeats the identical admission after checking A and T.
        commit(1, attempt)
        if not priority:
            commit(2, _charge(2, False, sum(retained.values())))
    turns = []
    for sequence, slot in enumerate(slots):
        private_start = LENGTHS[slot] - charges[slot]["shared_rows"]
        active = None if counts is None else LENGTHS[slot] + counts[sequence] - 1
        turns.append(dict(
            schema=1, route="combined", size=N, run=run, sequence=sequence,
            case=SLOTS[slot], slot=slot, length=LENGTHS[slot], prompt_sha256=PROMPT[slot],
            forced=forced, owner_denied=True, boundary_rows=0, share=share, priority=priority,
            eligible=not alone, sharing="alone" if alone else "shared" if share else "disabled",
            service="alone" if alone else "fifo" if not priority else
                    "decode" if trigger == "decode-8" else "layer", trigger=trigger,
            reuse_enabled=share and slot != 2, reused=PUBLIC if share and slot == 1 else 0,
            active_tokens=active, allocated_bytes=allocated[slot], admission=charges[slot]))
        _check(private_start + LIMIT <= charges[slot]["tail"] // ROW, "private overflow")
    # Shared active rows count only once, while per-slot hashes include the
    # complete logical prefix. The last emitted prediction never entered KV.
    active = None if counts is None else (
        sum(t["active_tokens"] for t in turns if t["slot"] in retained) - (PUBLIC if share else 0))
    rows = sum(retained.values())
    peak = max(q["peak"] for q in charges.values())
    required = max(q["required"] for q in charges.values())
    return dict(index=index, command=cmd, turns=turns, denied=denied, row_bytes=ROW,
                peak_rows=peak // ROW, peak_bytes=peak,
                max_required_bytes=required, max_required_rows=required // ROW,
                retained_slots=sorted(retained), retained_rows=rows, retained_bytes=rows * ROW,
                active_rows=active, active_bytes=None if active is None else active * ROW,
                revoked_after_audit=trigger == "contract",
                resume_private_row=N - PUBLIC + 7 if trigger == "decode-8" else None)


def _expect(record, expected, context):
    """Strict integer vs boolean equality, including nested receipts."""
    _check(type(record) is dict and expected.keys() <= record.keys(), context + " missing fields")
    subset = {k: record[k] for k in expected}
    _check(json.dumps(subset, sort_keys=True) == json.dumps(expected, sort_keys=True),
           context + " mismatch")


def verify(index, events):
    """Check already-replayed events against exact slot and ledger invariants."""
    _check(type(events) is list and len(events) == len(plan(index)["turns"]), "event count")
    counts, states = [], {}
    for event in events:
        _check(type(event) is dict, "invalid event")
        ids = event.get("ids")
        _check(type(ids) is list and 1 <= len(ids) <= LIMIT and
               all(type(i) is int and 0 <= i < 151936 for i in ids), "bad IDs")
        if not event.get("forced"):
            stops = {151643, 151645}
            _check(not stops.intersection(ids[:-1]) and (len(ids) == LIMIT or ids[-1] in stops),
                   "unnatural stop")
        counts.append(len(ids))
    report = plan(index, counts)
    for turn, event in zip(report["turns"], events):
        _expect(event, turn, turn["case"])
        digest = event.get("cache_sha256")
        _check(type(digest) is str and re.fullmatch("[0-9a-f]{64}", digest) and
               digest != "0" * 64, "missing cache hash")
        states[str(turn["slot"])] = dict(active_tokens=turn["active_tokens"], cache_sha256=digest)
    final = {str(i): states[str(i)] for i in report["retained_slots"]}
    prior = {k: v for k, v in states.items() if k == "0" or k == "2" and events[0]["priority"]}
    for event in events:
        _expect(event, dict(final=final, deferral=events[0].get("deferral"),
                            contract=events[0].get("contract")), "replicated audit")
        if report["denied"]:
            _expect(event["deferral"], dict(admission=report["denied"], callbacks=0, before=prior,
                    after=prior, retained={k: v for k, v in prior.items() if k != "0"}), "deferral")
        else:
            _check(event["deferral"] is None, "unexpected deferral")
        if report["revoked_after_audit"]:
            _expect(event["contract"], dict(admission=report["turns"][1]["admission"],
                    before=prior, after=prior, ids=events[1]["ids"][:4], removals=1, revoked_calls=3),
                    "cancellation/retry")
        else:
            _check(event["contract"] is None, "unexpected cancellation")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="already replayed NN.json records")
    data = parser.parse_args().data
    results = []
    for i in range(len(commands())):
        result = (verify(i, json.loads((data / f"{i:02d}.json").read_bytes())["events"])
                  if data else plan(i))
        results.append(result)
    print(json.dumps(results, sort_keys=True, separators=(",", ":")))
