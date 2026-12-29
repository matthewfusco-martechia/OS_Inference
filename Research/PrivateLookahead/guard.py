"""Offline content veto for one proposed combined decode-8 cancellation.

Inputs are trusted, in-memory observations. This cannot establish custody, issue a
permission, settle an allocation or authenticate a device trace.
"""

from dataclasses import dataclass
from hashlib import sha256


WIDTHS = {"g64": (64, 4, 4, 64, 4, 4), "k32": (64, 8, 8, 64, 4, 4)}
HEADS = 8
PITCH = 512
PROMPT = 160
ACTIVE = 166


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


@dataclass(frozen=True)
class Picture:
    layout: str
    prompt: bytes
    active: bytes
    ahead: bytes
    zero_tail_from: int


def picture(layout, planes):
    """Hash plane-major then head-major in private memory. No raw-byte output."""
    require(type(layout) is str and layout in WIDTHS, "unknown layout")
    require(type(planes) in (list, tuple) and len(planes) == 240, "plane count")
    prompt, active, ahead = sha256(), sha256(), sha256()
    zeros = memoryview(bytes(PITCH * 64))
    zero_from = PROMPT
    for index, plane in enumerate(planes):
        width = WIDTHS[layout][index % 6]
        stride = width * PITCH
        require(type(plane) is bytes and len(plane) == HEADS * stride, "plane extent")
        view = memoryview(plane)
        for head in range(HEADS):
            rows = view[head * stride:(head + 1) * stride]
            prompt.update(rows[:PROMPT * width])
            active.update(rows[:ACTIVE * width])
            ahead.update(rows[ACTIVE * width:(ACTIVE + 1) * width])
            # Do not exempt any row from the initial zero-fill check. After
            # decode only the six consumed rows and one lookahead may differ.
            if rows[PROMPT * width:] != zeros[:(PITCH - PROMPT) * width]:
                zero_from = ACTIVE + 1
                require(rows[zero_from * width:] == zeros[:(PITCH - zero_from) * width],
                        "write beyond drained cursor")
    return Picture(layout, prompt.digest(), active.digest(), ahead.digest(), zero_from)


def segment(lane):
    """Expected witness events for the two specific depth-two native calls."""
    require(lane in ("creator", "chat"), "unknown segment")
    if lane == "creator":
        absolute, shared, limit, delivered = 32704, 30660, 8, 8
    else:
        absolute, shared, limit, delivered = PROMPT, 0, 64, 7
    events = [(lane, "emit", 1)]
    issued = 0
    for step in range(delivered - 1):
        while issued < min(limit - 1, step + 2):
            events.append((lane, "submit", absolute + issued, absolute - shared + issued))
            issued += 1
        events.append((lane, "wait", step))
        stop = lane == "chat" and step + 2 == delivered
        events.append((lane, "stop" if stop else "emit", step + 2))
    for pending in range(delivered - 1, issued):
        events.append((lane, "drain", pending))
    return tuple(events + [(lane, "returned")])


PHASES = ("evaluated", "drained", "committed", "creator_aborted",
          "before_reconcile", "before_detach")


def check_trace(actual, expected):
    require(type(actual) is tuple and actual == expected and
            all(type(got) is tuple and all(type(a) is type(b) for a, b in zip(got, want))
                for got, want in zip(actual, expected)), "wrong cursor or callback order")


def check_picture(p, layout):
    require(type(p) is Picture and type(p.layout) is str and p.layout == layout
            and type(p.zero_tail_from) is int and p.zero_tail_from in (PROMPT, ACTIVE + 1)
            and all(type(h) is bytes and len(h) == 32 for h in (p.prompt, p.active, p.ahead)),
            "picture identity")


def review(layout, fresh_trace, fresh_drained, events, captures):
    """Require fresh parity + retained bytes across an exact one-shot abort.

    Events and phase reads must be supplied independently from trusted hooks.
    No user-supplied digest or event is suitable as authority.
    """
    require(type(layout) is str and layout in WIDTHS, "unknown layout")
    check_picture(fresh_drained, layout)
    check_trace(fresh_trace, segment("chat"))
    expected = (segment("creator") + (("chat", "evaluated"),) + segment("chat")
                + (("chat", "committed"), ("creator", "cancel"),
                   ("creator", "checkpoint_rejected"), ("creator", "abort_once")))
    check_trace(events, expected)
    require(type(captures) is tuple and len(captures) == len(PHASES), "phase coverage")
    for item, phase in zip(captures, PHASES):
        require(type(item) is tuple and len(item) == 2 and type(item[0]) is str
                and item[0] == phase, "phase order")
        state = item[1]
        check_picture(state, layout)
        if phase == "evaluated":
            require(state.prompt == fresh_drained.prompt and state.zero_tail_from == PROMPT,
                    "private prefill or initial padding")
        else:
            require(state == fresh_drained, "drained private content changed")
    row = 40 * HEADS * sum(WIDTHS[layout])
    return dict(layout=layout, active_bytes=ACTIVE * row, ahead_bytes=row,
                untouched_bytes=(PITCH - ACTIVE - 1) * row, chat_charge=PITCH * row,
                creator_tail_charge=2560 * row, public_charge=30720 * row,
                pending_bytes=(30720 + 2560 + PITCH) * row, grant_bytes=0,
                live_authority=False, release_qualified=False)
