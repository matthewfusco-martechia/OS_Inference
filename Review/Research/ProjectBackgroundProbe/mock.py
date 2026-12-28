"""Synthetic clocks and accounting for a checker fixture. Never a device observation."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STOP = ROOT / "docs/prefill/project-cycle/evidence/stop-8192"
SEAL = "1e438d3a722b9b707e934c26070b61fafb13ac11df966871e29b9c6a2c9cd0b6"
NAMES = ("agent_a", "agent_b", "chat_short")


def refs():
    def record(name, expected):
        raw = (STOP/name).read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError("changed natural-stop control")
        return json.loads(raw)
    registry = record("registry.json", SEAL)
    controls = []
    for slot, case in enumerate(NAMES):
        name = f"{slot+3:02}.json"
        event, = record(name, registry["files"][name])["events"]
        if event["slot"] != slot or event["case"] != case or event["forced"] is not False:
            raise ValueError("control order")
        controls.append({k:event[k] for k in ("slot","case","prompt_sha256","cache_sha256","ids","active_tokens")})
    return controls


def mock():
    """Relative nanoseconds since a synthetic spawn. All delivered IDs are public controls."""
    cases = refs()
    row, cap = 46080, 6144
    reserve = 2560*row
    prefix = 0
    tails, active = {}, {}
    turns, audits = [], {}
    clock = 3_000_000_000
    now = clock

    def audit():
        return {str(i): {k: cases[i][k] for k in ("active_tokens","cache_sha256")} for i in active}

    for i, slot in enumerate([0,1,2,2,0]):
        if i == 4:
            audits.update(after_stale=audit(), after_refusal=audit())
            release = now + 1_000_000_000
            released = release + 12_000_000
            now = released + 50_000_000
            prefix, tails, active = 0, {2:tails[2]}, {2:active[2]}
            audits.update(retained=audit(), after_challenge=audit())
        case = cases[slot]
        chat = slot == 2
        shared = 0 if chat else cap
        n = 128 if chat else 8192
        held = prefix + sum(tails.values())
        candidate, chunk = (cap*row, 2048*row) if slot == 0 else (0,0)
        tails[slot] = (512 if chat else 2560)*row
        active[slot] = (case["active_tokens"] - shared)*row
        extra = candidate + max(chunk, tails[slot])
        prefix += candidate
        admission = dict(held=held, candidate=candidate, chunk=chunk, tail=tails[slot], extra=extra,
                         peak=held+extra, required=held+extra+(0 if chat else reserve), paused=0,
                         limit=2560<<20, reserve=reserve, shared_rows=shared, page=16384)
        first = now + [12_000,3500,185][slot]*1_000_000
        stamps = [first + k*40_000_000 for k in range(len(case["ids"]))]
        end = stamps[-1] + 30_000_000
        turns.append(dict(**case, admission=admission, reused=cap if slot==1 else 0,
                          prefix_used=shared, shared_tokens=cap, processed=n-(cap if slot==1 else 0),
                          private_bytes=sum(active.values()), allocated_bytes=prefix+sum(tails.values()),
                          start_ns=now, begin_ns=now+500_000, first_ns=first, visible_ns=first+20_000,
                          last_ns=stamps[-1], end_ns=end, token_times_ns=stamps, peak_mlx_bytes=1<<30))
        now = end + 20_000_000
        if i == 2:
            audits["before"] = audit()
    audits["final"] = audit()
    return dict(schema=1, mode="background-release", n=8192, owner_denied=True,
                clock_ns=clock, release_ns=release, released_ns=released,
                end_ns=turns[-1]["end_ns"], audited_ns=now, turns=turns, audits=audits,
                retained_charge_bytes=512*row,
                checks=dict(stale_denied=True, owner_refused=True, replay_denied=True,
                            retained_denied=True, retained_callbacks=0, approvals=2))
