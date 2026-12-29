"""Negative-only foreground allowance check for two published RestoreCap panels."""
from dataclasses import dataclass, fields
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
PEAK = HERE.parent / "ProjectRestorePeak/check.py"
PEAK_SHA = "521df113ecf6f9474eb8cc8ef325db78ef3e1e45425802d19017961bbdd49e26"
INDEX = {
    8192: "e578c8de1d0b82539eb1c68439ef13c31c8a7d8baaa1551ea3f81a3a101bd33c",
    32704: "35be0132fc24f603a25101901b34755811039f45b706bbd65bbde21ab98074da",
}
ROW = 46080
TICKET = 2560 * ROW
CAP = 192 << 20
SITES = (6, 7, 8, 9)
U64 = (1 << 64) - 1


def require(ok, why):
    if not ok:
        raise ValueError(why)


def number(x, minimum=0):
    require(type(x) is int and minimum <= x <= U64, "unsigned integer")
    return x


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode("ascii")).hexdigest()


def excursion(before, after):
    """Bounds on the increase over entry active memory within a single MLX epoch."""
    require(number(before["point"]) == 5 and number(after["point"]) == 6 and
            number(before["offset_ns"]) < number(after["offset_ns"]), "window")
    start, end = number(before["active"]), number(after["active"])
    prior, high = number(before["peak"]), number(after["peak"])
    require(start <= prior <= high and end <= high, "invalid high water")
    # A plateau could come entirely from earlier work. The two active reads
    # still give a lower bound. Even contact at an endpoint supplies no new high.
    raised = high > prior
    lower = high if raised else max(start, end)
    return dict(new_high=raised, entry_active=start, exit_active=end,
                prior_high=prior, exit_high=high,
                rise_lower=lower-start, rise_upper=high-start,
                residual_after_full_kv=(
                    max(0, high-start-TICKET) if raised and end-start == TICKET else None))


def _threshold(window):
    amount = window["residual_after_full_kv"]
    require(window["new_high"] and amount is not None and amount > 0, "unresolved foreground window")
    return amount


@dataclass(frozen=True, slots=True)
class Case:
    size: int
    index: int
    profile: str
    parent_prompt: str
    ticket_prompt: str
    before: str
    pickup: str
    prefix: int
    flight: int
    residual: int


def _case(plan, link, i, record, fresh):
    """Use only authenticated records. Return scalar fields, no IDs or prompt text."""
    n = plan["size"]
    row = record["row"]
    chat, agent, receiver, *_ = row["turns"]
    _, a, t, b, *_ = row["admissions"]
    require([chat["role"], agent["role"], receiver["role"]] == ["chat", "a", "b"]
            and [agent["slot"], receiver["slot"], chat["slot"]] == [0, 1, 2]
            and agent["start_ns"] < chat["start_ns"] < chat["first_ns"] <= chat["last_ns"]
            < chat["end_ns"] < agent["first_ns"] < agent["end_ns"] < receiver["start_ns"],
            "nested service")
    require(chat["length"] == 2048 and chat["limit"] == len(chat["ids"]) == 256
            and chat["status"] == "served" and chat["usage"]["active_tokens"] == 2303
            and chat["usage"]["current_private_bytes"] == 2303*ROW
            and chat["usage"]["reused"] == chat["usage"]["prefix_used"] == 0
            and chat["prompt_sha256"] == fresh["prompt_sha256"] == plan["fixtures"]["chat"]["prompt_sha256"]
            and chat["ids"] == fresh["ids"]
            and chat["usage"]["cache_sha256"] == fresh["usage"]["cache_sha256"]
            and agent["prompt_sha256"] == plan["fixtures"]["a1" if i >= 8 else "a0"]["prompt_sha256"],
            "wrong question, private state or control")
    public, flight = a["held_prefix_bytes"], a["tail_bytes"]
    require(a["accepted"] is t["accepted"] is True and a["held_private_bytes"] == 0
            and t["held_prefix_bytes"] == public and t["held_private_bytes"] == 0
            and t["in_flight_bytes"] == flight
            and t["tail_bytes"] == a["chat_reserve_bytes"] == TICKET
            and t["required_bytes"] == a["required_bytes"] == public+flight+TICKET
            and b["held_private_bytes"] == flight+TICKET
            and b["required_bytes"] == public+flight+TICKET+b["tail_bytes"]+TICKET
            and b["chat_reserve_bytes"] == TICKET, "reservation transfer")
    identity = digest([link, n, i, plan["jobs"][i], plan["profile"], plan["platform"],
                       plan["build"]["binary"], row["boundary"], agent["prompt_sha256"],
                       chat["prompt_sha256"], a, t])
    return dict(size=n, index=i, profile=identity, parent_prompt=agent["prompt_sha256"],
                ticket_prompt=chat["prompt_sha256"], before=digest(a), pickup=digest(t),
                prefix=public, flight=flight)


def _panel(m, n):
    folder = m["ARCHIVE"] / f"rc-{n}-01"
    index = json.loads(m["data_file"](folder/"index.json", INDEX[n]))
    link = index["study"]
    verified = json.loads(m["data_file"](folder/"verified.json", index["report_sha256"]))
    p, terminal, records = m["sealed"](folder/"data", link["pin"], link["evidence"], index["files"])
    require(link["kind"] == "restore-cap" and link["stopped"] is False
            and verified["complete"] and verified["terminal"] == terminal and len(records) == 10
            and all(verified[k] == link[k] for k in ("pin", "evidence"))
            and not any(verified[k] for k in ("live_admission", "chat_quality_assessed", "release_qualified"))
            and verified["original_failure_retained"] and p["size"] == n
            and p["cap_at_indices"] == list(SITES) and p["cap_bytes"] == CAP
            and p["profile"] == "restore-service-phase-cap-v1", "panel")
    controls = records[4]["row"]["turns"]
    require(len(controls) == 1 and controls[0]["role"] == "chat", "standalone")
    observations, cases = [], []
    for i in (4, *SITES):
        rec = records[i]
        m["OBS"]["complete"](n, i, rec, m["estimate"])
        by = {x["point"]: x for x in rec["phases"]["marks"]}
        before, after = by[5], by[6]
        window = excursion(before, after)
        applied = i in SITES
        require(before["limit"] == after["limit"] == (CAP if applied else by[0]["limit"]),
                "cache policy")
        item = dict(index=i, policy_applied=applied, mlx=window,
                    cache_at_exit=after["cache"], limit_at_exit=after["limit"],
                    sampled_whole_process_peak=rec["trace"]["sampled_peak_bytes"])
        if applied:
            geometry = _case(p, link, i, rec, controls[0])
            # An uncapped control or another process never fills a missing window.
            cases.append(Case(**geometry, residual=_threshold(window)))
            b = rec["row"]["admissions"][3]
            item.update(profile=geometry["profile"], kv_at_reservation=rec["row"]["admissions"][1]["required_bytes"],
                        kv_at_pickup=rec["row"]["admissions"][2]["required_bytes"],
                        b_held_private=b["held_private_bytes"], b_kv_including_next_ticket=b["required_bytes"],
                        b_accepted=b["accepted"])
        observations.append(item)
    return tuple(cases), dict(size=n, plan=link["pin"], evidence=link["evidence"],
                              binary=p["build"]["binary"], observations=observations,
                              original_agent_failures=verified["agent_quality_failures"])


@lru_cache(maxsize=1)
def _verified():
    require(PEAK.resolve() == PEAK and sha256(PEAK.read_bytes()).hexdigest() == PEAK_SHA, "replay code")
    replay = runpy.run_path(str(PEAK))
    m = replay["M"]
    # Includes original stopped run, stage, cross-size controls and original sampler checks.
    peak = replay["check"](m["ARCHIVE"]/"rc-32704-01/data")
    short, a = _panel(m, 8192)
    long, b = _panel(m, 32704)
    report = dict(schema=1, units="bytes", panels=[a, b], ticket_storage=TICKET,
                  ticket_logical_active=2303*ROW, original_32k_overshoot=peak["observed_overshoot_original_bytes"],
                  scratch_upper_bound=None, chat_quality_assessed=False, dispatch_allowed=False,
                  fallback_allowed=False, allocation_credit=False)
    return short+long, json.dumps(report, sort_keys=True, indent=2, allow_nan=False)


def review():
    """Return a new JSON-safe copy of the evidence report."""
    return json.loads(_verified()[1])


def profile(size, index):
    """Retrieve a fixed loaded case. Fresh controls can never supply the allowance."""
    for case in _verified()[0]:
        if (number(size), number(index)) == (case.size, case.index):
            return case
    raise ValueError("unsupported profile")


@dataclass(frozen=True, slots=True)
class Lease:
    device: int
    reader: int
    scope: int
    generation: int
    lease: int
    ledger: int
    agent_owner: int
    ticket_owner: int
    issued_ns: int
    expires_ns: int

    def validate(self):
        for field in fields(self):
            number(getattr(self, field.name), 1)
        require(self.agent_owner != self.ticket_owner and self.issued_ns < self.expires_ns, "lease")


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Trusted host input. Each charge is (role, reservation ID, bytes)."""
    lease: Lease
    profile: str
    now_ns: int
    authorized: bool
    request: int
    slot: int
    owner: int
    prompt_sha256: str
    admission: dict
    charges: tuple


class Gate:
    """One serial attempt. A clean result still leaves every positive authority unresolved."""
    def __init__(self, size, index, lease):
        require(type(lease) is Lease, "owner")
        lease.validate()
        self.case, self.lease = profile(size, index), lease
        self._next = "reserve"
        self._pending = None

    def cancel(self):
        self._next = self._pending = None

    def reserve(self, s):
        return self._review(s, "reserve")

    def pickup(self, s):
        return self._review(s, "pickup")

    def _review(self, s, site):
        prior, expected = self._pending, self._next
        self.cancel()  # A malformed, revoked or duplicate attempt consumes the opportunity.
        require(site == expected and type(s) is Snapshot and type(s.lease) is Lease, "transition")
        s.lease.validate()
        case, lease = self.case, self.lease
        require(s.lease == lease and s.authorized is True and
                lease.issued_ns <= number(s.now_ns) < lease.expires_ns, "lost authority")
        first = site == "reserve"
        require(type(s.profile) is str and s.profile == case.profile and
                number(s.slot) == (0 if first else 2) and
                number(s.owner) == (lease.agent_owner if first else lease.ticket_owner) and
                type(s.prompt_sha256) is str and
                s.prompt_sha256 == (case.parent_prompt if first else case.ticket_prompt) and
                type(s.admission) is dict and
                digest(s.admission) == (case.before if first else case.pickup), "wrong request or KV")
        number(s.request, 1)
        # These are reservation identities. The first three reconcile the planner
        # exactly once. The last two are non-fungible, additional MLX allowances.
        kinds = (("prefix", "parent", "reserved_kv", "route", "foreground") if first else
                 ("prefix", "flight", "ticket_kv", "paused", "route"))
        require(type(s.charges) is tuple and len(s.charges) == len(kinds), "partial ledger")
        entries = {}
        for charge in s.charges:
            require(type(charge) is tuple and len(charge) == 3, "charge")
            kind, backing, amount = charge
            require(type(kind) is str and kind in kinds and kind not in entries, "role")
            entries[kind] = (number(backing, 1), number(amount, 1))
        owned = tuple(entries[k] for k in kinds)
        sizes = tuple(x[1] for x in owned)
        require(len({x[0] for x in owned}) == len(kinds) and sum(sizes) <= U64, "alias or overflow")
        require(sizes[:3] == (case.prefix, case.flight, TICKET), "KV funding")
        require(sizes[4] >= case.residual, "foreground shortfall")
        if first:
            self._pending = (s.request, s.now_ns, owned)
            self._next = "pickup"
        else:
            request, tick, approved = prior
            require(s.request != request and s.now_ns > tick and owned == approved, "stale transfer")
        return dict(site=site, status="unresolved", observed_residual_bytes=case.residual,
                    allowance_bytes=sizes[4], kv_required_bytes=sum(sizes[:3]),
                    dispatch_allowed=False, fallback_allowed=False, allocation_credit=False)


if __name__ == "__main__":
    print(_verified()[1])
