"""Static admission and ordering over a sealed public-prefix length corpus. CPU only."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "docs/prefill/project-cycle/evidence/length-mix.json"
BASE = HERE.parent / "ProjectPrefixPlan/compare.py"
if sha256(BASE.read_bytes()).hexdigest() != "f04b6fc37a069bfa27f9419cab30a85f7d4c5d2315f0b0ab04c6be5ac6597c76":
    raise ValueError("changed balanced planner")
P = runpy.run_path(str(BASE))
check, pages, ROW, LIMIT = [P[k] for k in ("require", "pages", "ROW", "LIMIT")]
OUTPUT = P["OUTPUTS"]
WINDOW, MAX_EXTRA_INPUT = 8, 2 * P["STEP"]
CHAT = pages(41 + OUTPUT) * ROW
RESERVE = pages(2048 + 256) * ROW
POLICIES = ("fifo", "blocked", "bounded")


@dataclass(frozen=True)
class Ticket:
    number: int
    role: str
    n: int
    cap: int
    # Trusted test harness supplies all of these independently of prompt content.
    scope: tuple  # owner, project, checkpoint, execution profile, grant epoch, maximum public rows
    public: str   # equality through cap attested by the pinned corpus
    independent: bool = True


@dataclass(frozen=True)
class Wave:
    seed_request: int
    seed_held: int
    reused: int
    required: int       # simultaneous history request, possibly denied
    admitted_peak: int  # includes chat reserve
    retained_peak: int  # committed bytes, excludes reserve
    deferred: bool


def charge(a, b):
    """One seed and one distinct private receiver. Both keep their old chunk lists."""
    check(a.role != b.role and a.number != b.number, "same private request or slot")
    same = a.scope == b.scope and a.public == b.public and a.cap == b.cap and bool(a.public)
    x, y = (P["plan"](t.n, t.cap) for t in (a, b))
    hit = P["hit"](x, y, a.cap, a.cap) if same else 0
    prefix = pages(x.published)*ROW
    seed = pages(a.n + OUTPUT - x.published)*ROW
    receiver = pages(b.n + OUTPUT - hit)*ROW
    seed_peak = CHAT + prefix + max(seed, P["STEP"]*ROW if prefix else 0) + RESERVE
    held = CHAT + prefix + seed
    required = held + receiver + RESERVE
    check(seed_peak <= LIMIT, "seed cannot fit")
    if required <= LIMIT:
        return Wave(seed_peak, held, hit, required, max(seed_peak, required), held+receiver, False)
    # No allocation on refusal. Only model the subsequent private run after
    # the seed owner explicitly releases the prefix and private history.
    retry = CHAT + pages(b.n + OUTPUT)*ROW
    check(retry + RESERVE <= LIMIT, "private retry cannot fit")
    return Wave(seed_peak, held, 0, required, max(seed_peak, retry+RESERVE), max(held, retry), True)


def authorize(tickets, grant):
    check(type(grant) is tuple and len(grant) == 6 and all(grant) and grant[-1] in P["CAPS"].values(),
          "unknown project grant")
    check(all(t.scope == grant and t.independent is True and type(t.number) is int and
              0 <= t.number < 16 and t.role == "AB"[t.number%2] and
              type(t.cap) is int and 0 <= t.cap <= grant[-1] and t.cap < t.n
              for t in tickets), "scope, role or dependency")


def next_action(pair, grant, *, second, safe, held_bytes, release_due, chat=None, released_seed=None):
    """Query one drained dispatch boundary. The host supplies current authority and physical holds."""
    check(len(pair) == 2, "pair")
    authorize(pair, grant)
    check(type(held_bytes) is int and CHAT <= held_bytes <= LIMIT, "invalid physical hold")
    check(type(second) is type(safe) is type(release_due) is bool, "invalid lane state")
    if not safe:
        return "wait_for_drain", 0
    if chat is not None:
        owner, authorized, n, out = chat
        check(owner == grant[0] and authorized is True and type(n) is type(out) is int and
              1 <= n <= 2048 and 1 <= out <= 256, "unapproved private chat")
        required = held_bytes + pages(n+out)*ROW
        return ("private_chat" if required <= LIMIT else "wait_for_capacity"), required
    if release_due:
        return "wait_for_owner", 0
    wave = charge(*pair)
    if released_seed is not None:
        check(second and wave.deferred and held_bytes == CHAT and
              released_seed == (grant, pair[0].number), "wrong owner release or stale request")
        return "retry_private", CHAT + pages(pair[1].n + OUTPUT)*ROW + RESERVE
    if not second:
        check(held_bytes == CHAT, "unreleased prior wave")
        return "create", wave.seed_request
    check(held_bytes == wave.seed_held, "missing seed or owner release")
    return ("deny_until_release" if wave.deferred else "receive"), wave.required


def simulate(order):
    """All waves require an explicit release after delivery. No overlapping live waves."""
    starts, waves, work = {}, [], 0
    for left, right in zip(order[::2], order[1::2], strict=True):
        wave = charge(left, right)
        waves.append(wave)
        starts[left.number] = work
        work += left.n
        starts[right.number] = work
        work += right.n - wave.reused
    return dict(hits=sum(w.reused > 0 for w in waves), deferrals=sum(w.deferred for w in waves),
                processed=work, before=starts, waves=waves)


def choose(ready, policy):
    """Return a committed order for a disjoint prefix of at most eight independent jobs."""
    check(policy in POLICIES and 2 <= len(ready) <= WINDOW and len(ready)%2 == 0, "ready window")
    oldest = ready[:2]
    if policy == "fifo":
        return oldest
    direct = charge(*oldest)
    if direct.reused or (policy == "blocked" and not direct.deferred):
        return oldest
    choices = []
    for length in range(4, len(ready)+1, 2):
        group = ready[:length]
        # One younger receiver can pass. Freeze every displaced ticket in FIFO
        # order before considering another promotion, including the old head.
        move = [group[0], group[-1], *group[1:-1]]
        if not charge(*move[:2]).reused:
            continue
        old, new = simulate(group), simulate(move)
        added = max(new["before"][k]-v for k, v in old["before"].items())
        saved = old["processed"] - new["processed"]
        if (saved > 0 and new["hits"] > old["hits"] and new["deferrals"] <= old["deferrals"]
                and added <= MAX_EXTRA_INPUT):
            choices.append((-saved, length, move))
    return min(choices)[2] if choices else oldest


def evaluate(tickets, policy, grant):
    """Plan a ready batch, conditional on authenticated grants and explicit owner releases."""
    check(len(tickets) == len({t.number for t in tickets}) == 16, "missing or duplicate ticket")
    authorize(tickets, grant)
    check(all(a.role != b.role for a,b in zip(tickets, tickets[1:])), "nonalternating roles")
    order = []
    while len(order) < len(tickets):
        start = len(order)
        order.extend(choose(tickets[start:start+WINDOW], policy))
    fifo, proposed = simulate(tickets), simulate(order)
    before = proposed["before"]
    old_positions = {t.number: i for i,t in enumerate(tickets)}
    waits = [before[k]-v for k,v in fifo["before"].items()]
    later = [i-old_positions[t.number] for i,t in enumerate(order)]
    check(len(before) == 16 and set(before) == set(old_positions) and max(later) <= 1 and
          max(waits) <= MAX_EXTRA_INPUT and proposed["processed"] <= fifo["processed"], "delay bound")
    waves = proposed["waves"]
    peak = max(w.admitted_peak for w in waves)
    check(next_action(order[:2], grant, second=False, safe=True, held_bytes=peak-RESERVE,
                      release_due=True, chat=(grant[0], True, 2048, 256)) == ("private_chat", peak),
          "lost chat capacity")
    return dict(order=[t.number for t in order], hits=proposed["hits"], misses=8-proposed["hits"],
                covered_rows=[w.reused for w in waves], processed_ids=proposed["processed"],
                saved_ids=fifo["processed"]-proposed["processed"],
                max_extra_prior_input_ids=max(waits), max_later_places=max(later),
                delayed_jobs=sum(x > 0 for x in waits),
                denied_then_private=proposed["deferrals"], admitted_peak_with_reserve_bytes=peak,
                max_held_after_commit_bytes=max(w.retained_peak for w in waves),
                max_requested_pair_bytes=max(w.required for w in waves))


def ready(layout):
    # The original matcher tested the project's identical public IDs for
    # both roles. The question number, role and suffix length never change.
    scope = ("synthetic-owner", "orchard", "Qwen3-14B-4bit-128K", "balanced-affine4-g64", 1,
             layout["cap"])
    return [Ticket(i, "AB"[i%2], layout["lengths"][i%2][i], layout["cap"], scope,
                   "verified-public-"+str(layout["base_ids"])) for i in range(16)]


def compare(layout):
    batch = ready(layout)
    grant = batch[0].scope
    original = {method: evaluate(batch, method, grant) for method in POLICIES}
    sensitivity = {}
    for method in POLICIES:
        runs = [evaluate([batch[(i+d*j)%16] for j in range(16)], method, grant)
                for d in (1,-1) for i in range(16)]
        savings = [r["saved_ids"] for r in runs]
        sensitivity[method] = dict(orders=len(runs), fewer_input_ids=sum(s > 0 for s in savings),
            unchanged=savings.count(0), more_input_ids=sum(s < 0 for s in savings),
            saved_ids_range=[min(savings), max(savings)], hits=sum(x["hits"] for x in runs),
            denied_then_private=sum(x["denied_then_private"] for x in runs),
            max_extra_prior_input_ids=max(x["max_extra_prior_input_ids"] for x in runs))
    return dict(base=layout["base_ids"], layout=layout["private"], cap=layout["cap"],
                distinct_pair_matches=layout["ordered_distinct"]["eligible"], original=original,
                rotations_and_reversals=sensitivity)


def report():
    raw = DATA.read_bytes()
    # This also reconstructs all 1,090 reference matcher and budget tuples.
    P["compare"](raw)
    return dict(schema=1, corpus=P["CORPUS"], window=WINDOW, extra_input_limit=MAX_EXTRA_INPUT,
                row_bytes=ROW, ceiling_bytes=LIMIT, prior_chat_bytes=CHAT, reserve_bytes=RESERVE,
                layouts=[compare(x) for x in json.loads(raw)["layouts"]], release_qualified=False)


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
