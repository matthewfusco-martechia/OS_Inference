"""CPU-only preflight for the frozen two-agent experiment. No clocks or weights."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = "790c7ff616f1032342d85a3fffa095d039e9c1cee69eedd0c8128e84b2663e1c"
BASE = "888664cc3d97e8681d0f29c0c21ce7994b4ffa1b"
SOURCES = {
    "Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift":
        "673ebf8add472360f920510c79bb5da7e217a1a1b4723b42c3d3b856be77d92c",
    "Sources/OscillaEngine/ProjectPrefix.cpp":
        "df2f6ac0c55969d00c2c281f29db6140c87fac309aa163cfbeb8136a72ea923d",
    "Sources/OscillaEngine/ProjectBudget.cpp":
        "42c726c7640864665ac12709060c558f2cab381c5113d9056406f6ba34ec6012",
}
ROW = 46080
LIMIT = 2560 << 20
RESERVE = 2560 * ROW
SLOT = {"baseline": 0, "agent_b": 1, "agent_a": 0, "chat_short": 2}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def cases(fixtures=None):
    raw = (HERE/"manifest.json").read_bytes()
    check(sha256(raw).hexdigest() == MANIFEST, "fixture manifest drift")
    if fixtures is not None:
        check((fixtures/"manifest.json").read_bytes() == raw, "materialized manifest drift")
    by_size = {8192: {}, 32704: {}}
    for case in json.loads(raw)["cases"]:
        group = by_size[case["size"]]
        if fixtures is not None:
            data = (fixtures/case["path"]).read_bytes()
            check(sha256(data).hexdigest() == case["sha256"], "materialized IDs changed")
            row = json.loads(data)
            if case["name"] == "baseline":
                seed = row
            common = next((i for i, (a, b) in enumerate(zip(seed, row)) if a != b),
                          min(len(seed), len(row)))
            check(len(row) == case["length"] and common == case["common_tokens"], "ID overlap")
        group[case["name"]] = case
    return by_size


def width(n):
    check(type(n) is int and 1 <= n <= 131072-64, "invalid length")
    if n <= 2048:
        return 0  # ProjectPlan's actual short path. The manifest also records balanced(n).
    p = (n-1 + 2047)//2048
    return (n-1 + p-1)//p


def amount(n):
    # At 16 KiB pages prefix planes align at 16 KiB / (8 heads x 4 bytes).
    # Private tails align at 512 rows independent of the page size.
    return (n+511)//512 * 512 * ROW


def overlap(seed, job):
    w = width(job["length"])
    if not w or w != width(seed["length"]) or seed["project"] != job["project"]:
        return 0
    return min(seed["project_tokens"], job["project_tokens"], job["common_tokens"],
               seed["length"]-1, job["length"]-1)//w*w


def can_pass(*, bounded, blocked, passes, ready, same_owner, may_replace, reused, required):
    """A frozen single opportunity, no reordering of dependencies or slot owners."""
    return (bounded and blocked and passes == 0 and ready and same_owner and may_replace
            and reused > 0 and required <= LIMIT)


class Ledger:
    """Isolated serial reader. The test never offers an interrupt inside a turn."""
    def __init__(self, jobs):
        self.jobs = jobs
        self.slots = {}
        self.prefix = 0
        self.events = []

    def held(self):
        return self.prefix + sum(self.slots.values())

    def quote(self, name, route):
        job = self.jobs[name]
        n = job["length"]
        seed = self.jobs["baseline"]
        if route == "create":
            check(name == "baseline" and self.held() == 0, "invalid creation")
            shared, reuse = overlap(seed, job), 0
        elif route == "match":
            check(name in ("agent_a", "agent_b") and self.prefix > 0, "missing mapping")
            shared = reuse = overlap(seed, job)
        else:
            check(route == "private", "unknown route")
            shared = reuse = 0
        prefix = amount(shared) if route == "create" else 0
        tail = amount(n+64-shared)
        extra = prefix + max(tail, 2048*ROW if prefix else 0)
        # This short private ticket spends the reserve (OSC_KV_CHAT in 888664c).
        reserve = 0 if name == "chat_short" else RESERVE
        return dict(name=name, slot=SLOT[name], route=route, width=width(n),
                    held=self.held(), required=self.held()+extra+reserve,
                    candidate=prefix, tail=tail, shared=shared, reused=reuse)

    def attempt(self, name, route, replace=False):
        q = self.quote(name, route)
        slot = q["slot"]
        check(slot not in self.slots or
              (replace and slot == 0 and name == "agent_a"), "missing replacement grant")
        ok = q["required"] <= LIMIT
        if ok:
            self.prefix += q["candidate"]
            self.slots[slot] = q["tail"]
        self.events.append(dict(action="commit" if ok else "defer", **q, after=self.held()))
        return ok

    def release(self, what):
        check(self.held() > 0, "nothing to release")
        if what == "slot1":
            check(not self.prefix and set(self.slots) == {1}, "slot release would leak state")
        else:
            check(what == "all" and self.prefix > 0, "unregistered release")
        self.events.append(dict(action="owner_release", scope=what, held=self.held(), after=0))
        self.slots.clear()
        self.prefix = 0


def simulate(jobs, arm):
    check(arm in ("fifo", "bounded"), "unknown policy")
    state = Ledger(jobs)
    check(state.attempt("baseline", "create"), "seed failed")
    check(state.attempt("chat_short", "private"), "prior chat failed")
    blocked = not state.attempt("agent_b", "match")
    passed = 0
    if not blocked:
        check(state.attempt("agent_a", "match", replace=True), "second job failed")
    else:
        q = state.quote("agent_a", "match")
        if can_pass(bounded=arm == "bounded", blocked=blocked, passes=passed, ready=True,
                    same_owner=True, may_replace=True, reused=q["reused"], required=q["required"]):
            check(state.attempt("agent_a", "match", replace=True), "backfill failed")
            passed += 1
    state.release("all")
    if blocked:
        check(state.attempt("agent_b", "private"), "oldest retry failed")
        if not passed:
            state.release("slot1")
            check(state.attempt("agent_a", "private"), "later private job failed")
    runs = [e for e in state.events if e["action"] == "commit"]
    check(len(runs) == 4 and {e["name"] for e in runs} == set(SLOT), "incomplete service")
    return dict(arm=arm, size=jobs["baseline"]["size"], passes=passed,
                processed=sum(jobs[e["name"]]["length"]-e["reused"] for e in runs),
                reused=sum(e["reused"] for e in runs),
                peak_required=max(e["required"] for e in runs), events=state.events)


def report(fixtures=None, reader=None):
    if reader is not None:
        for path, pin in SOURCES.items():
            check(sha256((reader/path).read_bytes()).hexdigest() == pin, f"changed reader {path}")
    jobs = cases(fixtures)
    return dict(schema=1, base=BASE, sources=SOURCES, manifest_sha256=MANIFEST, ceiling_bytes=LIMIT, reserve_bytes=RESERVE,
                page_bytes=16384, row_bytes=ROW, output_limit=64,
                units="Bytes for all KV charges. Prompt IDs for processed, shared and reused.",
                scope="CPU estimates conditional on valid grants, publication and owner releases.",
                runs=[simulate(group, arm) for group in jobs.values() for arm in ("fifo", "bounded")])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--fixtures", type=Path, help="Also verify each generated file and ID overlap.")
    p.add_argument("--reader", type=Path, help="Also check the three source files at the pinned revision.")
    a = p.parse_args()
    print(json.dumps(report(a.fixtures, a.reader), indent=2, sort_keys=True, allow_nan=False))
