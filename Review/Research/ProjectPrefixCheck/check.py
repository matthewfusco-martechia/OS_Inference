"""Recheck the 32K shared hit with three B tickets, independent controls and unchanged A."""
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from types import FunctionType
import runpy

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "ProjectPathCheck"
STAGE = "7aed1a293d31d706954d77aed21cd2334d0aede645ea0aad0a34300898fb8cf5"
MANIFEST = "7c9d136c7a58fafadaf56e9e4c61043251d0fff9a7df261cb1c11551b0f7032b"
PREFIX = "0afd387a4ae945825e7fca125cdf38a551f574d8f4cceb9c0d05ed3361983594"
SENDER = "8faf3413f1c24b88fafc4662a537143a577f87979b912149299d0b0b29149649"


def require(path, pin):
    if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError("source drift " + path.name)


require(HERE / "stage.py", STAGE)
require(BASE / "sender_study.py", SENDER)
require(BASE / "prefix.py", PREFIX)
G = runpy.run_path(str(HERE / "stage.py"))
B = runpy.run_path(str(BASE / "prefix.py"))
L, V, Pilot = B["L"], B["V"], B["Prefix"]
read, digest, check, S = (L[k] for k in ("read", "digest", "check", "S"))
jobs = G["schedule"]()
N = G["N"]
direct_fields = """schema run n mode slot owner_denied prompt_sha256 cache_sha256 limit ids
    active_tokens reused shared admission allocated_bytes clock_ns begin_ns first_ns visible_ns
    token_times_ns last_ns end_ns peak_mlx_bytes audited_ns final"""


def inputs(ctx):
    reg, tok, _, files = ctx
    data = S["cases"](ctx, N)
    work = reg["classic"]["work"]
    b = data["agent_b"]
    raw = files[b["path"]]
    check(b["sha256"] == digest(raw) == G["OLD"] and b["fact_offsets"][-1] == 32655, "base prompt")
    ids = reg["parse"](raw)
    starts = [j + 1 for j in range(30660, 32655) if ids[j] == 624]
    check(len(starts) == 152 and (starts[0], starts[-1]) == (30666, 32638), "private lines")
    lo, hi = starts[0], starts[-1]
    cases = []
    for shift, cut, ticket, changed, pin in G["VARIANTS"]:
        check(cut == starts[shift] and ticket not in work["SECRETS"].values(), "rotation or identity")
        q = ids[:lo] + ids[cut:hi] + ids[lo:cut] + ids[hi:]
        encode = lambda t: tok.encode(t, add_special_tokens=False).ids
        check(encode(tok.decode(q[lo:hi])) == q[lo:hi], "private line split")
        q[32655:32661] = encode(ticket)
        facts = [*b["expected"][:-1], ticket]
        check(len(q) == N and digest(work["encoded"](q)) == pin and q[:30660] == ids[:30660]
              and sum(a != c for a, c in zip(ids, q, strict=True)) == changed
              and all(tok.decode(q[j:j+6]) == value for j, value in zip(b["fact_offsets"], facts, strict=True)),
              "unregistered suffix")
        case = dict(b, sha256=pin, expected=facts, rotated_lines=shift, changed_ids=changed,
                    public_sha256=digest(work["encoded"](q[:30660])), source_sha256=b["sha256"])
        case["source_path"] = case.pop("path")
        cases.append(case)
    return cases


def privacy(ctx, ids, own=None):
    private = {x[2] for x in G["VARIANTS"]} | {"275943"}
    for skip in (True, False):
        text = ctx[1].decode(ids, skip_special_tokens=skip)
        check(not any(s in text for s in private - {own}), "crossed B ticket")


def direct(ctx, case, event, marker, command, ack):
    # No timing comparison here. Reconstruct the sole private reservation and
    # verify stopped IDs, final active bytes, authorization, hold and revocation.
    native = V["pilot"]()
    exact, timeline = native["exact"], native["timeline"]
    native["keys"](event, direct_fields)
    label = command[1]
    exact(marker, dict(schema=1, run=label, arm="direct", profile=V["BASE"],
                       route="unshared", revoked=True, fallback="none"), "reference profile")
    score = S["answer"](ctx, case, event["ids"], False)
    check(score["exact"] and score["visible"], "unshared B did not answer all four fields")
    privacy(ctx, event["ids"], case["expected"][-1])
    active = N + len(event["ids"]) - 1
    pin = event["cache_sha256"]
    check(L["H"]["receipt"](pin), "invalid active receipt")
    plan, size = S["ledger"](S["cases"](ctx, N), S["NATURAL"], "agent_b")
    times = event["token_times_ns"]
    check(type(times) is list and len(times) == len(event["ids"]), "delivery coverage")
    timeline(*times, strict=True)
    timeline(event["clock_ns"], event["begin_ns"], *times, event["end_ns"], event["audited_ns"], ack)
    timeline(times[0], event["visible_ns"], event["end_ns"])
    check(event["begin_ns"] < times[0], "empty direct read")
    check(type(event["peak_mlx_bytes"]) is int and event["peak_mlx_bytes"] > 0, "no MLX peak")
    ref = dict(prompt_sha256=case["sha256"], ids=event["ids"], active_tokens=active, cache_sha256=pin)
    expected = dict(**ref, schema=1, run=label, n=N, mode="direct", slot=1, owner_denied=True,
                    limit=64, reused=0, shared=0, admission=plan, allocated_bytes=size,
                    first_ns=times[0], last_ns=times[-1], final={"1": dict(active_tokens=active, cache_sha256=pin)})
    exact({k: event[k] for k in expected}, expected, "unshared control drift")
    row = dict(command=command, n=N, mode="direct", route="unshared", native_resumed=False,
               queue_ns=event["begin_ns"] - event["clock_ns"],
               intended_ns=event["visible_ns"] - event["clock_ns"], tokens=len(times),
               peak_mlx_bytes=event["peak_mlx_bytes"], jobs=1, all_visible=True, exact=1)
    return ref, score, row


def scaled(rows):
    """ProjectPrefixSensitivity's full pair-specific scaling. Exact rational decision."""
    check(len(rows) == 12, "six timed pairs required")
    pairs = []
    for i in range(0, 12, 2):
        a, b = rows[i:i+2]
        check({a["arm"], b["arm"]} == {"stock", "resident"} and a["value"] == b["value"]
              and a["suffix"] == b["suffix"], "unmatched ticket or arms")
        s, r = (a, b) if a["arm"] == "stock" else (b, a)
        check(all(type(t[k]) is int and t[k] > 0 for t in (s, r) for k in ("a_ns", "b_ns")), "bad clock")
        pairs.append(dict(first=a["arm"], suffix=a["suffix"], trigger=a["value"], stock=s["b_ns"],
                          resident=r["b_ns"], scaled=Fraction(r["b_ns"] * s["a_ns"], r["a_ns"])))
    def saving(part, key="scaled"):
        return 100 * (1 - Fraction(sum(p[key] for p in part), sum(p["stock"] for p in part)))
    def split(field, key="scaled"):
        return {str(k): saving([p for p in pairs if p[field] == k], key)
                for k in sorted({p[field] for p in pairs})}
    wins = sum(p["scaled"] < p["stock"] for p in pairs)
    orders, suffixes, triggers = split("first"), split("suffix"), split("trigger")
    raw = split("suffix", "resident")
    omissions = [saving(pairs[:i] + pairs[i+1:]) for i in range(6)]
    pct = saving(pairs)
    ok = (pct >= 3 and wins >= 5 and min(*orders.values(), *suffixes.values(), *triggers.values(),
                                          *omissions, *raw.values()) > 0)
    floats = lambda d: {k: float(v) for k, v in d.items()}
    return dict(saved_pct=float(pct), wins=wins, by_first=floats(orders), by_suffix=floats(suffixes),
                raw_by_suffix=floats(raw), by_trigger=floats(triggers), leave_one_out=list(map(float, omissions)),
                pair_pct=[float(saving([p])) for p in pairs], passes=ok)


class Timed:
    @staticmethod
    def schedule(n, profile):
        check(n == N and profile == "screen", "timed schedule")
        return [x["command"] for x in jobs[6:]], [x["arm"] for x in jobs[6:]]


def outcome(rows, plan):
    check(rows and len(rows) <= len(jobs) and all(r["command"] == j["command"] and r["arm"] == j["arm"]
          and r["suffix"] == j["index"] for r, j in zip(rows, jobs)), "order drift")
    refs, audits, clean = rows[:3], rows[3:6], rows[6:]
    check(all(r["all_visible"] and r["exact"] == 1 for r in refs), "missing direct answer")
    check(all(r["words"] == V["WORDS"] and r["on_time_service"] and r["native_resumed"]
              and r["phase"] == "decode" and r["ticket_correct"] for r in audits), "audit gate")
    check(all(r["sampled_below_12_gib"] and not r["missed_polls"] and not r["swapouts"]
              for r in rows[:6]), "unhealthy prerequisite")
    complete = len(rows) == len(jobs)
    out = dict(n=N, profile="cross", advance=False, complete=complete, release_qualified=False,
               processes=len(rows), controls=len(refs), audits=len(audits), timed=len(clean),
               matched_words=sum(sum(r["words"]) for r in audits),
               peak_gib=max(r["sampled_peak_bytes"] for r in rows)/2**30)
    if clean:
        # Only the registered labels and ordering differ. Invoke the frozen decision
        # verbatim, without giving it a reference or comparison-instrumented timing.
        original = Pilot.outcome
        gate = FunctionType(original.__code__, dict(original.__globals__, Prefix=Timed))
        out["screen"] = gate(clean, dict(plan, profile="screen"))
    if complete:
        out["scaled"] = scaled(clean)
        out["advance"] = out["screen"]["advance"] and out["scaled"]["passes"]
    return out


class Check(Pilot):
    name = "prefix-check"
    profiles = ("cross",)
    purpose = ("Three synthetic B histories, three unshared controls, three full word audits and six "
               "fresh matched pairs. Keep the original gate and also require pairwise A scaling, "
               "at least 3 percent aggregate saving, five of six wins, both orders, both triggers, every "
               "suffix and all omissions favorable. No release qualification.")

    def __init__(self):
        self.references = {}
        self.scores = {}

    @staticmethod
    def schedule(n, profile):
        check(type(n) is int and n == N and profile == "cross", "unknown schedule")
        return [x["command"] for x in jobs], [x["arm"] for x in jobs]

    @staticmethod
    def files():
        require(HERE / "stage.py", STAGE)
        require(HERE / "transfer.swift.in", G["OVERLAY"])
        require(BASE / "prefix.py", PREFIX)
        require(BASE / "sender_study.py", SENDER)
        return dict(policy=digest(read(HERE, "check.py")), upstream=Pilot.files(), pilot=PREFIX,
                    generator=STAGE, overlay=G["OVERLAY"], stage=G["NAME"], manifest=MANIFEST)

    @staticmethod
    def options(arm):
        return {} if arm == "direct" else Pilot.options(arm)

    def verify(self, ctx, plan, event, marker, command, arm, ack):
        job = jobs[plan["commands"].index(command)]
        check(job["arm"] == arm and job["command"] == command, "unexpected arm")
        j = job["index"]
        case = plan["suffixes"][j]
        if arm == "direct":
            check(j == len(self.references), "independent controls first")
            ref, score, result = direct(ctx, case, event, marker, command, ack)
            forbidden = [*self.references.values(), *[r for r in plan["controls"] if r]]
            check(all(ref["cache_sha256"] != x["cache_sha256"] and ref["ids"] != x["ids"]
                      for x in forbidden), "duplicate control")
            self.references[j] = ref
            self.scores[str(j)] = score
        else:
            check(len(self.references) == 3, "missing independent control")
            refs = list(plan["controls"])
            refs[1] = self.references[j]
            actual = dict(plan, controls=refs, scores=dict(plan["scores"], agent_b=self.scores[str(j)]))
            result = Pilot.verify(ctx, actual, event, marker, command, arm, ack)
            for name in ("agent_a", "agent_b", "chat"):
                privacy(ctx, event[name]["ids"], case["expected"][-1] if name == "agent_b" else None)
        return dict(result, suffix=j)

    outcome = staticmethod(outcome)


class Study(L["Study"]):
    def attest(self, args):
        native = args.native.resolve()
        check(args.binary.resolve() == native / ".build/project" / G["NAME"] / "project-probe",
              "wrong host slot")
        check(G["stage"](native) == MANIFEST, "unrecognized staged build")
        return super().attest(args)

    def plan(self, binary, n, profile):
        p = super().plan(binary, n, profile)
        p["suffixes"] = inputs(self.ctx)
        # B's previous ticket and answer are ineligible. Each replacement needs
        # a separate unshared control in this registration before any audit.
        p["controls"][1] = None
        del p["scores"]["agent_b"]
        return p

    def summarize(self, plan, pin, records):
        # No cached control survives an attempt. Every accepted observation must
        # reconstruct its corresponding reference from the earlier records.
        policy = Check()
        result = L["Study"](self.ctx, policy).summarize(plan, pin, records)
        result["scores"] = dict(plan["scores"], agent_b=policy.scores)
        result["summary"]["pair_gaps_s"] = [
            (records[i+1]["started_ns"] - records[i]["ended_ns"]) * 1e-9
            for i in range(6, len(records)-1, 2)]
        return result


if __name__ == "__main__":
    entry = L["cli"]
    FunctionType(entry.__code__, dict(entry.__globals__, Study=Study))(Check)
