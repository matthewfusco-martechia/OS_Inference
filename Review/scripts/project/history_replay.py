"""Replay private-history transitions from classic project fixtures and raw rows.

No tokenizer, model, project verifier or recorded summary is loaded. Positions
are zero based. An eligible interval ends *before* its upper bound.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import re


MANIFEST = "87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7"
DRIVER = "63bbb95d1e0add8dac04a3f9f905aa27c153b0b4589724424deaf75ef257178e"
BUNDLES = {
    "v4-8192": "09dc46c27306fe0c0633acfb5d61de9eb8e448f8c71d562067b0071c2c6d6d25",
    "v6-32704": "b5ece2e7c7b09cb89146da8517a2d194959752752d753cd3bb0aa4051096d116",
}
V7 = "32e6b3b17b69e7575e9b793b388c6d5a978afe4d"
SIDECARS = {"90f61d8f38a2feb1329b79673c8b7bffbb8f7232610ea4e696208dac8f2d88ce",
            "b5a4a01b20e8047039480a9188a3de4e9c123560fa1ad48d12108033dc98abdd"}
ROW = 40*8*2*(64+4+4)
NAMES = ["baseline", "agent_a", "agent_b", "chat"]
EDITS = ["edit_before", "edit_at", "edit_after", "changed_width"]
FOREIGN = ["unrelated", "foreign_scope", "chat_short"]
SAVE = ["save", "baseline"]
SCHEDULE = {
    "controls": [["fresh", c] for c in NAMES],
    "agents": [[m, *NAMES] for m in ("independent", "shared", "live")],
    "reverse": [[m, "baseline", "agent_b", "agent_a", "chat"] for m in ("live", "shared", "independent")],
    "cancel": [["shared", *NAMES, "prefill/agent_a", "agent_b", "agent_a", "decode/agent_b", "agent_a", "agent_b"]],
    "short": [["fresh", "chat_short"], ["shared", "chat_short"]],
    "edits": [["fresh", c] for c in EDITS] + [["shared", "baseline", *EDITS]],
    "isolation": [["fresh", c] for c in FOREIGN] + [["shared", "baseline", "agent_a", "foreign_scope", "unrelated", "chat_short"]],
    "restart": [SAVE, ["restored", "baseline"], ["restored", "agent_a"], ["restored", "edit_at"], ["fresh", "edit_at"]],
    "repeat": [SAVE, ["fresh", "agent_a"], ["restored", "agent_a"], ["restored", "agent_b"], ["fresh", "agent_b"]],
    "miss": [SAVE, ["restored", "changed_width"], ["damaged", "agent_a"], ["absent", "agent_a"]],
}
BASE = set(("run case route size sequence length audit cancelled prompt_sha256 reason ids ttft_s total_s visible_s "
            "entry_from_spawn_s request_from_spawn_s spawn_visible_s initialize_s prepare_s since_entry_s "
            "peak_mlx_bytes wall_s").split())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse(raw):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "duplicate key")
        return result

    def number(s):
        x = float(s)
        require(math.isfinite(x), "invalid number")
        return x
    return json.loads(raw, object_pairs_hook=unique, parse_float=number, parse_constant=number)


def digest(data):
    return sha256(data).hexdigest()


def read(path):
    require(path.is_file() and not path.is_symlink() and not path.parent.is_symlink(), "missing or linked file")
    return path.read_bytes()


def expect(row, **wanted):
    for k, v in wanted.items():
        require(k in row and type(row[k]) is type(v) and row[k] == v, "unexpected " + k)


def common(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def aligned(n):
    return ((n+511)//512)*512


def width(n):
    blocks = (n-1+2047)//2048
    return (n-1+blocks-1)//blocks if n > 2048 else 0


def witnesses(directory, size):
    raw = read(directory/"manifest.json")
    require(digest(raw) == MANIFEST, "fixture registration")
    manifest = parse(raw)
    cases, tickets = {}, {}
    for c in manifest["cases"]:
        if c["size"] != size:
            continue
        name = c["name"]
        raw = read(directory/str(size)/(name+".json"))
        require(digest(raw) == c["sha256"], "fixture IDs changed")
        ids = parse(raw)
        require(len(ids) == c["length"] and all(type(i) is int and 0 <= i < 151936 for i in ids), "invalid IDs")
        at = c["fact_offsets"][-1]
        code = tuple(ids[at:at+6])
        require(at >= c["project_tokens"] and len(code) == 6 and all(15 <= i <= 24 for i in code)
                and tickets.setdefault(c["session"], code) == code, "invalid ticket witness")
        cases[name] = dict(c, tokens=ids, step=width(len(ids)),
                           slot={"agent_b":1, "chat":2}.get(c["session"], 0))
    require(set(cases) == set(NAMES+EDITS+FOREIGN) and len(set(tickets.values())) == 5, "fixture coverage")
    seed = cases["baseline"]["tokens"]
    cap = min(common(seed, cases[k]["tokens"]) for k in NAMES[1:])
    require(cap == {8192:6144, 32704:30660}[size] and cases["foreign_scope"]["tokens"] == seed,
            "public boundary or foreign control")
    for c in cases.values():
        require(c["project_tokens"] == (cap if c["project"] == "orchard" else 0), "authorization cap")
        c["authorized"] = (min(c["length"]-1, c["project_tokens"])//c["step"]*c["step"]) if c["step"] else 0
        marker = tickets[c["session"]]
        require([i for i, x in enumerate(c["tokens"]) if x == marker[0] and tuple(c["tokens"][i:i+6]) == marker]
                == [c["fact_offsets"][-1]], "ticket location")
    boundary = width(size)*(2 if size == 8192 else 8)
    for offset, name in enumerate(EDITS[:3], -1):
        require([i for i, v in enumerate(cases[name]["tokens"]) if v != seed[i]] == [boundary+offset], "wrong edit")
    require(cases["changed_width"]["step"] != width(size), "width unchanged")
    return manifest["profile_sha256"], cases, tickets


def eligible(source, request):
    """Count complete authorized chunks before the first different ID."""
    step = request["step"]
    if not step or source["project"] != request["project"] or source["step"] != step:
        return 0
    limit = min(source["authorized"], request["authorized"], common(source["tokens"], request["tokens"]))
    return limit // step * step


def load(paths, model, binary=None, pin=None):
    hashes, groups, size = {}, {}, None
    for folder in paths:
        def get(name):
            b = read(folder/name)
            hashes[folder.name+"/"+name] = digest(b)
            return b

        plan = parse(get("plan.json"))
        size = size or plan["size"]
        binary = binary or plan["binary_sha256"]
        phase = plan["phase"]
        require(phase in SCHEDULE and phase not in groups and folder.name == f"{size}-{phase}", "phase coverage")
        specs = SCHEDULE[phase]
        expect(plan, phase=phase, size=size, schedule=specs, model=model, binary_sha256=binary,
               manifest_sha256=MANIFEST, driver_sha256=DRIVER)
        require(re.fullmatch("[a-f0-9]{64}", binary) and binary != "0"*64, "bad binary pin")
        rows = [parse(line) for line in get("results.jsonl").splitlines()]
        require(len(rows) == sum(len(s)-1 for s in specs), "missing or extra requests")
        groups[phase] = []
        for i, spec in enumerate(specs):
            stem = f"{folder.name}-{i:02}"
            expect(parse(get(stem+".trace.json")), command=spec, binary_sha256=binary)
            group, rows = rows[:len(spec)-1], rows[len(spec)-1:]
            groups[phase].append((stem, spec, group))
        require(len(list(folder.glob("*.trace.json"))) == len(specs), "extra process")
    checksum = digest((json.dumps(hashes, sort_keys=True, separators=(",", ":"))+"\n").encode())
    require(pin is None or checksum == pin, "changed raw evidence")
    require("controls" in groups, "no fresh controls")
    return groups, binary, checksum


def validate_output(r, case, tickets, fresh, caches):
    ids, cancelled = r["ids"], r["cancelled"]
    count = {"prefill":0, "decode":4}[r["reason"]] if cancelled else 64
    require(type(ids) is list and len(ids) == count and all(type(i) is int and 0 <= i < 151936 for i in ids),
            "prediction count or ID")
    # The prepared Qwen3 tickets use one token per digit. Also scan after the
    # first stop and across an inserted stop, without emitting private digits.
    digits = [i for i in ids if i not in (151643, 151645)]
    other = {v for k,v in tickets.items() if k != case["session"]}
    require(not any(tuple(digits[i:i+6]) in other for i in range(len(digits)-5)), "foreign ticket")
    require(case["name"] in fresh, "missing same-input fresh control")
    control = fresh[case["name"]]
    require(ids == control["ids"][:count], "prediction mismatch")
    if cancelled:
        return
    h = r["cache_sha256"]
    require(type(h) is str and re.fullmatch("[0-9a-f]{64}", h) and h != "0"*64, "cache digest")
    expect(r, cache_sha256=control["cache_sha256"], cache_bytes=(case["length"]+63)*ROW)
    require(caches.setdefault(h, case["sha256"]) == case["sha256"], "cache reused across inputs")


def ledger(groups, cases, tickets):
    fresh, caches, results, over, cancellations = {}, {}, [], [], []
    for phase in sorted(groups, key=lambda x: x != "controls"):
        for _, spec, rows in groups[phase]:
            if spec[0] == "fresh":
                fresh.setdefault(spec[1], rows[0])
    max_required = 0
    for phase, commands in groups.items():
        archive = None
        for stem, (mode, *requests), rows in commands:
            mapping = previous = None
            reserve = public = 0
            slots = {}
            for seq, (arg, r) in enumerate(zip(requests, rows, strict=True)):
                cancel, _, name = arg.rpartition("/")
                c = cases[name]
                slot, n, step = c["slot"], c["length"], c["step"]
                run = stem+"-"+str(seq)
                expect(r, run=run, case=name, length=n, size=c["size"], audit=True, sequence=seq,
                       prompt_sha256=c["sha256"], cancelled=bool(cancel))
                extra = set()
                if previous and previous["project"] != c["project"]:
                    require(mode == "shared" and name == "foreign_scope", "unauthorized transition")
                    expect(r, wrong_scope_rejected=True)
                    extra.add("wrong_scope_rejected")
                    mapping, reserve, public, slots = None, 0, 0, {}
                route, reason, reuse = mode, cancel, 0
                if mode == "live" and previous:
                    expect(r, prior_case=previous["name"])
                    extra.add("prior_case")
                    reuse = eligible(previous, c)
                if mode == "shared" and mapping:
                    reuse = eligible(mapping, c)
                if mode == "save":
                    archive, route = c, "shared"
                    extra.update(("archive_write_bytes", "fingerprint_s", "write_s"))
                    expect(r, archive_write_bytes=52+(c["authorized"]//step)*(step*ROW+1180))
                if mode in ("restored", "damaged", "absent"):
                    require(archive is not None, "no preceding archive")
                    extra.update(("restored_tokens", "fingerprint_s", "restore_s"))
                    if mode == "restored":
                        reuse = eligible(archive, c)
                        extra.add("archive_read_bytes")
                        # Header, complete ID and layer records, then one ID record for a partial match.
                        extent = 52+(reuse//step)*(step*ROW+1180)+60*int(0 < reuse < c["authorized"])
                        expect(r, archive_read_bytes=extent)
                        if reuse:
                            mapping, public, reserve = c, reuse, aligned(c["authorized"])
                        else:
                            route, reason = "fallback", "no compatible prefix"
                    else:
                        route, reason = "fallback", "archive unavailable or rejected"
                    expect(r, restored_tokens=reuse)
                expect(r, route=route, reason=reason)
                validate_output(r, c, tickets, fresh, caches)
                if cancel:
                    require(slot in slots and slots[slot][0] == name and set(r) == BASE | {"preserved"},
                            "cancelled branch missing or published")
                    expect(r, preserved=True)
                    if cancel == "prefill":
                        expect(r, ttft_s=None, visible_s=None, total_s=0)
                    peer, retry = rows[seq+1:seq+3]
                    for trial in (peer, retry):
                        other = cases[trial["case"]]["slot"]
                        old_name, _, old_digest = slots[other]
                        expect(trial, case=old_name, cache_sha256=old_digest, cancelled=False)
                    require(cases[peer["case"]]["slot"] != slot and retry["case"] == name, "wrong retry order")
                    cancellations.append(dict(stage=cancel, returned=len(r["ids"]), peer=peer["run"], retry=retry["run"]))
                    continue
                expect(r, reused=reuse, processed=n-reuse)
                extra.update(("cache_sha256", "cache_bytes", "processed", "reused", "allocated_bytes"))
                if mode in ("fresh", "live"):
                    expect(r, allocated_bytes=aligned(n+64+1024)*ROW)
                else:
                    # Keep the old slot charged until the replacement commits.
                    creating = mode != "independent" and mapping is None and c["authorized"] > 0
                    if creating:
                        mapping, public, reserve = c, c["authorized"], aligned(c["authorized"])
                    used = public if creating else reuse
                    tail = n+63-used
                    held = sum(aligned(t+1) for _,t,_ in slots.values())
                    needed = (reserve+held+max(2048 if creating else 0, aligned(tail+1))+2560)*ROW
                    require(needed <= 6 << 30, "beyond the registered experimental KV limit")
                    max_required = max(max_required, needed)
                    if needed > 2560 << 20:
                        over.append(dict(run=run, required_mib=needed/2**20))
                    slots[slot] = name, tail, r["cache_sha256"]
                    retained = sum(t for _,t,_ in slots.values())
                    capacity = reserve+sum(aligned(t+1) for _,t,_ in slots.values())
                    expect(r, prefix_used=used, shared_tokens=public, shared_bytes=public*ROW,
                           current_private_bytes=tail*ROW, private_bytes=retained*ROW, allocated_bytes=capacity*ROW)
                    extra.update(("prefix_used", "shared_tokens", "shared_bytes", "current_private_bytes", "private_bytes"))
                require(set(r) == BASE | extra, "unexpected or missing row fields")
                if mode != "fresh":
                    results.append(dict(run=run, case=name, operation=mode, reused=reuse, route=route))
                previous = c
    if "foreign_scope" in fresh:
        expect(fresh["foreign_scope"], ids=fresh["baseline"]["ids"], cache_sha256=fresh["baseline"]["cache_sha256"])
    return dict(matched_ids=len(results)*64, matching_caches=len(results), cancellations=cancellations,
                scope_rejections=sum(t["case"] == "foreign_scope" for t in results),
                default_limit_exceeded_at_recorded_state=over, max_planned_kv_mib=max_required/2**20,
                decisions=results, pending=sorted(SCHEDULE.keys()-groups.keys()))


def replay(fixtures, phases, binary=None, pin=None):
    size = int(phases[0].name.split("-")[0])
    model, cases, tickets = witnesses(fixtures, size)
    groups, probe, checksum = load(phases, model, binary, pin)
    seed = cases["baseline"]
    intervals = {k:dict(common=common(seed["tokens"], c["tokens"]), step=c["step"],
                        eligible_end=eligible(seed, c)) for k,c in cases.items()}
    return dict(size=size, binary_sha256=probe, evidence_sha256=checksum, release_qualified=False,
                measured_phases=sorted(groups), fixture_intervals=intervals, **ledger(groups, cases, tickets),
                scope="Intervals against baseline include unmeasured cases. Only decisions reflect completed "
                      "non-fresh turns. Denial and preservation flags come from the probe. Private KV contents "
                      "and storage side effects are unavailable. KV admission assumes a 16 KiB page and "
                      "2,560 reserved chat rows at each recorded state.")


def sealed(fixtures, folder, pin):
    raw = read(folder/"registry.json")
    require(digest(raw) == pin, "untrusted registry")
    registry = parse(raw)
    require(registry["schema"] == 1 and re.fullmatch("[0-9a-f]{40}", registry["source_revision"]),
            "unrecognized registry")
    names = [p for p in registry["phases"] if "-chat-" not in p]
    require(names and all(re.fullmatch("(8192|32704)-[a-z]+", p) for p in names), "invalid phases")
    report = replay(fixtures, [folder/p for p in names], pin=registry["reports"]["project"])
    return dict(source_revision=registry["source_revision"], **report)


def registered(fixtures, phases, registration, pin=None):
    raw = read(registration)
    require(digest(raw) in SIDECARS, "unknown v7 registration")
    return dict(source_revision=V7, **replay(fixtures, phases, parse(raw)["binary_sha256"], pin))


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--fixtures", required=True, type=Path)
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--evidence", type=Path)
    modes.add_argument("--bundle", type=Path)
    modes.add_argument("--phases", nargs="+", type=Path)
    ap.add_argument("--pin")
    ap.add_argument("--registration", type=Path)
    args = ap.parse_args()
    try:
        if args.evidence:
            require(not args.pin and not args.registration, "unexpected arguments")
            result = {name:sealed(args.fixtures, args.evidence/name, pin) for name,pin in BUNDLES.items()}
        elif args.bundle:
            require(args.pin and not args.registration, "expected registry pin")
            result = sealed(args.fixtures, args.bundle, args.pin)
        else:
            require(args.registration, "missing v7 sidecar")
            result = registered(args.fixtures, args.phases, args.registration, args.pin)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, IndexError, RecursionError) as error:
        raise SystemExit(str(error) if type(error) is ValueError else "invalid or incomplete history") from None
