"""Offline quality and ledger checks for the five fresh 32K restore-key controls."""
from hashlib import sha256
from pathlib import Path
import re
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parents[1] / "docs/prefill/project-cycle2/evidence"
CONTRACT = HERE.parent / "ProjectRestoreService/contract.py"
if (CONTRACT.resolve(strict=True) != CONTRACT or sha256(CONTRACT.read_bytes()).hexdigest()
        != "0129668b42b443effee7c5b15bfe140f16d896edba8011d906d60a053ec2d90c"):
    raise ValueError("service contract")
C = runpy.run_path(str(CONTRACT))
check, same, digest, encode, parse, bounded = (C[k] for k in ("check", "same", "digest", "encode", "parse", "bounded"))
V = C["F"]["verify"]
N, ROW, RESERVE = 32704, 48640, 2560 * 48640
KEYS = ("a0", "b0", "a1", "b1", "chat")
JOBS = C["JOBS"][:5]
CAP, SHARED, SELECT = "rc-32704-01", "sharedk32-32704-01", "k32-02"
INDEX = {
    CAP: "35be0132fc24f603a25101901b34755811039f45b706bbd65bbde21ab98074da",
    SHARED: "7073e6800a72bce689c3fe8ada085e623abd040cd0b56ef839a5b426a1d89386",
    SELECT: "94a76b8a8bdac96859684776123919b6c6cae624873c6fbfca2f17c38f1f606b",
}
# Protect the projected controls too, including caller-side mutations after authentication.
CONTROL_SET = "669d377a6f6f10d2657fbc41278c87adc3bbec7ce0b8cde0d70e7db14ce004ba"


def _bind(fn, **changes):
    return FunctionType(fn.__code__, dict(fn.__globals__, **changes), fn.__name__,
                        fn.__defaults__, fn.__closure__)


# Only the logical row size and dependent allocations change. Leave the original globals alone.
_pitch = _bind(C["pitch"], ROW=ROW)
_expected = _bind(C["expected"], ROW=ROW, RESERVE=RESERVE, pitch=_pitch)
_service = _bind(C["response"], ROW=ROW, pitch=_pitch, expected=_expected)


def _index(name):
    folder = EVIDENCE / name
    index = parse(bounded(folder / "index.json", INDEX[name]))
    parent = dict(index=INDEX[name], **index["study"])
    check(parent["stopped"] is False and parent["pin"] == index["files"]["plan.json"]
          and digest(encode(index["files"])) == parent["evidence"], "control inventory")

    def read(file):
        return parse(bounded(folder / "data" / file, index["files"][file]))
    return parent, read, index["report_sha256"]


def _stop(ids):
    return next((j for j, x in enumerate(ids) if x in V["STOPS"]), len(ids))


def _strict(score):
    return score["visible"] and score["stopped"] and score["exact"] and not score["foreign_anywhere"]


def controls(ctx):
    """Authenticate published G64 and K32 controls. ctx is the supervisor's (tokenizer, index)."""
    gc, g, report_pin = _index(CAP)
    kc, k, _ = _index(SHARED)
    sc, s, _ = _index(SELECT)
    report = parse(bounded(EVIDENCE / CAP / "verified.json", report_pin))
    check(report["complete"] is True and report["pin"] == gc["pin"]
          and report["evidence"] == gc["evidence"], "G64 parent")
    fixtures = g("plan.json")["fixtures"]
    profile, jobs = k("plan.json"), s("plan.json")["jobs"]
    same([profile[x] for x in ("n", "key_group", "value_group", "kv_bits", "row_bytes", "reserve")],
         [N, 32, 64, 4, ROW, RESERVE], "K32 profile")
    g64, k32, fresh = {}, {}, {}
    for i, key in enumerate(KEYS):
        row = g(f"{i:02}.json")["row"]
        t = row["turns"][0]
        role = t["role"]
        g64[key] = dict(prompt_sha256=t["prompt_sha256"], cache_sha256=t["usage"]["cache_sha256"],
                        ids=t["ids"], scores=report["fresh_agent_quality"].get(JOBS[i], {}))
        if i < 2:
            j = (14, 4)[i]
            for number, group, width in ((j, "k32", {"key": 32, "value": 64}), (j+1, 64, 64)):
                job, result = jobs[number], s(f"{number:02}.result.json")
                same([job["index"], job["name"], job["n"], job["group"], job["prompt_file_sha256"],
                      result["reused_tokens"], result["kv_bits"], result["kv_group_size"]],
                     [number, "agent_"+role, N, group, t["prompt_sha256"], 0, 4, width], "paired input")
                if number != j:
                    same(result["token_ids"], t["ids"], "G64 forced IDs")
                    continue
                ids = result["token_ids"]
                check(len(ids) == 64 and _stop(ids) == 27, "K32 stop")
                for q, stream in ((i, ids), (i+3, ids[:28])):
                    event, = k(f"{q:02}.json")["events"]
                    h, active = event["cache_sha256"], N + len(stream) - 1
                    check(C["sha"](h), "K32 digest")
                    same([event[x] for x in ("case", "slot", "service", "forced", "reuse_enabled",
                                              "reused", "prompt_sha256", "ids", "active_tokens", "final")],
                         ["agent_"+role, i, "alone", q == i, False, 0, t["prompt_sha256"], stream, active,
                          {str(i): dict(cache_sha256=h, active_tokens=active)}], "K32 forced or natural state")
                    if q == i:
                        k32[role] = dict(prompt_sha256=t["prompt_sha256"], ids=ids, cache_sha256=h)
                check(_strict(V["score"](ctx[0], ids, fixtures[key])), "K32 control score")
        old = C["response"](N, i, gc["pin"], row, fixtures, ctx, {role: g64[key]}, fresh)
        same(old["scores"], g64[key]["scores"], "G64 score")
    refs = dict(parents={CAP: gc, SHARED: kc, SELECT: sc}, fixtures=fixtures, g64=g64, k32=k32)
    _authenticate(fixtures, refs)
    return refs


def _authenticate(fixtures, refs):
    check(digest(encode(refs)) == CONTROL_SET, "control identity")
    same(fixtures, refs["fixtures"], "fixture identity")


def _one(i, pin, row, fixtures, ctx, refs, fresh):
    check(type(i) is int and 0 <= i < len(KEYS) and C["sha"](pin), "fresh scope")
    try:
        result = _service(N, i, pin, row, fixtures, ctx, refs["k32"], fresh)
        t = row["turns"][0]
        h = t["usage"]["cache_sha256"]
        check(all(h != a["cache_sha256"] for a in refs["g64"].values()), "G64 state on K32 route")
        if i < 2:
            check(_strict(result["scores"][t["role"]]), "K32 control score")
        else:
            check(all(h != a["cache_sha256"] for a in refs["k32"].values()), "stale K32 state")
        return result
    except (KeyError, IndexError, AttributeError, TypeError) as error:
        raise ValueError("fresh response shape") from error
    except ValueError as error:
        if str(error) == "v9 parity":
            raise ValueError("K32 forced IDs or active state") from error
        raise


def response(i, pin, row, fixtures, ctx, refs):
    """Recheck a single reply and return the six original ProjectRestoreService fields."""
    _authenticate(fixtures, refs)
    return _one(i, pin, row, fixtures, ctx, refs, {})


def _card(tok, ids, score, fixture, original):
    stop = _stop(ids)
    runs = re.findall(r"\d+", tok.decode(ids[:stop], skip_special_tokens=True))
    # Preserve malformed runs in their actual order. A longer number never contains a hit.
    names, expected = fixture["field_names"], fixture["expected"]
    return dict(score=score, strict_stop=_strict(score), stop_index=stop if stop < len(ids) else None,
                run_widths=list(map(len, runs)),
                run_position={k: runs[j:j+1] == [expected[j]] for j, k in enumerate(names)},
                anywhere={k: v in runs for k, v in zip(names, expected)},
                obsolete_middle=original["expected"][1] in runs if expected[1] != original["expected"][1] else None)


def review(rows, pin, fixtures, ctx, refs):
    """Revalidate a contiguous prefix. Only the full five-response set can pass the fresh gate."""
    _authenticate(fixtures, refs)
    check(type(rows) is list and len(rows) <= 5 and C["sha"](pin), "fresh prefix")
    cases, fresh, forced = {}, {}, 0
    for i, row in enumerate(rows):
        out = _one(i, pin, row, fixtures, ctx, refs, fresh)
        forced += out["forced_ids"]
        if i == 4:
            continue
        key, t = KEYS[i], row["turns"][0]
        old, role = refs["g64"][key], t["role"]
        setup = (fixtures[key], fixtures[role+"0"])
        g = _card(ctx[0], old["ids"], old["scores"][role], *setup)
        k = _card(ctx[0], t["ids"], out["scores"][role], *setup)
        before, after = g["score"]["correct"], k["score"]["correct"]
        cases[JOBS[i]] = dict(g64=g, k32=k, control_matched=True if i < 2 else None,
                              gained=[v for v in C["FIELDS"] if not before[v] and after[v]],
                              lost=[v for v in C["FIELDS"] if before[v] and not after[v]])
    misses = [name for name, c in cases.items() if not c["k32"]["strict_stop"]]
    return dict(complete=len(rows) == 5, eligible=len(rows) == 5 and not misses,
                measured=len(rows), pending=list(JOBS[len(rows):]), forced_ids=forced,
                ticket_measured=len(rows) == 5, ticket_scored=False,
                agents_measured=len(cases), agents_required=4, misses=misses, cases=cases,
                strict_stopped={arm: sum(c[arm]["strict_stop"] for c in cases.values())
                                for arm in ("g64", "k32")})
