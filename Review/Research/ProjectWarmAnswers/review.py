"""Offline answer audit for the one registered 32K project. No dispatch, timing or release gate."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
HELPER = HERE.parent / "ProjectSharedAnswers/review.py"
if HELPER.resolve() != HELPER or sha256(HELPER.read_bytes()).hexdigest() != "625291f7ff7d6d9d798f761f0384a740ced310c4be47322f4bd90658beb42b55":
    raise ValueError("changed scoring helper")
S = runpy.run_path(str(HELPER))
ROOT, N, PUBLIC, NAMES, fields, need, pinned = (S[k] for k in ("ROOT", "N", "PUBLIC", "NAMES", "fields", "need", "pinned"))
A, B, T = NAMES
SLOTS = (A, B, "chat")
SHARED = "sharedk32-32704-01"
S["INDEX"][SHARED] = "7073e6800a72bce689c3fe8ada085e623abd040cd0b56ef839a5b426a1d89386"
WIDTH = {"g64": 46080, "k32": 48640}
STAGE = "4f40e8779408ffa2787b10d296ef86727c58dae80c91f18bc9316bb09183be27"
SOURCES = "0514e9686f606ebe41c4a3e3868efa1d782cce1557f2d7074963d4b343be1e5c"
FILES = [f"{i:02}.json" for i in range(16)]


def anchors(root):
    """Forced and real stop controls have different active lengths. Only compare the latter to service."""
    manifest = pinned(root/"project-verification/manifest.json", S["MANIFEST"])
    cases = {r["name"]:r for r in manifest["cases"] if r["size"] == N and r["name"] in NAMES}
    first, output, meta, report = S["archive"](root, S["K"])
    fields(first, project=S["MANIFEST"], checkpoint=S["MODEL"], groups=dict(key=32, value=64))
    fields(report, complete=True, plan_sha256=meta["pin"], evidence_sha256=meta["evidence"])
    refs, grades = {}, {}
    for profile, source in (("g64", S["G"]), ("k32", SHARED)):
        kk = profile == "k32"
        p, get, link, v = S["archive"](root, source)
        fields(p, n=N, checkpoint_sha256=S["MODEL"], inputs_sha256=first["inputs"])
        fields(v, complete=True, pin=link["pin"])
        if kk:
            fields(p, profile_label=S["PROFILE"], key_group=32, value_group=64, stage=S["STAGES"]["sharedk32"])
            fields(v, controls_verified=True, failures=[], stamp=link["evidence"])
        refs[profile], grades[profile] = {}, {}
        for slot, name in enumerate(NAMES):
            c = cases[name]
            controls = []
            for j in (slot, slot+3):
                e, = get(f"{j:02}.json")["events"]
                forced = j < 3
                fields(e, slot=slot, case=name, forced=forced, reuse_enabled=False, reused=0, owner_denied=True,
                       length=c["length"], prompt_sha256=c["sha256"], active_tokens=c["length"]+len(e["ids"])-1,
                       final={str(slot):S["state"](e)})
                controls.append(e)
            full, natural = controls
            if name != T:
                i = (14 if name == A else 4) + int(not kk)
                fields(first["jobs"][i], index=i, group="k32" if kk else 64, name=name, n=N,
                       prompt_file_sha256=c["sha256"])
                fields(output(f"{i:02}.result.json"), token_ids=full["ids"], reused_tokens=0, kv_bits=4,
                       kv_group_size=first["groups"] if kk else 64)
            fields(natural, ids=S["prefix"](full["ids"], True))
            q = S["score"](natural["ids"], c, False)
            need(q["stop_id"] and q["correct_stop"] == (kk or name != A), "changed control quality")
            refs[profile][name] = S["ref"](natural)
            grades[profile][name] = q
        need(len({r["cache_sha256"] for r in refs[profile].values()}) == 3, "aliased private states")
    fields(refs["k32"][T], ids=refs["g64"][T]["ids"])
    need(S["digest"](S["compact"]([refs["k32"][k] for k in NAMES])) ==
         "ceabec2bc7cead9eedf0d074de5464fcc4773c2e6daa647ff13e5b68470aa544", "K32 natural controls")
    return cases, first["inputs"], refs, grades


def read_seal(triple):
    """Caller supplies the three identifiers from the primary verified replay."""
    path, pin, stamp = triple
    path = Path(path)
    need(not path.is_symlink() and {f.name for f in path.iterdir()} ==
         set(FILES) | {"plan.json", "registry.json", "verified.json"}, "missing or extra evidence")
    reg = pinned(path/"registry.json", stamp)
    fields(reg, schema=1, pin=pin)
    need(set(reg["files"]) == set(FILES), "wrong coverage")
    p = pinned(path/"plan.json", pin)
    report = pinned(path/"verified.json", reg["report_sha256"])
    fields(report, pin=pin)
    return p, report, [pinned(path/k, reg["files"][k]) for k in FILES]


def compare(left, right, refs):
    changes = {}
    for name in NAMES:
        a, b = left[name], right[name]
        lost = [f for f in a["fields"] if a["fields"][f] and not b["fields"][f]]
        gained = [f for f in a["fields"] if not a["fields"][f] and b["fields"][f]]
        x, y = (refs[k][name]["ids"] for k in ("g64", "k32"))
        diff = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None)
        changes[name] = dict(first_change_through_stop=diff, restored_answer=not a["correct_stop"] and b["correct_stop"],
            regressed_answer=a["correct_stop"] and not b["correct_stop"], gained_positions=gained, lost_positions=lost,
            newly_present=sorted(set(a["missing_codes"])-set(b["missing_codes"])),
            newly_absent=sorted(set(b["missing_codes"])-set(a["missing_codes"])),
            repositioned=[f for f in gained if f not in a["missing_codes"]])
    return changes


def assess(profile, sealed, schedule, cases, inputs, anchors_by_name, scores):
    """Read actual jobs, including preload, then reconcile both levels of reported counts."""
    p, report, rows = sealed
    kk = profile == "k32"
    size = WIDTH[profile]
    fields(p, study="warm-keys" if kk else "warm", profile="screen", n=N,
           inputs=inputs, checkpoint=S["MODEL"], cap_bytes=2560<<20, max_predictions=64,
           stops=list(S["STOPS"]), commands=schedule["commands"], arms=schedule["arms"],
           controls=[anchors_by_name[n] for n in NAMES])
    fields(report, scores=p["scores"])
    need(len(rows) == len(report["runs"]) == len(p["commands"]) == len(p["arms"]) == 16, "coverage")
    for n, q in scores.items():
        fields(p["scores"][n], correct=q["fields"], exact=q["exact"], visible=True, stopped=True,
               foreign_anywhere=[], foreign_visible=[], malformed_runs=0)
    out = {}
    missed, unsafe = [], []
    counts = Counter()
    tokens = correct = 0
    for i, (row, run, cmd, arm) in enumerate(zip(rows, report["runs"], p["commands"], p["arms"], strict=True)):
        fields(row, index=i, pin=report["pin"], arm=arm)
        fields(row["trace"], command=cmd, binary_sha256=p["binary"])
        e, = row["events"]
        mode = cmd[2]
        alone = mode == "alone"
        common = dict(schema=1, n=N, run=cmd[1], mode=mode, value=int(cmd[3]))
        fields(e, **common, owner_denied=True, width=2044)
        need(all(isinstance(e[k],dict) for k in (("chat",) if alone else SLOTS)), "missing service")
        if alone:
            fields(e, route="alone", disposition="direct")
        else:
            fields(e, disposition="served" if e["route"] in (A, B) else "deferred")
            need(e["route"] in (A, B, "before_b", "after_b"), "unexpected service route")
            resumed = any(e[n]["native_resume_ns"] is not None for n in (A, B))
            timely = e["route"] == A and ((mode == "deadline" and e["trigger"] == "deadline" and
                e["chat"]["begin_ns"] < e[A]["first_ns"]) or
                (mode == "decode" and e["trigger"] == "token" and resumed))
            if not timely:
                missed.append(i)
        fields(run, route=e["route"], disposition=e["disposition"], on_time_service=not alone and i not in missed)
        if not run["sampled_below_12_gib"] or run["missed_polls"] or run["swapouts"]:
            unsafe.append(i)
        marker = row["marker"]
        fields(marker, **common, ring=arm)
        pre = marker["preload"]
        fields(pre, **anchors_by_name[T], reused=0, retained_bytes=0, allocated_bytes=512*size)
        need(pre["end_ns"] <= pre["reset_ns"] <= marker["before"]["at_ns"] <= e["clock_ns"], "stale warmup")
        fields(e["chat" if alone else A]["admission"], held=0)
        verified = {}
        final = {}
        delivered = 0
        for slot, (name, key) in enumerate(zip(NAMES, SLOTS, strict=True)):
            t = e[key]
            if alone and name != T:
                need(t is None, "unexpected background work")
                continue
            fields(t, status="served", limit=64)
            fields(t["admission"], accepted=1, limit=2560<<20, reserve=2560*size,
                   shared_rows=0 if name == T else PUBLIC)
            q = S["observe"](out, arm, t, name, cases[name], False,
                             PUBLIC if name == B else 0, anchors_by_name[name])
            need(q == scores[name] and (not kk or q["correct_stop"]), "service answer")
            callbacks = t["callback_times_ns"]
            S["monotonic"](callbacks, len(t["ids"]))
            need(t["first_callback_ns"] == callbacks[0] <= t["visible_ns"] <= t["token_times_ns"][1]
                 <= callbacks[-1] <= t["end_ns"] and
                 all(a <= b for a,b in zip(t["token_times_ns"], callbacks, strict=True)), "lost callback")
            counts[name,arm] += 1
            final[str(slot)] = S["state"](t)
            verified[key] = q["correct_stop"]
            delivered += len(t["ids"])
        fields(e, final=final)
        fields(run, command=cmd, mode=mode, arm=arm, jobs=len(verified), task_exact=verified, ticket_correct=True,
               exact=sum(verified.values()), tokens=delivered, warmup_ids=7, warmup_reused=0,
               retention_bytes=(512 if alone else 36352)*size, all_visible=True)
        tokens += delivered
        correct += sum(verified.values())
    fields(report["summary"], complete=True, n=N, profile="screen", processes=16, loaded=12,
           standalone=4, matched_active_states=40, correct_chats=16, delivered_ids=tokens,
           all_correct=correct, ordinary_delivered=not missed, eligible=not unsafe,
           warmup_ids=112, warmup_reused=0,
           paired_p95_established=False, release_qualified=False)
    if kk:
        need(tokens == 784 and correct == 40, "K32 incomplete service")
        fields(report["summary"], screen_pass=not (missed or unsafe), timing_descriptive_only=True)
    roles = {}
    for n in NAMES:
        repeat = {d:counts[n,d] for d in ("one", "two")}
        per = 8 if n == T else 6
        need(set(repeat.values()) == {per}, "unbalanced coverage")
        q = scores[n]
        roles[n] = dict(correct_stop=q["correct_stop"], positions=q["correct_positions"], fields=q["count"],
                        stop_index=q["visible_ids"], stop_id=q["stop_id"], repeated_by_arm=repeat,
                        correct_repeats=2*per*int(q["correct_stop"]), missing_codes=q["missing_codes"],
                        last_slot_empty=q["last_slot_empty"], last_code_missing=q["last_code_missing"])
    return dict(pin=report["pin"], missed_service_windows=missed, unsafe_processes=unsafe, requests=3, tasks=roles, correct_requests=sum(q["correct_stop"] for q in scores.values()),
                correct_positions=sum(q["correct_positions"] for q in scores.values()), requested_positions=9,
                service_checks=sum(counts.values()), service_correct=correct, service_ids=tokens, preload_checks=16)


def review(root=ROOT, *, screen=None):
    root = Path(root)
    cases, inputs, refs, grades = anchors(root)
    g, _, m, _ = S["archive"](root, S["WARM"])
    historical = read_seal((root/"project-cycle2/evidence"/S["WARM"]/"data", m["pin"], m["evidence"]))
    result = dict(g64=assess("g64", historical, g, cases, inputs, refs["g64"], grades["g64"]),
                  g64_stamp=m["evidence"], k32_stamp=None,
                  k32=None, warm_changes=None, k32_quality_verified=False, release_qualified=False,
                  warm_screen_passed=None, timing_eligible=False)
    if screen is None:
        return result
    sealed = read_seal(screen)
    p = sealed[0]
    pp, get, prior, _ = S["archive"](root, SHARED)
    fields(p, stage=STAGE, sources=SOURCES, key_group=32, value_group=64, row_bytes=48640, kv_bits=4, profile_label=S["PROFILE"],
           reserve=2560*48640, prefix_rows=PUBLIC, pitch_rows=512)
    fields(p["parent"], pin=prior["pin"], stamp=prior["evidence"], stage=pp["stage"],
           binary=pp["binary_sha256"], ended_ns=get("13.json")["ended_ns"])
    fields(p["g64"], pin=m["pin"], stamp=m["evidence"], binary=g["binary"], ended_ns=historical[2][-1]["ended_ns"])
    fields(p["receiver"], stage=S["STAGES"]["receiver"])
    need(len({p["binary"], p["receiver"]["binary"], p["parent"]["binary"], g["binary"]}) == 4,
         "aliased executable")
    fields(p["control"], binary=p["binary"], stage=p["stage"])
    need(p["parent"]["ended_ns"] < p["receiver"]["ended_ns"] < p["control"]["ended_ns"]
         < sealed[2][0]["started_ns"], "prerequisite order")
    trial = assess("k32", sealed, g, cases, inputs, refs["k32"], grades["k32"])
    return dict(result, k32=trial, k32_stamp=screen[2], warm_changes=compare(grades["g64"], grades["k32"], refs),
                k32_quality_verified=True, warm_screen_passed=sealed[1]["summary"]["screen_pass"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--screen", nargs=3, metavar=("SEALED_DATA", "PLAN_SHA", "REGISTRY_SHA"))
    print(json.dumps(review(**vars(parser.parse_args())), sort_keys=True, indent=2, allow_nan=False))
