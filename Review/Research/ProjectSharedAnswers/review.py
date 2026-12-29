"""A supplemental audit of public synthetic answers. No prompt creation or engine access."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "docs/prefill"
N, PUBLIC, STOPS = 32704, 30660, (151643, 151645)
NAMES = A, B, T = ("agent_a", "agent_b", "chat_short")
PRIVATE = ("618452", "839527", "275943", "461857", "734961")
MODEL = "19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754"
MANIFEST = "87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7"
K, G, ORDER, WARM, TRANSFER = ("k32-02", "c-smoke-32704-01", "order-01",
                                "w-screen-32704-01", "transfer-32704-01")
INDEX = {
    K: "94a76b8a8bdac96859684776123919b6c6cae624873c6fbfca2f17c38f1f606b",
    G: "0cae81aa6162869a3478fff980ad5a325dc470c0fc80a8b48adc1f2b714762cf",
    ORDER: "e0c4ebd07bb8ded88097359e6430660466ff230ea436911601c9b43b7e3a0c6c",
    WARM: "1a936ada18b679979e4ec05124d48eb53de98002878981c23eb67801c1c8a3ba",
    TRANSFER: "5edf5ea2cbd28ac2a15d3c5acc889dea3c473429c8c6f833678fe8a5c9a10544"}
PROFILE = "qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-k32v64-shared-v1"
STAGES = {"sharedk32": "cfb7081532a8f1e58d3538c54882ceca9e38a020a9094b548236ae765a26c7b1",
          "receiver": "01db7d9cdaa3f29243a66cac0973d48a26e60f163683504e58665ab27892bc38",
          "sharedpacked": "37f99c52db96135a7353cda40f32580c401c0170d10b8ad2e7ef73d9ba53474b"}
PAIRS = [[i, arm] for i, first in enumerate(["stock", "packed", "stock", "stock", "packed"])
         for arm in (first, "stock" if first == "packed" else "packed")]


def need(ok, why):
    if not ok:
        raise ValueError(why)


def compact(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(b):
    return sha256(b).hexdigest()


def fields(r, **items):
    need(type(r) is dict and all(k in r and compact(r[k]) == compact(v) for k, v in items.items()),
         "mismatch in " + ",".join(items))


def raw(path):
    need(not path.is_symlink() and path.is_file() and 0 < path.stat().st_size < 4 << 20, "unsafe file")
    return path.read_bytes()


def pinned(path, pin):
    b = raw(path)
    need(digest(b) == pin, "unregistered " + path.name)
    return json.loads(b)


def helper(relative, pin):
    path = HERE.parent / relative
    need(digest(raw(path)) == pin, "different offline helper")
    return runpy.run_path(str(path))


def archive(root, name):
    folder = root / "project-cycle2/evidence" / name
    idx = pinned(folder / "index.json", INDEX[name])
    fields(idx["study"], pin=idx["files"]["plan.json"], stopped=False)

    def get(key):
        return pinned(folder / "data" / key, idx["files"][key])
    return get("plan.json"), get, idx["study"], pinned(folder / "verified.json", idx["report_sha256"])


def prefix(ids, forced):
    need(type(ids) is list and 0 < len(ids) <= 64 and all(
        type(i) is int and 0 <= i < 151936 for i in ids), "invalid IDs")
    k = next((i + 1 for i, x in enumerate(ids) if x in STOPS), len(ids))
    need(len(ids) == 64 if forced else (k == len(ids) and (ids[-1] in STOPS or k == 64)),
         "unexpected length or natural continuation")
    return ids[:k]


def score(ids, case, forced, parser=None):
    """Use the original extraction and retain malformed runs at their actual indices too."""
    shown = prefix(ids, forced)
    stop = shown[-1] if shown[-1] in STOPS else None
    body = shown[:-1] if stop else shown
    labels, expected = case["field_names"], case["expected"]
    if parser:
        numbers, shape = parser(body, labels)
    else:
        need(all(t == 220 or 15 <= t <= 24 for t in body), "unexpected visible project vocabulary")
        # Digits in the frozen examples are single IDs. Scan the complete stream
        # for explicit foreign tickets, without awarding any post-stop credit.
        digits = "".join(str(t-15) if 15 <= t <= 24 else " " for t in ids)
        need(not any(code != expected[-1] and code in digits for code in PRIVATE), "foreign ticket")
        numbers = "".join(" " if t == 220 else str(t-15) for t in body).split()
        shape = "plain"
    full = [s for s in numbers if len(s) == 6]
    exact = shape == "plain" and numbers == expected

    def positions(seq):
        return {key: i < len(seq) and seq[i] == v
                for i, (key, v) in enumerate(zip(labels, expected, strict=True))}
    correct = positions(full)
    absent = [k for k, v in zip(labels, expected) if v not in full]
    return dict(visible_ids=len(body), stop_id=stop, exact=exact, correct_stop=exact and stop is not None,
                fields=correct, correct_positions=sum(correct.values()), count=len(expected),
                format_ok=shape == "plain" and len(full) == len(numbers) == len(expected),
                raw_positions=positions(numbers), emitted=numbers, missing_codes=absent,
                anywhere=len(expected)-len(absent), last_slot_empty=len(numbers) < len(expected),
                last_code_missing=labels[-1] in absent, predictions_sha256=digest(compact(ids)))


def references(root):
    m = pinned(root / "project-verification/manifest.json", MANIFEST)
    cases = {r["name"]: r for r in m["cases"] if r["size"] == N and r["name"] in NAMES}
    p, get, meta, v = archive(root, K)
    fields(p, project=MANIFEST, checkpoint=MODEL, groups=dict(key=32, value=64))
    fields(v, plan_sha256=meta["pin"], evidence_sha256=meta["evidence"], complete=True)
    parser = helper("ProjectOrderAttribution/review.py",
                    "7e73acc81286d9d0a57a6c13996d4818db4a48c76a15a627d49eae18e72a2c35")
    answer, logs, original = {}, {}, {}
    codes, labels = parser["reference"]("original")
    station = dict(sha256=parser["PROMPTS"]["original"], field_names=labels,
                   expected=[codes[x] for x in labels])
    for name, case, i in ((A, cases[A], 14), (B, cases[B], 4), ("archive_logbook", station, 12)):
        pair = v["pairs"][i//2]
        fields(pair, n=N, name=name)
        ids, grades = {}, {}
        for arm, j, key in (("k32", i, "candidate"), ("g64", i+1, "control")):
            job = p["jobs"][j]
            fields(job, name=name, n=N, prompt_file_sha256=case["sha256"])
            row = get(f"{j:02}.result.json")
            ids[arm] = row["token_ids"]
            fields(row, kv_group_size=p["groups"] if arm == "k32" else 64, reused_tokens=0, kv_bits=4,
                   kv_allocated_bytes=33792*(48640 if arm == "k32" else 46080))
            fields(job, group="k32" if arm == "k32" else 64, index=j)
            q = score(ids[arm], case, True, parser["runs"] if case is station else None)
            fields(pair[key], **{k:q[k] for k in ("fields", "exact", "correct_positions", "visible_ids",
                                                  "stop_id", "predictions_sha256")},
                   raw_slot_correct=q["raw_positions"], foreign_markers=[],
                   allocated_bytes=row["kv_allocated_bytes"], ttft_s=row["ttft_s"])
            q.update(standalone_index=j, standalone_ttft_s=row["ttft_s"],
                     standalone_allocated_bytes=row["kv_allocated_bytes"])
            grades[arm] = q
        if case is station:
            original = ids
        else:
            diff = next((k for k, (x,y) in enumerate(zip(ids["g64"], ids["k32"])) if x != y), None)
            answer[name] = dict(grades, first_different_id=diff, expected=case["expected"])
            case["anchors"] = ids
    op, results, om, ov = archive(root, ORDER)
    fields(op, checkpoint=MODEL, parent_pin=meta["pin"], parent_evidence=meta["evidence"])
    fields(ov, complete=True, plan_sha256=om["pin"], evidence_sha256=om["evidence"])
    for j, arm in enumerate(("g64","k32","k32","g64","g64","k32")):
        order = ("original", "exchange", "sham")[j//2]
        codes, names = parser["reference"](order)
        fields(op["jobs"][j], name=order, order=[parser["STATIONS"].index(x) for x in names])
        fields(op["jobs"][j], index=j, n=N, group=arm, prompt_file_sha256=parser["PROMPTS"][order])
        row = results(f"{j:02}.result.json")
        fields(row, kv_group_size=p["groups"] if arm=="k32" else 64, reused_tokens=0, kv_bits=4)
        ids = row["token_ids"]
        need(order != "original" or ids == original[arm], "different original logbook")
        case = dict(field_names=names, expected=[codes[k] for k in names])
        q = score(ids, case, True, parser["runs"])
        fields(ov["cases"][j], name=order, arm=arm, predictions_sha256=q["predictions_sha256"],
               exact=q["exact"], correct_positions=q["correct_positions"], stop=q["stop_id"])
        logs.setdefault(order, dict(requested=names, expected=case["expected"]))[arm] = q
    return cases, p["inputs"], dict(agents=answer, one_logbook=logs)


def ref(e):
    return {k:e[k] for k in ("prompt_sha256", "active_tokens", "ids", "cache_sha256")}


def state(e):
    return dict(active_tokens=e["active_tokens"], cache_sha256=e["cache_sha256"])


def snapshot(events):
    return {str(e["slot"]):state(e) for e in events}


def monotonic(times, count):
    need(len(times) == count and all(type(t) is int and t > 0 for t in times)
         and all(a < b for a,b in zip(times, times[1:])), "callback chronology")


def observe(out, role, e, name, case, forced, hit, expected=None):
    ids = e["ids"]
    fields(e, prompt_sha256=case["sha256"], slot=NAMES.index(name), reused=hit,
           active_tokens=case["length"]+len(ids)-1)
    if expected:
        fields(e, **expected)
    h = e["cache_sha256"]
    need(re.fullmatch("[a-f0-9]{64}", h) and h != "0"*64, "active digest")
    q = score(ids, case, forced)
    ticks = e["token_times_ns"]
    monotonic(ticks, len(ids))
    need(ticks[0] == e["first_ns"] <= e["visible_ns"] <= e["last_ns"] == ticks[-1], "visibility")
    mode = "forced" if forced else "natural"
    for key in ("totals", mode, mode + "/" + name + "/" + role):
        out.setdefault(key, Counter()).update(turns=1, ids=len(ids), correct_stop=int(q["correct_stop"]),
            exact=int(q["exact"]), stops=int(q["stop_id"] is not None), anywhere=q["anywhere"],
            positions=q["correct_positions"], fields=q["count"], absent_final_codes=int(q["last_code_missing"]),
            empty_last_slots=int(q["last_slot_empty"]), prefix_hits=int(bool(hit)))
    return q


def transaction(events, cmd, out):
    """Account for one aborted attempt per process, not the copy in every event."""
    tx, denial = events[0]["contract"], events[0]["deferral"]
    loaded, priority = len(events) > 1, cmd[4] == "1"
    need((tx is not None) == (cmd[5] == "contract") and
         (denial is not None) == (loaded and cmd[3] == "0"), "incorrect interruption")
    final = snapshot(events)
    if tx or denial:
        first, retry, chat = events
        prior = snapshot([first, chat] if priority else [first])
        before = tx or denial
        fields(before, before=prior, after=prior)
        if tx:
            fields(tx, ids=retry["ids"][:4], admission=retry["admission"], removals=1, revoked_calls=3)
            monotonic([first["end_ns"], tx["start_ns"], *tx["token_times_ns"],
                       tx["end_ns"], retry["start_ns"]], 8)
            out["aborted"].update(cancelled=1, cancelled_ids=4, retries=1)
        else:
            fields(denial, callbacks=0, retained=snapshot([chat] if priority else []))
            q = denial["admission"]
            need(q["required"] > q["limit"] == 2560 << 20 and retry["reused"] == 0, "false rejection")
            monotonic([first["end_ns"], denial["start_ns"], denial["end_ns"], denial["release_ns"],
                       denial["released_ns"], retry["start_ns"]], 6)
            del final[str(first["slot"])]
            out["aborted"].update(deferred=1, deferred_ids=0, retries=1)
    for e in events:
        fields(e, final=final, deferral=denial, contract=tx)


def combined(p, rows, pin, cases, profile, arm, parent):
    """One build/arm, including its own forced or natural controls and every loaded retry."""
    out, refs = {"aborted": Counter()}, {}
    receiver = p["profile"] in ("receiver", "sharedpacked")
    size = 5 if receiver else 14
    need(len(rows) == size, "missing commands")
    packed = p["profile"] == "sharedpacked"
    if packed:
        route = helper("ProjectSharedPacked/verify.py",
                       "a267b98a08b7b4d40e2467ecca465ea90550f27875de37ed60e01c05dbe1e46d")
    for j,r in enumerate(rows):
        i = PAIRS.index([j,arm]) if packed else j
        cmd = p["commands"][i]
        _,run,policy,shared,priority,trigger,*names = cmd
        events = r["events"]
        fields(r, pin=pin, index=i)
        fields(r["trace"], command=cmd, binary_sha256=p["binary_sha256"])
        need([e["case"] for e in events] == names, "execution order")
        if packed:
            line = b"M5_SHARED_PACKED " + compact(r["projection"]) + b"\n"
            fields(r, stderr_sha256=digest(line))
            route["check_route"](line, j, arm, events)
        forced, alone = policy == "forced", trigger == "alone"
        for seq, (name,e) in enumerate(zip(names, events, strict=True)):
            c = cases[name]
            sharing = shared == "1" and name != T
            hit = PUBLIC if sharing and seq == 1 else 0
            service = ("alone" if alone else "fifo" if priority=="0" else
                       "decode" if trigger=="decode-8" else "layer")
            fields(e, case=name, length=c["length"], size=N, run=run, sequence=seq, route="combined",
                   owner_denied=True, forced=forced, share=shared=="1", priority=priority=="1",
                   trigger=trigger, reuse_enabled=sharing, service=service, eligible=not alone,
                   sharing="alone" if alone else "shared" if shared=="1" else "disabled")
            fields(e["admission"], shared_rows=PUBLIC if sharing else 0,
                   reserve=2560*(46080 if profile == "g64" else 48640))
            role = ("alone" if alone else "ticket" if name == T else "receiver" if hit
                    else "producer" if sharing else "after_release" if seq == 1 else "retired")
            key = policy+"-"+name
            q = observe(out, role, e, name, c, forced, hit, parent.get(key) if alone else refs[key])
            if profile == "k32":
                need(q["correct_stop"], "wrong K32 service answer")
            if alone:
                if name != T:
                    anchor = c["anchors"][profile]
                    fields(e, ids=anchor if forced else prefix(anchor, True))
                if not receiver and not forced:
                    fields(e, ids=prefix(refs["forced-"+name]["ids"], True))
                need(key not in refs, "duplicate control")
                refs[key] = ref(e)
            if seq == 1 and (e["contract"] or e["deferral"]):
                out["aborted"].update(retry_correct_stop=int(q["correct_stop"]))
        transaction(events, cmd, out)
    count = 3 if receiver else 6
    need(len(refs) == len({r["cache_sha256"] for r in refs.values()}) == count, "state alias")
    return out, refs


def direct(root, label, cases, inputs, refs):
    """Independently account for natural-stop service, including non-retried cancellations."""
    p, get, meta, _ = archive(root, label)
    transfer = label == TRANSFER
    fields(p, n=N, inputs=inputs, checkpoint=MODEL, controls=[refs["natural-"+n] for n in NAMES])
    arms = {}
    for i, cmd in enumerate(p["commands"]):
        row = get(f"{i:02}.json")
        arm = "transfer" if transfer else p["arms"][i]
        out = arms.setdefault(arm, {"aborted":Counter()})
        fields(row, pin=meta["pin"], index=i)
        fields(row["trace"], command=cmd, binary_sha256=p["binary"])
        if not transfer:
            fields(row, arm=arm)
        e, = row["events"]
        alone = cmd[2] == "alone"
        cancelled = transfer and i != 0
        fields(e, n=N, run=cmd[1], owner_denied=True, mode="decode" if transfer else cmd[2],
               disposition="cancelled" if cancelled else "direct" if alone else "served")
        if transfer:
            fields(e["probe"], fault=cmd[2], same_receipt=True, published=not cancelled,
                   direct_retries=0, request_count=1, resolution="refused" if cancelled else "delivered")
            need((e["probe"]["transfer"] is None) == (i==1), "wrong receipt transfer")
        final = {}
        for slot, name in enumerate(NAMES):
            t = e["chat" if name == T else name]
            if alone and name != T:
                need(t is None, "unexpected agent")
                continue
            anchor = refs["natural-"+name]
            fields(t, slot=slot, prompt_sha256=anchor["prompt_sha256"], limit=64)
            if name == T and cancelled:
                k = 0 if i == 1 else 4
                fields(t, status="cancelled", ids=anchor["ids"][:k], cache_sha256=None,
                       active_tokens=None, allocated_bytes=None, reused=None)
                monotonic(t["token_times_ns"], k)
                monotonic(t["callback_times_ns"], k)
                if k:
                    need(t["callback_times_ns"][-1] <= e["probe"]["cancel_ns"] <= t["end_ns"],
                         "wrong cancellation boundary")
                out["aborted"].update(cancelled=1, cancelled_ids=k, retries=0)
                continue
            fields(t, status="served")
            role = "alone" if alone else ("producer","receiver","ticket")[slot]
            observe(out, role, t, name, cases[name], False, PUBLIC if slot == 1 else 0, anchor)
            final[str(slot)] = state(t)
        fields(e, final=final)
    return arms


def receipt(triple, profile, commands):
    """Only completed, externally replayed bundles are eligible for supplemental counts."""
    path, pin, stamp = triple
    path = Path(path)
    need(path.is_dir() and not path.is_symlink(), "expected sealed data folder")
    files = {}

    def take(name):
        b = raw(path / name)
        obj = json.loads(b)
        need(b == compact(obj)+b"\n", "noncanonical receipt")
        files[name] = digest(b)
        return obj
    p = take("plan.json")
    need(files["plan.json"] == pin, "missing plan pin")
    fields(p, profile=profile, commands=commands, stage=STAGES[profile])
    rows, previous = [], pin
    for i, cmd in enumerate(commands):
        start = take(f"{i:02}.started")
        need(compact(start)==compact(dict(pin=pin,index=i,command=cmd,previous=previous)), "unlinked attempt")
        key = f"{i:02}.json"
        rows.append(take(key))
        previous = files[key]
    need(set(files) == {x.name for x in path.iterdir()} and digest(compact(files)+b"\n") == stamp,
         "incomplete or changed evidence")
    return p, rows, dict(pin=pin, stamp=stamp, binary=p["binary_sha256"], stage=p["stage"])


def schedule(smoke, profile):
    if profile == "sharedk32":
        return [[cmd[0],cmd[1].replace("smoke","sharedk32"),*cmd[2:]] for cmd in smoke]
    order = [[A],[B],[T],[A,B,T],[B,A,T]]
    five = [["combined",f"{N}-receiver-{i:03d}","natural",
             *(["0","0","alone"] if i<3 else ["1","1","contract"]),*names]
            for i,names in enumerate(order)]
    return five if profile == "receiver" else [five[j] for j,_ in PAIRS]


def review(root=ROOT, *, shared=None, receiver=None, packed=None):
    root = Path(root)
    cases, inputs, scores = references(root)
    p, get, g, _ = archive(root, G)
    fields(p, n=N, checkpoint_sha256=MODEL, inputs_sha256=inputs, max_tokens=64, stop_inclusive=list(STOPS))
    for name in NAMES:
        c = cases[name]
        need(p["fixture_hashes"][c["path"]] == c["sha256"], "different input")
    smoke = [get(f"{i:02}.json") for i in range(14)]
    summary, refs = combined(p, smoke, g["pin"], cases, "g64", "stock", p["original_controls"])
    need(refs == p["original_controls"], "wrong G64 controls")
    report = dict(schema=1, references=scores, observed_requests=dict(agent_questions=2,
        shared_projects=1, private_tickets=1, logbooks=1, logbook_orders=3), g64={G:summary,
        WARM:direct(root, WARM, cases, inputs, refs), TRANSFER:direct(root, TRANSFER, cases, inputs, refs)},
        k32_service={k:None for k in STAGES}, release_qualified=False, timing_eligible=False)
    by_task = {}
    for arm in (summary, *report["g64"][WARM].values(), *report["g64"][TRANSFER].values()):
        for label, tally in arm.items():
            if label.count("/") == 2:
                mode, name, _ = label.split("/")
                by_task.setdefault(mode, {}).setdefault(name, Counter()).update(tally)
    report["g64_by_task"] = by_task
    _, _, kmeta, _ = archive(root, K)
    natural = {"natural-"+n:refs["natural-"+n] for n in NAMES}
    shared_link = parent = None
    for profile, bundle in zip(STAGES, (shared, receiver, packed), strict=True):
        if bundle is None:
            continue
        cmds = schedule(p["commands"],profile)
        q,rows,link = receipt(bundle, profile, cmds)
        fields(q, checkpoint_sha256=MODEL, inputs_sha256=inputs, fixture_hashes=p["fixture_hashes"],
               n=N, profile_label=PROFILE, key_group=32, value_group=64, kv_bits=4, row_bytes=48640,
               max_tokens=64, prefix_rows=PUBLIC, stop_inclusive=list(STOPS),
               timing_eligible=False, release_qualified=False)
        need(re.fullmatch("[0-9a-f]{64}",q["binary_sha256"]) and q["binary_sha256"] not in
             {p["binary_sha256"], *(item["binary"] for item in (parent,shared_link) if item)},
             "incompatible executable")
        if profile == "sharedk32":
            fields(q["source"], screen=INDEX[K], smoke=INDEX[G], **kmeta)
            expected = {"natural-"+T:dict(ids=natural["natural-"+T]["ids"])}
            for name, idx in ((A,14),(B,4),(T,5)):
                forced = cases[name]["anchors"]["k32"] if name != T else None
                fields(q["controls"][name], source_index=idx, prompt=cases[name]["sha256"], forced=forced,
                       natural=prefix(forced, True) if forced else natural["natural-"+T]["ids"])
            shared_link = link
        else:
            need(parent and (profile != "sharedpacked" or parent["stage"] == STAGES["receiver"]),
                 "missing parent")
            expected = natural
            fields(q["parent"], **parent, controls={n:natural["natural-"+n] for n in NAMES})
            if profile == "sharedpacked":
                fields(q, order=PAIRS, switch="OS_SHARED_PACKED")
                fields(q["parent"], shared=shared_link)
        arms = {}
        for arm in (("stock","packed") if profile=="sharedpacked" else ("stock",)):
            subset = ([r for r,(_,a) in zip(rows, PAIRS, strict=True) if a==arm]
                      if profile=="sharedpacked" else rows)
            arms[arm], fresh = combined(q, subset, link["pin"], cases, "k32", arm, expected)
            if profile == "sharedk32":
                natural = {"natural-"+n:fresh["natural-"+n] for n in NAMES}
        report["k32_service"][profile] = dict(link, arms=arms)
        parent = link
    return json.loads(compact(report))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--root", type=Path, default=ROOT)
    for key in ("shared","receiver","packed"):
        arg.add_argument("--"+key, nargs=3, metavar=("DATA","PIN","STAMP"))
    print(json.dumps(review(**vars(arg.parse_args())), indent=2, sort_keys=True, allow_nan=False))
