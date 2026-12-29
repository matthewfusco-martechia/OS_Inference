"""Matched public 32K service answers. Supplemental to primary catalog replay."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "docs/prefill"
A, B, T = TASKS = ("agent_a", "agent_b", "chat_short")
N, CAP, STOP = 32704, 30660, (151643, 151645)
SCREEN, SMOKE, PROJECT = "k32-02", "c-smoke-32704-01", "p-packed-32704-02"
INDEX = {SCREEN: "94a76b8a8bdac96859684776123919b6c6cae624873c6fbfca2f17c38f1f606b",
         SMOKE: "0cae81aa6162869a3478fff980ad5a325dc470c0fc80a8b48adc1f2b714762cf",
         PROJECT: "5c4bbc9aac1e065adabf7835f829e8ab0a92398543d6cf5a0e1e6d074607540b"}
MANIFEST = "87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7"
COMPANION = "625291f7ff7d6d9d798f761f0384a740ced310c4be47322f4bd90658beb42b55"
STUDIES = {"shared-k32": ("shared", "sharedk32", 14), "receiver": ("receiver", "receiver", 5),
           "shared-packed": ("packed", "sharedpacked", 10)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def match(d, **expected):
    require(all(k in d and encode(v) == encode(d[k]) for k, v in expected.items()),
            "mismatch in " + ",".join(expected))


def read(path, digest=None):
    require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size < 8 << 20,
            "unsafe or missing receipt")
    b = path.read_bytes()
    if digest is not None:
        require(sha256(b).hexdigest() == digest, "wrong digest for " + path.name)
    return json.loads(b)


def catalog(root, pin):
    """Read just the relevant post-replay catalog entries under an external pin."""
    require(isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin), "catalog pin")
    base = Path(root) / "project-cycle2"
    studies = read(base / "catalog.json", pin)["studies"]
    bank = {}
    for name, h in INDEX.items():
        match(studies[name], stamp=h, stopped=False)
    for name, registration in studies.items():
        kind = registration["kind"]
        if kind not in STUDIES:
            continue
        require(re.fullmatch("[a-z0-9-]+", name), "study name")
        path = base / "evidence" / name
        index = read(path / "index.json", registration["stamp"])
        match(index["study"], kind=kind, pin=registration["registration"], stopped=registration["stopped"])
        bank[name] = kind, {}, read(path / "verified.json", index["report_sha256"])
    return bank


def base(evidence, name):
    folder = evidence / name
    idx = read(folder / "index.json", INDEX[name])
    match(idx["study"], pin=idx["files"]["plan.json"], stopped=False)

    def get(key):
        return read(folder / "data" / key, idx["files"][key])
    return get("plan.json"), get, read(folder / "verified.json", idx["report_sha256"])


def supplements(bank, evidence):
    """Do not promote a correct-looking partial trajectory to a matched comparison."""
    states, links, runs, hashes = {}, {}, {}, {}
    for kind, (key, profile, total) in STUDIES.items():
        states[key] = dict(status="not_supplied")
        for name, (source, _, doc) in bank.items():
            if source != kind:
                continue
            require(re.fullmatch("[a-z0-9-]+", name), "study name")
            path = evidence / name
            meta = read(path / "index.json")
            match(meta["study"], kind=kind, pin=doc["pin"], evidence=doc["stamp"], stopped=not doc["complete"])
            require(encode(read(path / "verified.json", meta["report_sha256"])) == encode(doc)
                    and meta["files"]["plan.json"] == doc["pin"]
                    and sha256(encode(meta["files"])+b"\n").hexdigest() == doc["stamp"], "catalog linkage")
            count = len(doc["runs"])
            failed = bool(doc["failures"])
            match(doc, n=N, profile=profile, complete=not failed, contract_verified=not failed,
                  verified=count, timing_eligible=False, release_qualified=False)
            require(count <= total and len({f["index"] for f in doc["failures"]}) <= 1, "failure boundary")
            if failed:
                j = doc["failures"][0]["index"]
                require(type(j) is int and 0 <= j < total and j in (count-1, count), "failure index")
                match(doc, pending=list(range(j+1, total)))
                files = meta["files"]
                require(f"{j:02}.started" in files and
                        not any(f"{x:02}.started" in files for x in doc["pending"]),
                        "unsubstantiated terminal attempt")
                states[key].setdefault("terminal", []).append(dict(name=name, failed_index=j,
                    diagnostics=[{k:r[k] for k in ("reason","case","first_difference") if k in r}
                                 for r in doc["failures"]], verified=count, pending=doc["pending"]))
                if key not in links:
                    states[key]["status"] = "terminal"
                continue
            require(key not in links and count == total, "ambiguous or incomplete success")
            match(doc, controls_verified=True, pending=[])
            states[key].update(status="complete", name=name, pin=doc["pin"], stamp=doc["stamp"])
            links[key] = path / "data", doc["pin"], doc["stamp"]
            runs[key] = doc["runs"]
            hashes[key] = meta["files"]
    require(("receiver" not in links or "shared" in links) and
            ("packed" not in links or "receiver" in links), "missing successful parent")
    return states, links, runs, hashes


def stopped(ids):
    require(type(ids) is list and 0 < len(ids) <= 64 and all(
        type(v) is int and 0 <= v < 151936 for v in ids), "invalid IDs")
    return ids[:next((i+1 for i, x in enumerate(ids) if x in STOP), len(ids))]


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                None if len(a) == len(b) else min(len(a), len(b)))


def score(case, ids, forced):
    """Literal token check plus the frozen split and positional rules on this alphabet."""
    seq = stopped(ids)
    eos = seq[-1] if seq[-1] in STOP else None
    require(len(ids) == 64 if forced else (seq == ids and (eos or len(seq) == 64)), "prediction policy")
    body = seq[:-1] if eos else seq
    require(all(i == 220 or 15 <= i <= 24 for i in body), "unsupported answer alphabet")
    text = "".join(" " if i == 220 else str(i-15) for i in body)
    expected = case["expected"]
    target = [220 if c == " " else int(c)+15 for c in " ".join(expected)]
    raw = text.split()
    fields = [s for s in raw if len(s) == 6]
    positions = {}
    hits = {}
    for i, (key, code) in enumerate(zip(case["field_names"], expected, strict=True)):
        hits[key] = [j+1 for j, s in enumerate(raw) if s == code]
        positions[key] = i < len(fields) and fields[i] == code
    return dict(slots=hits, correct=positions, exact=raw == expected, literal=body == target,
                correct_stop=raw == expected and eos is not None, stop_id=eos,
                stop_index=len(body) if eos else None, visible_ids=len(body),
                first_wrong_id=first_difference(body, target), malformed_runs=len(raw)-len(fields))


def control_delta(cases, anchors):
    """One pair per distinct long request, never per retry or repeated callback."""
    require(cases[A]["expected"][:3] == cases[B]["expected"][:3] and
            cases[A]["fact_offsets"] == cases[B]["fact_offsets"] and
            len(set(cases[A]["expected"]+cases[B]["expected"])) == 5, "unexpected common facts")
    by_role, totals = {}, {}
    for arm in ("g64", "k32"):
        grades = {n:score(cases[n], anchors[arm][n], True) for n in (A,B)}
        occurrences = [(n, k, c) for n in (A,B)
                       for k,c in zip(cases[n]["field_names"], cases[n]["expected"], strict=True)]
        hits = [c for n,k,c in occurrences if grades[n]["slots"][k]]
        joint = [k for k in cases[A]["field_names"][:3] if all(grades[n]["slots"][k] for n in (A,B))]
        totals[arm] = dict(distinct_facts_present=len(set(hits)), role_fields_present=len(hits),
            role_fields_positional=sum(grades[n]["correct"][k] for n,k,c in occurrences),
            exact_stopped=sum(q["correct_stop"] for q in grades.values()), public_present_in_both=joint)
        for n in (A,B):
            by_role.setdefault(n, {})[arm] = grades[n]
    for name, r in by_role.items():
        g, k = r["g64"], r["k32"]
        a, b = anchors["g64"][name], anchors["k32"][name]
        r.update(prompt_sha256=cases[name]["sha256"], first_64_difference=first_difference(a,b),
                 first_visible_or_stop_difference=first_difference(stopped(a),stopped(b)), fields={})
        for field, pos in zip(cases[name]["field_names"], cases[name]["fact_offsets"], strict=True):
            def change(x, y):
                return ("kept" if x else "absent_both") if x == y else "lost" if x else "recovered"
            r["fields"][field] = dict(input_index=pos, crosses_chunk=pos//2044 != (pos+5)//2044,
                presence=change(bool(g["slots"][field]),bool(k["slots"][field])),
                ordered=change(g["correct"][field], k["correct"][field]))
    return dict(requests=2, shared_projects=1, distinct_facts=5, role_fields=8,
                per_profile=totals, by_role=by_role)


def cancellation(cases, anchors):
    """Use fresh IDs only. Never infer the aborted state from a successful retry."""
    out = {}
    labels = cases[A]["field_names"]
    require(labels == cases[B]["field_names"], "different request order")
    distinct = [key for key,x,y in zip(labels,cases[A]["expected"],cases[B]["expected"],strict=True)
                if x != y]
    require(distinct == ["private"], "unexpected distinguishing fields")
    for arm, raw in anchors.items():
        a, b = (stopped(raw[n]) for n in (A,B))
        i = first_difference(a,b)
        exact = all(score(cases[n], raw[n], True)["literal"] for n in (A,B))
        private = None
        if exact and i is not None and i < min(len(a),len(b))-1:
            field = a[:i].count(220)
            if field == b[:i].count(220) and cases[A]["field_names"][field] == cases[B]["field_names"][field]:
                private = cases[A]["field_names"][field]
        # At callback k the generated feedback through index k-2 has been used.
        valid = private == distinct[0] and a[-1] in STOP and b[-1] in STOP and i+2 < min(len(a),len(b))
        out[arm] = dict(first_difference_index=i, same_first_four=a[:4]==b[:4],
            both_canonical=exact, first_unique_request_field=distinct[0],
            first_distinguishing_delivery=i+1 if i is not None else None,
            verified_distinguishing_field=private, first_callback_after_feedback=i+2 if valid else None,
            logical_rows_after_feedback=N+i+1 if valid else None,
            stop_ordinals=[len(x) if x[-1] in STOP else None for x in (a,b)],
            aborted_state_observed=False)
    return out


def anchors(root, evidence, smoke, comparison):
    manifest = read(root / "project-verification/manifest.json", MANIFEST)
    cases = {c["name"]: c for c in manifest["cases"] if c["size"] == N and c["name"] in TASKS}
    plan, get, verified = base(evidence, SCREEN)
    match(plan, checkpoint=smoke["checkpoint_sha256"], inputs=smoke["inputs_sha256"], project=MANIFEST,
          groups=dict(key=32, value=64))
    ids = {"g64":{}, "k32":{}}
    for name, start in ((A,14), (B,4)):
        case = cases[name]
        match(case, length=N, field_names=["early","middle","late","private"], project_tokens=CAP,
              width=2044, common_tokens=CAP, expected_reuse=CAP)
        pair = verified["pairs"][start//2]
        match(pair, n=N, name=name)
        for j, arm, report in ((start,"k32","candidate"), (start+1,"g64","control")):
            job = plan["jobs"][j]
            group = 64 if arm == "g64" else arm
            match(job, index=j, name=name, n=N, group=group, prompt_file_sha256=case["sha256"])
            match(get(f"{j:02}.trace.json"), command=job["command"],
                  binary_sha256=plan["registered_cli"][str(group)])
            row = get(f"{j:02}.result.json")
            match(row, kv_bits=4, reused_tokens=0, kv_group_size=64 if arm == "g64" else plan["groups"])
            values = ids[arm][name] = row["token_ids"]
            q = score(case, values, True)
            match(pair[report], fields=q["correct"], expected=dict(zip(case["field_names"],case["expected"])),
                  exact=q["exact"], stop_id=q["stop_id"], visible_ids=q["visible_ids"],
                  predictions_sha256=sha256(encode(values)).hexdigest())
            match(comparison["references"]["agents"][name][arm], fields=q["correct"],
                  correct_stop=q["correct_stop"], anywhere=sum(bool(x) for x in q["slots"].values()))
    return cases, ids


def verify_score(s, q):
    match(s, correct=q["correct"], exact=q["exact"], stopped=q["stop_id"] is not None,
          foreign_visible=[], foreign_anywhere=[], malformed_runs=q["malformed_runs"])


def projection_control(evidence, smoke, cases):
    """G64 within-study projection switch, with separate direct chat controls."""
    p, get, v = base(evidence, PROJECT)
    refs = [smoke["original_controls"]["natural-"+n] for n in TASKS]
    match(p, inputs=smoke["inputs_sha256"], checkpoint=smoke["checkpoint_sha256"],
          n=N, controls=refs, scores=v["scores"], stops=list(STOP))
    pairs = {}
    for i, (cmd, arm, run) in enumerate(zip(p["commands"],p["arms"],v["runs"], strict=True)):
        row = get(f"{i:02}.json")
        match(row, index=i, pin=v["pin"], arm=arm)
        match(row["trace"], command=cmd, binary_sha256=p["binary"])
        e, = row["events"]
        route = row["marker"]
        _, label, trigger, value = cmd
        match(e, n=N, run=label, mode=trigger, value=int(value), owner_denied=True)
        match(route, route=arm, requested=arm=="packed", fallback="none", run=label,
              n=N, mode=trigger, value=int(value))
        match(run, arm=arm, command=cmd)
        loaded = trigger != "alone"
        final, calls, answers = {}, 0, {}
        for slot, marker in zip([0,1,2] if loaded else [2], route["jobs"], strict=True):
            name = TASKS[slot]
            role = "chat" if slot == 2 else name
            turn = e[role]
            hit = CAP if slot == 1 else 0
            count = [4368,273,0][slot] if arm == "packed" else 0
            calls += count
            match(turn, **refs[slot], reused=hit, slot=slot, status="served")
            match(marker, slot=slot, calls=count, tail_calls=273 if count else 0, reused_rows=hit,
                  active_rows=turn["active_tokens"], active_bytes=46080*turn["active_tokens"])
            q = score(cases[name], turn["ids"], False)
            verify_score(v["scores"][name], q)
            answers[role] = q["exact"]
            final[str(slot)] = state(turn)
        match(e, final=final)
        match(run, calls=calls, task_exact=answers)
        if i%2 == 0:
            previous = (arm,cmd[2:],answers)
        else:
            require({arm,previous[0]} == {"stock","packed"} and previous[1:] == (cmd[2:],answers),
                    "projection pairing")
            if loaded:
                key = "-".join(cmd[2:])
                pairs[key] = pairs.get(key,0)+1
    require(sum(pairs.values()) == 8, "projection control coverage")
    return dict(loaded_pairs=pairs, exact_by_role_both=answers,
                matches_g64_fresh_ids_and_active=True, cross_width_pair=False)


def state(e):
    return {k:e[k] for k in ("active_tokens","cache_sha256")}


def service(cases, ids, arm, cmd, events, report, fresh):
    """Keep committed answers apart from the cancelled and deferred attempts."""
    _, run, policy, share, priority, trigger, *names = cmd
    alone, forced = trigger == "alone", policy == "forced"
    require(names == [e["case"] for e in events], "different role order")
    final, exact = {}, {}
    for seq, e in enumerate(events):
        n, values = e["case"], e["ids"]
        c, slot = cases[n], TASKS.index(n)
        hit = CAP if share == "1" and seq == 1 else 0
        match(e, size=N, run=run, forced=forced, share=share=="1", priority=priority=="1",
              trigger=trigger, slot=slot, sequence=seq, length=c["length"], prompt_sha256=c["sha256"],
              owner_denied=True, reused=hit, active_tokens=c["length"]+len(values)-1)
        final[str(slot)] = state(e)
        q = score(c,values,forced)
        if n != T:
            answer = ids[arm][n]
            match(e, ids=answer if forced else stopped(answer))
        signature = (policy,n)
        if alone:
            require(signature not in fresh, "repeated control")
            fresh[signature] = dict(ids=values,**state(e))
        match(e, **fresh[signature])
        item = report["tasks"][n]
        match(item, emitted=len(values), reused=hit, processed=c["length"]-hit,
              active_bytes=e["active_tokens"] * (46080 if arm=="g64" else 48640))
        verify_score(item["score"], q)
        exact[n] = q["correct_stop"]
        require(q["exact"] == q["literal"] and q["stop_id"] == 151645, "answer form or stop drift")
    match(report, count=len(events), exact=sum(exact.values()))
    tx, denial = events[0]["contract"], events[0]["deferral"]
    require((tx is not None)==(trigger=="contract") and
            (denial is not None)==(not alone and share=="0"), "retry protocol")
    retry = None
    if tx or denial:
        producer, receiver, ticket = events
        key = str(producer["slot"])
        prior = {key:state(producer)}
        if priority == "1":
            prior["2"] = state(ticket)
        match(tx or denial, before=prior, after=prior)
        if tx:
            match(tx, ids=receiver["ids"][:4], admission=receiver["admission"], revoked_calls=3, removals=1)
            require(tx["end_ns"] < receiver["start_ns"] and len(tx["token_times_ns"]) == 4,
                    "unconfirmed retry")
            retry = "cancelled_four"
        else:
            match(denial, callbacks=0, retained={k:v for k,v in prior.items() if k=="2"})
            del final[key]
            retry = "deferred_zero"
    for e in events:
        match(e, final=final, contract=tx, deferral=denial)
    return dict(policy=policy, trigger=trigger, priority=priority=="1", share=share=="1", order=names,
                donor=names[0] if share=="1" else None, receiver=names[1] if share=="1" else None,
                retry=retry, correct_through_stop=exact)


def compare_cases(g, k):
    match(k, **{key:x for key,x in g.items() if key != "correct_through_stop"})
    old, new = g["correct_through_stop"], k["correct_through_stop"]
    names = g["order"]
    require(set(old)==set(new)==set(names) and len(names)==len(old), "unmatched request")
    return dict({key:v for key,v in k.items() if key != "correct_through_stop"},
                g64_correct_through_stop=old, k32_correct_through_stop=new,
                recovered=[n for n in names if new[n] and not old[n]],
                lost=[n for n in names if old[n] and not new[n]])


def review(bank=None, root=ROOT):
    """Use a trusted post-replay bank, or just the frozen original reports."""
    root = Path(root)
    evidence = root / "project-cycle2/evidence"
    status, links, runs, hashes = supplements(bank or {}, evidence)
    path = HERE.parent / "ProjectSharedAnswers/review.py"
    require(sha256(path.read_bytes()).hexdigest()==COMPANION, "companion source")
    cross = runpy.run_path(str(path))["review"](root, **links)
    smoke, get, v = base(evidence, SMOKE)
    cases, ids = anchors(root, evidence, smoke, cross)
    g64, fresh = [], {}
    for i,cmd in enumerate(smoke["commands"]):
        row = get(f"{i:02}.json")
        g64.append(service(cases,ids,"g64",cmd,row["events"],v["runs"][i],fresh))
    result = dict(schema=1, sealed=status, standalone_forced=control_delta(cases,ids),
                  cancellation=cancellation(cases,ids), g64_optimizer=projection_control(evidence,smoke,cases),
                  same_command_pairs=None, within_k32=None, reversed_g64_pair=None,
                  role_indices=None, matched_field_changes=None,
                  natural_both_correct_forward=None, natural_both_correct_both_directions=None,
                  timing_eligible=False, release_qualified=False)
    result["cancellation"]["g64"]["natural_service_confirmed"] = True
    result["cancellation"]["k32"]["natural_service_confirmed"] = None
    if "shared" not in links:
        return result
    paths, controls, signatures = {}, {}, {}
    g64_states = {e["cache_sha256"] for e in fresh.values()}
    for key,(folder,pin,stamp) in links.items():
        p = read(folder/"plan.json",pin)
        paths[key], controls[key] = {}, {}
        for i,(cmd,report) in enumerate(zip(p["commands"],runs[key],strict=True)):
            keyname = f"{i:02}.json"
            item = read(folder/keyname,hashes[key][keyname])
            match(item,index=i,pin=pin)
            match(report,index=i,failures=[])
            j,arm = p["order"][i] if key=="packed" else (i,"stock")
            if key=="packed":
                match(report,arm=arm,case_index=j,projection=item["projection"])
            q = service(cases,ids,"k32",cmd,item["events"],report,controls[key].setdefault(arm,{}))
            for e in item["events"]:
                signature = (cmd[2],e["case"])
                require(signatures.setdefault(signature,state(e)) == state(e)
                        and e["cache_sha256"] not in g64_states, "stale or inconsistent K32 state")
            paths[key].setdefault(arm,[]).append(q)
    pairs = [compare_cases(g,k) for g,k in zip(g64,paths["shared"]["stock"],strict=True)]
    result["same_command_pairs"] = pairs
    result["cancellation"]["k32"]["natural_service_confirmed"] = True
    result["matched_field_changes"] = {n:result["standalone_forced"]["by_role"][n]["fields"]
                                       for n in (A,B)}
    # The same verified trajectories recur under all these switches. Do not
    # increase the number of independent questions when attaching roles.
    result["role_indices"] = {n:dict(
        natural_donor=[i for i,p in enumerate(pairs) if p["policy"]=="natural" and p["donor"]==n],
        natural_receiver=[i for i,p in enumerate(pairs) if p["policy"]=="natural" and p["receiver"]==n],
        receiver_cancel_retry=[i for i,p in enumerate(pairs) if p["receiver"]==n and p["retry"]=="cancelled_four"])
        for n in (A,B)}
    result["natural_both_correct_forward"] = all(all(p["k32_correct_through_stop"].values()) for p in pairs
        if p["policy"]=="natural" and p["share"])
    if "receiver" in paths:
        natural = paths["receiver"]["stock"]
        require(natural[:4] == [paths["shared"]["stock"][i] for i in (3,4,5,8)]
                and natural[4]["order"] == [B,A,T], "receiver linkage")
        result["within_k32"] = dict(retried=natural[3:], identical_stock_and_packed=None)
        result["natural_both_correct_both_directions"] = all(all(p["correct_through_stop"].values())
                                                              for p in natural[3:])
    if "packed" in paths:
        require(paths["packed"]["stock"] == paths["packed"]["packed"] == natural, "optimizer drift")
        result["within_k32"]["identical_stock_and_packed"] = True
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=ROOT)
    cli.add_argument("--catalog-sha256")
    a = cli.parse_args()
    source = catalog(a.root,a.catalog_sha256) if a.catalog_sha256 else None
    print(json.dumps(review(source,a.root),sort_keys=True,indent=2,allow_nan=False))
