"""Join two completed cache comparisons through the identical 32K G64 controls."""
from hashlib import sha256
from pathlib import Path
import json
import random
import re


ROOT = Path(__file__).resolve().parents[2] / "docs/prefill"
PRECISION = "c42d28bb515c3b24995ce5cf095d31ae28544217207849998173121ad1c612d3"
PROJECT = "87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7"
CHECKPOINT = "19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754"
INDEX = {
    "k32-02": "94a76b8a8bdac96859684776123919b6c6cae624873c6fbfca2f17c38f1f606b",
    "c-smoke-32704-01": "0cae81aa6162869a3478fff980ad5a325dc470c0fc80a8b48adc1f2b714762cf",
    "sharedk32-32704-01": "7073e6800a72bce689c3fe8ada085e623abd040cd0b56ef839a5b426a1d89386",
}
SEEDS = dict(archive_dictionary=523649717, archive_logbook=523649910,
             held_out_dictionary=731938404, held_out_logbook=731938597)
STATIONS = ("Alder", "Birch", "Cedar", "Elm", "Hazel", "Maple", "Oak", "Pine")
NAMES = (*SEEDS, "baseline", "agent_a", "agent_b", "chat")
BYTES = dict(g64=46080, k32=48640, bf16=163840)
N, PITCH, STOPS = 32704, 33792, (151643, 151645)
# Only the two labelled G64 answers use non-numeric pieces before the stop.
# They separate numeric spans and invalidate the numbers-only grammar.
LABELS = {39,68326,25,2303,34,33215,2227,273,47,641,68,85839,32,76869,39087,271}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def expect(obj, **values):
    check(encode({k: obj[k] for k in values}) == encode(values), "incompatible " + "/".join(values))


def read(path, pin):
    check(path.resolve() == path and path.is_file(), "missing or redirected evidence")
    data = path.read_bytes()
    check(sha256(data).hexdigest() == pin, "published evidence drift")
    return json.loads(data)


def package(root, name):
    base = root / "project-cycle2/evidence" / name
    index = read(base/"index.json", INDEX[name])
    def load(key):
        return read(base/"data"/key, index["files"][key])
    expect(index["study"], stopped=False, pin=index["files"]["plan.json"])
    report = read(base/"verified.json", index["report_sha256"])
    expect(report, complete=True)
    if name == "k32-02":
        expect(report, plan_sha256=index["study"]["pin"], evidence_sha256=index["study"]["evidence"],
               processes=18, pending_indices=[], failures=[])
    else:
        expect(report, pin=index["study"]["pin"], n=N, verified=14)
    return load("plan.json"), report, load


def target(name, projects):
    if name in SEEDS:
        rng = random.Random(SEEDS[name])
        codes = rng.sample(range(100000, 1000000), 8)
        return {STATIONS[i]: str(codes[i]) for i in rng.sample(range(8), 8)}
    q = projects[name]
    return dict(zip(q["field_names"], q["expected"], strict=True))


def through(ids):
    return ids[:next((j+1 for j,x in enumerate(ids) if x in STOPS), len(ids))]


def grade(ids, gold, forced=True):
    check(type(ids) is list and 0 < len(ids) <= 64 and
          all(type(x) is int and 0 <= x < 151936 for x in ids), "invalid predictions")
    prefix = through(ids)
    stop = prefix[-1] if prefix[-1] in STOPS else None
    check(len(ids) == 64 if forced else prefix == ids and stop is not None, "invalid stop policy")
    visible = prefix[:-1] if stop is not None else prefix
    check(visible and all(x == 220 or 15 <= x <= 24 or x in LABELS for x in visible),
          "unobserved visible vocabulary")
    text = "".join(str(x-15) if 15 <= x <= 24 else " " if x == 220 else "#" for x in visible)
    codes = re.findall(r"(?<![0-9])[0-9]{6}(?![0-9])", text)
    fields = {name: codes[i:i+1] == [value] for i,(name,value) in enumerate(gold.items())}
    exact = text.split() == list(gold.values())
    return dict(fields=fields, exact=exact, correct_stopped=exact and stop is not None,
                correct_positions=sum(fields.values()), stop_id=stop, visible_ids=len(visible))


def score(ids, gold, report, newer):
    r = grade(ids, gold)
    expect(report, **{k:r[k] for k in ("fields","exact","correct_positions","visible_ids")},
           reached_limit=r["stop_id"] is None, predictions_sha256=sha256(encode(ids)).hexdigest())
    if newer:
        expect(report, expected=gold, stopped=r["stop_id"] is not None, stop_id=r["stop_id"],
               foreign_markers=[])
    return r


def cross(name, gold, old, current, original, repeat, prompt, projects):
    ids, grades = {}, {}
    for arm, bits, group, study, grade_row in (
        ("g64",4,None,old,original["cache4"]), ("bf16",16,None,old,original["cache16"]),
        ("repeat",4,64,current,repeat["control"]), ("k32",4,"k32",current,repeat["candidate"])):
        plan, summary, load = study
        newer = group is not None
        job, = [j for j in plan["jobs"] if j["name"] == name and j.get("n",N) == N and
                (j["group"] == group if newer else j["bits"] == bits)]
        i = job["index"]
        expect(job, prompt_file_sha256=prompt, command=["probe",name+".ids.json","--kv-bits",
                                                       str(bits),"--max-tokens","64"])
        raw, trace = (load(f"{i:02}.{kind}.json") for kind in ("result","trace"))
        expect(trace, index=i, command=job["command"], checkpoint_sha256=CHECKPOINT, swapouts=0,
               binary_sha256=plan["registered_cli"][str(group)] if newer else plan["binary"])
        profile = "g64" if arm == "repeat" else arm
        expect(raw, kv_allocated_bytes=PITCH*BYTES[profile], kv_bits=bits, reused_tokens=0,
               prefill="mlx", prefill_step=2048, dense_prefill=False, grouped_prefill=False,
               split_prefill=False)
        if newer:
            expect(job["control"], **control)
            expect(raw, kv_group_size=64 if group == 64 else {"key":32,"value":64})
        else:
            expect(trace, result_sha256=summary["files"][f"{i:02}.result.json"])
            if arm == "g64":
                control = dict(index=i, study="precision", result_sha256=trace["result_sha256"],
                               ids_sha256=grade_row["predictions_sha256"])
        ids[arm] = raw["token_ids"]
        grades[arm] = score(ids[arm],gold,grade_row,newer)
        expect(grade_row, sampled_peak_gib=trace["sampled_peak_bytes"]/2**30)
        grades[arm]["sampled_peak_bytes"] = trace["sampled_peak_bytes"]
    if name in projects:
        expect(projects[name], sha256=prompt,length=N)
    check(ids.pop("repeat") == ids["g64"], "different G64 controls")
    g64_repeat_peak = grades.pop("repeat")["sampled_peak_bytes"]
    a,b = ids["k32"],ids["bf16"]
    change = next((i for i in range(64) if a[i]!=b[i]), None)
    left,right = (grades[k]["fields"] for k in ("k32","bf16"))
    return ids,dict(name=name, prompt_sha256=prompt, profiles=grades, first_difference=change,
                    g64_repeat_peak_bytes=g64_repeat_peak,
                    equal_through_stop=through(a)==through(b),
                    bf16_gained=[k for k in gold if right[k] and not left[k]],
                    bf16_lost=[k for k in gold if left[k] and not right[k]])


def natural(root, profile, projects, anchors):
    kind = "smoke" if profile == "g64" else "sharedk32"
    plan,report,load = package(root,"c-smoke-32704-01" if kind=="smoke" else "sharedk32-32704-01")
    expect(plan, n=N,profile=kind,checkpoint_sha256=CHECKPOINT,max_tokens=64,stop_inclusive=list(STOPS))
    results = {}
    for slot,name in enumerate(("agent_a","agent_b","chat_short")):
        q = projects[name]
        prompt = q["sha256"]
        check(plan["fixture_hashes"][f"{N}/{name}.json"] == prompt,"different private request")
        for i,mode in ((slot,"forced"),(slot+3,"natural")):
            label=f"{N}-{kind}-{i:03}"
            cmd=["combined",label,mode,"0","0","alone",name]
            check(plan["commands"][i]==cmd,"wrong fresh control")
            trial=load(f"{i:02}.json")
            expect(trial, index=i,pin=report["pin"])
            job, = trial["events"]
            ids = job["ids"]
            expect(job, run=label,case=name,slot=slot,forced=mode=="forced",length=q["length"],
                   active_tokens=q["length"]+len(ids)-1,prompt_sha256=prompt,owner_denied=True,
                   share=False,reused=0,service="alone")
            expect(job["final"][str(slot)], active_tokens=job["active_tokens"],cache_sha256=job["cache_sha256"])
            if profile=="g64":
                expect(job,**plan["original_controls"][mode+"-"+name])
            else:
                # The short K32 forced run is its own independent control.
                expect(plan["controls"][name],prompt=prompt,
                       **{mode:None if mode=="forced" and name=="chat_short" else ids})
            s = grade(ids,target(name,projects),mode=="forced")
            row = report["runs"][i]
            expect(row, count=1,exact=int(s["exact"]),command=cmd)
            expect(row["tasks"][name]["score"], correct=s["fields"],exact=s["exact"],stopped=True,
                   foreign_visible=[],foreign_anywhere=[])
            if mode=="forced":
                if name!="chat_short":
                    check(ids==anchors[name][profile],"changed 64-ID project control")
                prefix = through(ids)
            else:
                check(ids==prefix,"natural and forced prefix disagree")
                results[name]=dict(length=q["length"],through_stop=len(ids),correct=s["correct_stopped"])
    return results


def review(root=ROOT):
    root=Path(root).resolve()
    projects = {q["name"]:q for q in read(root/"project-verification/manifest.json",PROJECT)["cases"]
                if q["size"]==N and q["name"] in (*NAMES,"chat_short")}
    base=root/"project-cycle/evidence/precision"
    meta=read(base/"study.json",PRECISION)
    def load(key):
        return read(base/"records"/key,meta["files"]["records/"+key])
    pp=read(base/"records/plan.json",meta["pins"]["plan"])
    pv=read(base/"verified.json",meta["review_sha256"])
    expect(pv, registration=meta["pins"]["plan"],trials=16,forced_ids=1024,foreign_ticket_warnings=[])
    current=package(root,"k32-02")
    kp,kv,_=current
    expect(kp, checkpoint=CHECKPOINT,project=PROJECT,precision=PRECISION,
           precision_plan=pv["registration"],inputs=pp["inputs"],groups={"key":32,"value":64})
    expect(pp, checkpoint=CHECKPOINT,project=PROJECT)
    anchors,rows={},[]
    for name in NAMES:
        first, = [r for r in pv["pairs"] if r["name"]==name]
        second, = [r for r in kv["pairs"] if r["n"]==N and r["name"]==name]
        prompt, = {j["prompt_file_sha256"] for j in pp["jobs"] if j["name"]==name}
        anchors[name],row=cross(name,target(name,projects),(pp,pv,load),current,first,second,prompt,projects)
        rows.append(row)
    check(len(set(r["prompt_sha256"] for r in rows))==8,"duplicate question")
    totals={}
    for profile,size in BYTES.items():
        scores=[r["profiles"][profile] for r in rows]
        totals[profile]=dict(allocated_bytes=PITCH*size,
                             sampled_peak_bytes=max(s["sampled_peak_bytes"] for s in scores),
                             **{k:sum(s[k] for s in scores) for k in ("correct_positions","exact","correct_stopped")},
                             stopped=sum(s["stop_id"] is not None for s in scores))
    return dict(prompts=len(rows),fields=sum(len(r["profiles"]["g64"]["fields"]) for r in rows),
                published_sha256={"precision":PRECISION,**INDEX},
                matched_g64_ids=64*len(rows),profiles=totals,questions=rows,
                g64_repeat_peak_bytes=max(r["g64_repeat_peak_bytes"] for r in rows),
                k32_bf16_same_through_stop=sum(r["equal_through_stop"] for r in rows),
                k32_bf16_same_forced=sum(r["first_difference"] is None for r in rows),
                fresh_natural={k:natural(root,k,projects,anchors) for k in ("g64","k32")},
                layer_major_logical_bytes=dict(hidden=(N-1)*5120*2,one_layer_kv=(N-1)*8*128*2*2),
                timing_eligible=False,release_qualified=False)


if __name__=="__main__":
    print(json.dumps(review(),sort_keys=True,indent=2,allow_nan=False))
