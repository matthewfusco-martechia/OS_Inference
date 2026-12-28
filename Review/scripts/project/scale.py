"""Measure immutable prefix storage and serial scheduling for 1/2/4/8 slots.

The first screen is a fresh wave of requests. The second replaces each
private suffix in the same resident slot. Each process runs one registered
plan. All arrivals are simultaneous. Nothing here measures grouped attention.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
from statistics import median

here = Path(__file__).resolve().parent
capture = runpy.run_path(str(here/"screen_capture.py"))
ref, work, classic = capture["ref"], capture["ref"]["work"], capture["classic"]
check, parse, emit = (capture[k] for k in ("check","parse","emit"))
fields, compact, positive = (classic[k] for k in ("fields","compact","positive"))
R, CAP, PITCH, TAIL = classic["ROW"], 6144, 8704, 2560
tickets = ("319857","685293","798413","145639","374856","921564","853142","561382",
           "538271","786352","289761","617954","943168","472681","139425","864923")
modes = ("serial","independent","shared","provisioned")
WAVES = {
    "first": [(n,1,m) for n in (1,2,4,8) for m in (modes if n==8 else modes[:3])],
    "replace": [(n,2,m) for n in (8,4,2,1) for m in (
        ("shared","provisioned","serial") if n==8 else ("shared","independent","serial"))]
}
keys = set(("run case route size sequence slot slots round rounds prompt_sha256 status audit ids cache_sha256 "
            "cache_bytes reused processed shared_tokens prefix_used allocated_bytes retained_bytes held_bytes "
            "required_bytes budget_bytes retained_sha256 initialize_s ttft_s visible_s total_s wall_s entry_from_spawn_s "
            "request_from_spawn_s peak_mlx_bytes").split())


def make(tok):
    # Match the previously registered project. Distinct one-token identifiers
    # force the earliest private difference to occur exactly at offset 6,144.
    parent = ref["verify"]["fixture"](tok,work["FROZEN"])[8192,"agent_a"]
    offset = parent["fact_offsets"][-1]
    prompts, meta, cases, symbols = {}, {}, [], set()
    for i,ticket in enumerate(tickets):
        slot, turn = i%8, i//8
        name = f"s{slot}r{turn}"
        ids = parent["ids"].copy()
        symbol, = tok.encode(chr(65+i), add_special_tokens=False).ids
        check(symbol not in symbols, "duplicate marker")
        symbols.add(symbol)
        ids[CAP] = symbol
        ids[offset:offset+6] = tok.encode(ticket,add_special_tokens=False).ids
        check(len(ids)==8192 and tok.decode(ids[offset:offset+6])==ticket,"private ticket layout")
        text = tok.decode(ids)
        check([v for v in tickets if v in text]==[ticket],"input ticket crossover")
        content = emit(ids)
        filename = f"8192/{name}.json"
        case = dict(name=name,path=filename,sha256=sha256(content).hexdigest(),slot=slot,round=turn)
        cases.append(case)
        prompts[filename] = content
        meta[name] = dict(case,expected=parent["expected"][:3]+[ticket],session=name,
                          field_names=parent["field_names"])
    data = emit(dict(schema=1,cases=cases))
    prompts["scale.json"] = data
    return prompts,meta,sha256(data).hexdigest()


def layout(wave,binary,manifest):
    check(type(binary) is str and len(binary)==64 and binary.strip("0") and
          all(c in "0123456789abcdef" for c in binary),"binary digest")
    return dict(schema=1,wave=wave,profile=work["prior"]["PROFILE"],platform=classic["HOST"],
                binary=binary,manifest=manifest,driver_sha256=ref["DRIVER"],
                original=ref["verify"]["MANIFEST_PIN"],arrival="all after initialization",
                ready=8192,authorized=CAP,limit=64,reserve_tokens=TAIL,
                schedule=[["scale-"+mode,str(n),str(turns),manifest] for n,turns,mode in WAVES[wave]])


def register(root,fixtures,wave,binary,tok):
    data,_,pin = make(tok)
    if not fixtures.exists():
        fixtures.mkdir(mode=0o700, parents=True)
        (fixtures/"8192").mkdir(mode=0o700)
        for name,item in data.items():
            with (fixtures/name).open("xb") as out:
                out.write(item)
    check(all((fixtures/f).read_bytes()==v for f,v in data.items()),"fixture drift")
    driver = ref["load_driver"]()
    plan = emit(layout(wave,driver.file_hash(binary),pin))
    root.mkdir(mode=0o700,parents=True)
    (root/"plan.json").write_bytes(plan)
    return sha256(plan).hexdigest()


def registration(root,pin,tok):
    data,meta,expected = make(tok)
    raw = (root/"plan.json").read_bytes()
    check(sha256(raw).hexdigest()==pin, "changed registration")
    plan = parse(raw)
    check(raw==emit(layout(plan["wave"],plan["binary"],expected)), "unregistered schedule")
    return data,meta,plan


def run(root,pin,fixtures,binary,tok,i):
    data,_,plan = registration(root,pin,tok)
    check(0<=i<len(plan["schedule"]), "trial index")
    check(all((fixtures/f).read_bytes()==v for f,v in data.items()),"fixture drift")
    driver = ref["load_driver"]()
    check(driver.file_hash(binary)==plan["binary"], "changed binary")
    capture["check_host"](driver,Path(os.environ["OSCILLA_MODEL_DIR"]))
    spec = plan["schedule"][i]
    _,n,turns,mode = spec
    rows,trace = capture["run"](driver,binary,plan["binary"],fixtures,root,f"trial-{i:02}",spec)
    deferred = spec[0]=="scale-independent" and n=="8"
    check(len(rows)==(7 if deferred else int(n)*int(turns)), "unexpected row count")
    check(rows[-1]["status"]==("deferred" if deferred else "ok"),"unexpected admission")
    check(trace["samples"], "no memory samples")


def geometry(n,mode,j):
    # Counts are in tokens until the last conversion. Replacing a slot retains
    # its old allocation while the new private tail is under construction.
    budget = (4096 if mode=="provisioned" else 2560)<<20
    serial,shared = mode=="serial",mode=="shared"
    def used(k):
        return 0 if not k else ((CAP+k*TAIL) if shared else k*PITCH)*R
    held = 0 if serial else used(min(j,n))
    required = held+(TAIL+(TAIL if shared and j else PITCH))*R
    denied = required>budget
    after = held if denied else used(1 if serial else min(n,j+1))
    cap = CAP if shared and not denied else 0
    reuse = cap if j else 0
    return dict(held_bytes=held,required_bytes=required,budget_bytes=budget,
                allocated_bytes=after,retained_bytes=0 if serial else after,
                cache_bytes=0 if denied else (8192+63)*R, prefix_used=cap,
                shared_tokens=cap,reused=reuse,processed=0 if denied else 8192-reuse,
                status="deferred" if denied else "ok")


def quality(r,case,tok):
    ids = r["ids"]
    check(type(ids) is list and len(ids)==64 and all(type(x) is int and 0<=x<151936 for x in ids),"output")
    score = ref["verify"]["score"](tok,ids,case)
    check(score["visible"] == (r["visible_s"] is not None), "visible time mismatch")
    for text in (tok.decode(ids,skip_special_tokens=False),tok.decode(ids,skip_special_tokens=True)):
        check(not any(s in text for s in (*tickets,*work["SECRETS"].values(),"704916")
                      if s!=case["expected"][-1]),"private ticket crossover")
    return score


def trial(plan,i,meta,rows,trace,tok):
    n,turns,mode = WAVES[plan["wave"]][i]
    spec = plan["schedule"][i]
    count = min([j+1 for j in range(n*turns) if geometry(n,mode,j)["status"]=="deferred"]+[n*turns])
    check(len(rows)==count,"incomplete or extra rows")
    first = rows[0]
    start, entry, init = (first[k] for k in ("request_from_spawn_s","entry_from_spawn_s","initialize_s"))
    check(positive(entry) and positive(init) and positive(start) and start>=entry+init-1e-6,"process clock")
    end = start
    ready, wait, correct, hits, retained, scores = [], [], 0, 0, {}, []
    for j,r in enumerate(rows):
        name = f"s{j%n}r{j//n}"
        case = meta[name]
        check(set(r)==keys,"row schema")
        fields(r,"trial", run=f"trial-{i:02}-{j}", case=name, slot=j%n, slots=n, round=j//n,
               rounds=turns, sequence=j, size=8192, audit=True, prompt_sha256=case["sha256"],
               entry_from_spawn_s=entry,initialize_s=init,route=spec[0],**geometry(n,mode,j))
        clock, wall = r["request_from_spawn_s"], r["wall_s"]
        check(positive(clock) and positive(wall) and clock>=end-1e-6 and
              type(r["peak_mlx_bytes"]) is int and r["peak_mlx_bytes"]>0,"nonserial service")
        end = clock+wall
        if r["status"]=="ok":
            t,v,final = r["ttft_s"],r["visible_s"],r["total_s"]
            check(positive(t) and positive(final) and t<=final<=wall and
                  (v is None or positive(v) and t<=v<=final),"invalid generation clocks")
            score = quality(r,case,tok)
            correct += int(score["exact"])
            hits += sum(score["correct"].values())
            scores.append(dict(case=name,correct=score["exact"],positions=score["correct"],
                               empty=score["limit_without_answer"],malformed=score["malformed_runs"]))
            digest = r["cache_sha256"]
            check(type(digest) is str and len(digest)==64 and digest.strip("0") and
                  all(c in "0123456789abcdef" for c in digest),"cache digest")
            if mode!="serial":
                retained[str(j%n)] = digest
            wait.append(clock-start)
            if v is not None:
                ready.append(clock-start+v)
        else:
            fields(r,"deferred",ids=[],cache_sha256=None,ttft_s=None,total_s=None,visible_s=None)
        fields(r,"final resident branch audits",retained_sha256=retained if j==count-1 else None)
    proc = classic["process"](trace,spec,plan["binary"],end)
    check(proc["samples"] and proc["power"]=="AC Power","power or sampling")
    seconds = end-start
    return dict(index=i,mode=mode,slots=n,rounds=turns,completed=len(scores),tasks=n*turns,
                deferred=rows[-1]["status"]=="deferred",retained_bytes=rows[-1]["retained_bytes"],
                peak_required_bytes=max(r["required_bytes"] for r in rows),budget_bytes=rows[0]["budget_bytes"],
                audited_branches=len(retained),correct=correct,field_hits=hits,answers=scores,
                reused=sum(r["reused"] for r in rows),processed=sum(r["processed"] for r in rows),
                service_s=seconds,matched_ids=0,matching_caches=0,correct_per_minute=correct*60/seconds,
                output_ids_per_s=64*len(scores)/seconds,queue_max_s=max(wait),
                median_visible_s=median(ready) if ready else None,missing_visible=len(scores)-len(ready),
                last_visible_s=max(ready,default=None),**proc)


def replay(root,pin,tok,evidence=None):
    _,meta,plan = registration(root,pin,tok)
    evidence_files = {"plan.json": pin}
    def read(name):
        data = (root/name).read_bytes()
        evidence_files[name] = sha256(data).hexdigest()
        return data
    records, trials, fingerprints = [], [], {}
    schedule = plan["schedule"]
    check(sorted(p.name for p in root.glob("trial-*"))==[f"trial-{i:02}" for i in range(len(schedule))],
          "missing trial or extra trial")
    for i in range(len(schedule)):
        trace = parse(read(f"trial-{i:02}/trace.json"))
        rows = [parse(line) for line in read(f"trial-{i:02}/results.jsonl").splitlines()]
        trials.append(trial(plan,i,meta,rows,trace,tok))
        records.append(rows)
    check(len({t["power"] for t in trials})==1,"mixed power")
    fresh = {}
    for result,items in zip(trials,records,strict=True):
        if result["mode"]=="serial":
            for r in items:
                ref["ensure_same"](r,fresh.setdefault(r["case"],r))
    for result,items in zip(trials,records,strict=True):
        for r in items:
            if r["status"]=="ok":
                ref["ensure_same"](r,fresh[r["case"]])
                check(fingerprints.setdefault(r["cache_sha256"],r["case"])==r["case"],"digest crossover")
                if result["mode"]!="serial":
                    result["matched_ids"] += 64
                    result["matching_caches"] += 1
    comparisons = []
    for n in (1,2,4,8):
        by = {t["mode"]:t for t in trials if t["slots"]==n}
        serial,shared,independent = by["serial"],by["shared"],by["provisioned" if n==8 else "independent"]
        check(all(t["completed"]==t["tasks"] and not t["deferred"] for t in (serial,shared,independent)),
              "incomplete control")
        comparisons.append(dict(slots=n,vs_serial=serial["service_s"]/shared["service_s"],
                                vs_independent=independent["service_s"]/shared["service_s"],
                                storage_saved_bytes=independent["retained_bytes"]-shared["retained_bytes"],
                                fraction_total_saved=1-shared["retained_bytes"]/independent["retained_bytes"],
                                fraction_prefix_saved=1-1/n))
    checksum = sha256((compact(evidence_files)+"\n").encode()).hexdigest()
    check(evidence is None or evidence==checksum,"evidence changed")
    return dict(schema=1,scope="Synthetic simultaneous arrivals with serial scheduling. One process per arm. No p95.",
                wave=plan["wave"],binary=plan["binary"],evidence_sha256=checksum,files=evidence_files,
                release_qualified=False,trials=trials,comparisons=comparisons,
                matched_ids=sum(t["matched_ids"] for t in trials),
                matching_caches=sum(t["matching_caches"] for t in trials),
                correct=sum(t["correct"] for t in trials),completed=sum(t["completed"] for t in trials))


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("init","run","replay"))
    ap.add_argument("root",type=Path)
    ap.add_argument("--tokenizer",type=Path,required=True)
    ap.add_argument("--binary",type=Path)
    ap.add_argument("--fixtures",type=Path)
    ap.add_argument("--wave",choices=sorted(WAVES))
    ap.add_argument("--pin")
    ap.add_argument("--evidence")
    ap.add_argument("--index",type=int)
    a = ap.parse_args()
    os.umask(0o077)
    tok = work["tokenizer"](a.tokenizer)
    if a.action in ("init","run"):
        if a.binary is None or a.fixtures is None:
            ap.error("--binary and --fixtures required")
        binary = a.binary.resolve(strict=True)
        directory = a.fixtures.resolve()
    if a.action=="init":
        if not a.wave:
            ap.error("--wave required")
        print(register(a.root,directory,a.wave,binary,tok))
    elif a.action=="run":
        run(a.root,a.pin,directory,binary,tok,a.index)
    else:
        print(json.dumps(replay(a.root,a.pin,tok,a.evidence),indent=2,allow_nan=False))
