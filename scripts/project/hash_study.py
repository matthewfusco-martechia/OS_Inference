"""Paired process restart study for bounded serial and parallel fingerprints.

A process writes exactly one synthetic encrypted archive in each block.
Both binaries then restore all three requests from that exact archive, with
fresh controls. The second block exchanges writers and reverses the read order.
No archive, key, checkpoint contents or absolute path goes into the evidence.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import secrets
import shutil
import tempfile

HERE = Path(__file__).resolve().parent
reg = runpy.run_path(str(HERE/"registration.py"))
ref, api = reg["chat"], reg["classic"]
verify,work,parse,check,fields,compact = (api[k] for k in ("verify","work","parse","check","fields","compact"))
encode = reg["encode"]
MODES = ("serial","parallel")
CASES = ("baseline","agent_a","edit_at")
TRACE = set("attempted binary_sha256 command elapsed_s missed power_end power_start sampled_peak_bytes samples swapouts wall_s".split())


def schedule(writer):
    first = [["serial","fresh","baseline"],["serial","restored","baseline"],["parallel","restored","baseline"],
             ["parallel","restored","agent_a"],["serial","restored","agent_a"],["parallel","fresh","agent_a"],
             ["serial","restored","edit_at"],["serial","fresh","edit_at"],["parallel","restored","edit_at"]]
    if writer=="parallel":
        first = [[("parallel" if kind=="serial" else "serial") if mode=="fresh" else kind,mode,name]
                 for kind,mode,name in reversed(first)]
    return [[writer,"save","baseline"],*first]


def layout(n,ids):
    check(type(n) is int and n in (8192,32704) and set(ids)==set(MODES) and
          len(set(ids.values()))==2,"requires two distinct binaries")
    registrations = {k:reg["registration"](ids[k]) for k in MODES}
    return dict(schema=1,size=n,profile=registrations,platform=api["HOST"],power="AC Power",
                files="warm, fresh process on every command",
                blocks={writer:schedule(writer) for writer in MODES},fingerprint="ten whole-file digests in fixed order")


def init(root,n,bins):
    d = ref["load_driver"]()
    raw = encode(layout(n,{k:d.file_hash(p) for k,p in bins.items()}))
    root.mkdir(mode=0o700,parents=True)
    (root/"plan.json").write_bytes(raw)
    return sha256(raw).hexdigest()


def registered(root,pin):
    raw = (root/"plan.json").read_bytes()
    check(sha256(raw).hexdigest()==pin,"registration pin")
    plan = parse(raw)
    ids = {k:v["binary_sha256"] for k,v in plan["profile"].items()}
    check(raw==encode(layout(plan["size"],ids)),"changed plan")
    return plan,ids


def run(root,pin,writer,fixtures,bins):
    plan, ids = registered(root,pin)
    model = Path(os.environ["OSCILLA_MODEL_DIR"])
    d = ref["load_driver"]()
    check(os.environ.get("OS_CORE_QUEUE")=="1" and d.platform()==api["HOST"] and
          shutil.disk_usage(d.ROOT).free>10<<30,"hardware queue or storage")
    check(d.file_hash(fixtures/"manifest.json")==verify["MANIFEST_PIN"],"manifest")
    verify["fixture"](work["tokenizer"](model/"tokenizer.json"),fixtures/"manifest.json")
    # Verify every asset before and after. Inputs also have to pass the reader's lease.
    def assets():
        for kind,path in bins.items():
            check(reg["inspect"](model,path)==plan["profile"][kind],"probe or model changed")
    assets()
    folder = root/writer
    folder.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        scratch = Path(temp)/"archive"
        key = secrets.token_bytes(32)
        for j,(kind,mode,name) in enumerate(plan["blocks"][writer]):
            check(d.file_hash(bins[kind])==ids[kind] and d.power()==plan["power"],"changed binary or power")
            d.PROBE = bins[kind]
            d.run_trial(fixtures,folder,f"{writer}-{j:02}",(mode,name),plan["size"],scratch,key)
    assets()


def replay(root,pin,tok,evidence=None):
    plan, ids = registered(root,pin)
    index = verify["fixture"](tok,work["FROZEN"])
    n = plan["size"]
    files = {"plan.json":pin}
    def read(name):
        data = (root/name).read_bytes()
        files[name] = sha256(data).hexdigest()
        return data
    fresh,typed,pairs,allcases,history = {},{},[],[],{}
    for writer in MODES:
        steps = schedule(writer)
        rows = [parse(line) for line in read(writer+"/results.jsonl").splitlines()]
        expect = [f"{writer}-{i:02}.trace.json" for i in range(len(steps))]
        check(len(rows)==len(steps) and sorted(p.name for p in (root/writer).glob("*.trace.json"))==expect,
              "incomplete or extra trials")
        group = {}
        for i,((kind,mode,name),row) in enumerate(zip(steps,rows,strict=True)):
            label = f"{writer}-{i:02}"
            spec = [mode,name]
            end,quality = api["request"](row,label,0,spec,n,None,{},index,tok)
            check(not quality["foreign_anywhere"] and not quality["foreign_visible"],"different ticket observed")
            seen = history.setdefault(row["cache_sha256"],name)
            check(seen==name,"cache digest crossover")
            trace = parse(read(f"{writer}/{label}.trace.json"))
            check(set(trace)==TRACE,"unexpected process trace")
            proc = api["process"](trace,spec,ids[kind],end)
            check(proc["samples"] and proc["power"]==plan["power"],"power or memory")
            if mode=="fresh":
                ref["ensure_same"](row,fresh.setdefault(name,row))
            keys = ("spawn_visible_s","ttft_s","visible_s","total_s","reused","processed",
                    "initialize_s","prepare_s","fingerprint_s","restore_s","write_s","archive_read_bytes",
                    "archive_write_bytes")
            trial = dict(writer=writer,case=name,kind=kind,mode=mode,correct=quality["exact"],request_wall_s=row["wall_s"],
                         correct_fields=sum(quality["correct"].values()),**{k:row[k] for k in keys if k in row},**proc)
            group[name, mode if mode!="restored" else kind] = trial
            allcases.append(trial)
            typed[label] = row
        for name in CASES:
            control,a,b = [group[name,style] for style in ("fresh",*MODES)]
            t,s,p = (item["spawn_visible_s"] for item in (control,a,b))
            visible = all(api["positive"](x) for x in (t,s,p))
            pairs.append(dict(writer=writer,case=name,visible=visible,fresh_s=t,serial_s=s,parallel_s=p,
                              serial_fingerprint_s=a["fingerprint_s"],parallel_fingerprint_s=b["fingerprint_s"],
                              serial_restore_s=a["restore_s"],parallel_restore_s=b["restore_s"],
                              reused=a["reused"],fresh_to_parallel_s=t-p if visible else None,
                              serial_to_parallel_s=s-p if visible else None))
    for row in typed.values():
        ref["ensure_same"](row,fresh[row["case"]])
    checksum = sha256((compact(files)+"\n").encode()).hexdigest()
    check(evidence is None or checksum==evidence,"changed evidence")
    complete = all(t["sampled_below_12_gib"] and not t["other_missed_polls"] and t["correct"] for t in allcases)
    good = all(p["visible"] and p["serial_to_parallel_s"]>0 and p["fresh_to_parallel_s"]>0 for p in pairs)
    # The six fresh calls are controls. Two saves and twelve restores are evaluated.
    return dict(schema=1,release_qualified=False,size=n,evidence_sha256=checksum,files=files,
                trials=allcases,pairs=pairs,matched_ids=14*64,matching_caches=14,
                correct_tasks=sum(t["correct"] for t in allcases),eligible_for_next_screen=complete and good,
                parallel_wins=sum(p["visible"] and p["serial_to_parallel_s"]>0 for p in pairs),
                scope="Each paired read follows the same encrypted save. Block two reverses order and writer. "
                      "Startup includes the warm-files probe process and model opening, excluding the app.")


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("init","run","replay"))
    ap.add_argument("root",type=Path)
    ap.add_argument("--serial",type=Path)
    ap.add_argument("--parallel",type=Path)
    ap.add_argument("--size",type=int,choices=(8192,32704))
    ap.add_argument("--writer",choices=MODES)
    ap.add_argument("--fixtures",type=Path)
    ap.add_argument("--pin")
    ap.add_argument("--evidence")
    ap.add_argument("--tokenizer",type=Path)
    a = ap.parse_args()
    os.umask(0o077)
    if a.action!="replay":
        if not a.serial or not a.parallel:
            ap.error("two binaries required")
        binaries = {k:getattr(a,k).resolve(strict=True) for k in MODES}
    if a.action=="init":
        print(init(a.root,a.size,binaries))
    elif a.action=="run":
        if not a.writer or not a.fixtures:
            ap.error("a writer and fixtures are required")
        run(a.root.resolve(strict=True),a.pin,a.writer,a.fixtures.resolve(strict=True),binaries)
    else:
        print(json.dumps(replay(a.root,a.pin,work["tokenizer"](a.tokenizer),a.evidence),indent=2,allow_nan=False))
