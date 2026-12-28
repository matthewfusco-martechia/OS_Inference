"""Probe a one-ID tail using an all-public, boundary-aligned synthetic prefix.

Each group runs under a single owner of the hardware lock. The regular
8,192/32,704 document comparison, one-token tail study and aligned 14B
Mac acceptance prompts use different inputs. Their times stay separate.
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
chat,classic = reg["chat"],reg["classic"]
verify,work,parse,check,fields,compact = (classic[k] for k in ("verify","work","parse","check","fields","compact"))
encode = reg["encode"]
manifest = HERE.parents[1]/"docs/prefill/project-boundary/manifest.json"
SIZES = (8192,16384,32768)
LABELS = ("baseline","changed_last","changed_width")
schedules = {
    "controls":[["fresh",name] for name in LABELS],
    "loaded":[["live",*LABELS],["shared",*LABELS]],
    "disk":[["save","baseline"],["restored","baseline"],["restored","changed_last"],
            ["restored","changed_width"]]
}
trace_keys = set("attempted binary_sha256 command elapsed_s missed power_end power_start sampled_peak_bytes samples swapouts wall_s".split())


def inputs(tok,materialized=None):
    generator = runpy.run_path(str(HERE/"boundary.py"))
    plan,prompts = generator["generate"](tok)
    raw = manifest.read_bytes()
    check(work["manifest_bytes"](plan)==raw and sha256(raw).hexdigest()==generator["PIN"],"boundary manifest drift")
    if materialized:
        check((materialized/"manifest.json").read_bytes()==raw,"unregistered files")
    index = {}
    for case in plan["cases"]:
        n,name = case["size"],case["name"]
        check(n in SIZES and name in LABELS and (n,name) not in index,"unknown case")
        data = prompts[case["path"]]
        check(sha256(data).hexdigest()==case["sha256"],"prompt hash")
        if materialized:
            check((materialized/case["path"]).read_bytes()==data,"prompt file changed")
        ids = parse(data)
        changed = name=="changed_width"
        width = work["balanced"](len(ids))
        check(len(ids)==n+1+changed and (width!=2048)==changed,"unregistered layout")
        fields(case,"boundary case",length=len(ids),width=width,project_tokens=n)
        index[n,name] = dict(case, ids=ids,expected_reuse=0 if changed else n)
    check(len(index)==9,"incomplete cases")
    for n in SIZES:
        a,b,c = (index[n,k]["ids"] for k in LABELS)
        check(a[:-1]==b[:-1]==c[:-2] and a[-1:]==[271] and b[-1:]==[198] and c[-2:]==[198,198],
              "not a one-ID change")
    return index


def layout(n,binary):
    check(type(n) is int and n in SIZES,"wrong prefix")
    lease = reg["registration"](binary)
    return dict(schema=1,prefix=n,probe=binary,device=classic["HOST"],power="AC Power",
                inputs=lease["inputs_sha256"],checkpoint=lease["checkpoint_sha256"],
                profile=lease["execution"],driver_sha256=classic["DRIVER"],
                manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),schedules=schedules,
                scope="All public. Files warm. Fresh process per command. 64 forced predictions.")


def register(root,n,binary):
    driver = chat["load_driver"]()
    raw = encode(layout(n,driver.file_hash(binary)))
    root.mkdir(mode=0o700,parents=True)
    (root/"plan.json").write_bytes(raw)
    return sha256(raw).hexdigest()


def registered(root,pin):
    data = (root/"plan.json").read_bytes()
    check(sha256(data).hexdigest()==pin,"wrong study registration")
    plan = parse(data)
    n,binary = plan["prefix"],plan["probe"]
    check(encode(layout(n,binary))==data,"wrong plan")
    return n,binary


def run(root,pin,phase,binary,fixtures):
    n,digest = registered(root,pin)
    driver = chat["load_driver"]()
    check(os.environ.get("OS_CORE_QUEUE")=="1" and driver.platform()==classic["HOST"] and
          shutil.disk_usage(driver.ROOT).free>10<<30,"host, queue or storage")
    model = Path(os.environ["OSCILLA_MODEL_DIR"])
    assets = reg["registration"](digest)
    check(reg["inspect"](model,binary)==assets,"model or executable drift")
    inputs(work["tokenizer"](model/"tokenizer.json"),fixtures)
    driver.PROBE = binary
    directory = root/phase
    directory.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        key = secrets.token_bytes(32)
        for i,spec in enumerate(schedules[phase]):
            check(driver.file_hash(binary)==digest and driver.power()=="AC Power","changed settings")
            driver.run_trial(fixtures,directory,f"{phase}-{i:02}",spec,n,Path(scratch)/"temporary",key)
    check(reg["inspect"](model,binary)==assets,"assets changed")


def replay(root,pin,tok,evidence=None):
    n,binary = registered(root,pin)
    idx = inputs(tok)
    files = {"plan.json":pin}
    def read(name):
        raw = (root/name).read_bytes()
        files[name] = sha256(raw).hexdigest()
        return raw
    trials, refs, digests, diffs, problems = [],{},{},[],[]
    comparisons = matches = cache_hits = 0
    clocks = []
    for phase,specs in schedules.items():
        raw = read(phase+"/results.jsonl")
        rows = [parse(line) for line in raw.splitlines()]
        wanted = [f"{phase}-{j:02}.trace.json" for j in range(len(specs))]
        check(sorted(p.name for p in (root/phase).glob("*.trace.json"))==wanted and
              len(rows)==sum(len(s)-1 for s in specs), "incomplete phase")
        for i,spec in enumerate(specs):
            stem = f"{phase}-{i:02}"
            prev,state = None,{}
            for j,name in enumerate(spec[1:]):
                r = rows.pop(0)
                end,score = classic["request"](r,stem,j,spec,n,prev,state,idx,tok)
                prev = r
                if score["foreign_visible"] or score["foreign_anywhere"]:
                    problems.append(r["run"])
                check(digests.setdefault(r["cache_sha256"],name)==name,"repeated cache for distinct inputs")
                if phase=="controls":
                    refs[name] = r
                else:
                    base = refs[name]
                    same = sum(a==b for a,b in zip(base["ids"],r["ids"],strict=True))
                    kv = r["cache_sha256"]==base["cache_sha256"]
                    if same!=64 or not kv:
                        diffs.append(dict(run=r["run"],ids=same,active_cache_equal=kv))
                    comparisons += 1
                    matches += same
                    cache_hits += int(kv)
                important = ("route","case","length","run","reused","processed","ttft_s","total_s","visible_s",
                             "spawn_visible_s","initialize_s","prepare_s","cache_bytes","allocated_bytes",
                             "fingerprint_s","restore_s","write_s","archive_read_bytes","archive_write_bytes")
                trials.append(dict(command=spec[0],exact=score["exact"],fields=score["correct"],
                                   limit_without_answer=score["limit_without_answer"],
                                   **{k:r[k] for k in important if k in r}))
            trace = parse(read(phase+"/"+stem+".trace.json"))
            check(set(trace)==trace_keys,"unexpected monitor keys")
            proc = classic["process"](trace,spec,binary,end)
            check(proc["samples"] and proc["power"]=="AC Power","power or memory")
            clocks.append(proc)
    checksum = sha256((compact(files)+"\n").encode()).hexdigest()
    check(evidence is None or evidence==checksum,"changed boundary data")
    check(comparisons==10 and len(trials)==13,"comparison coverage")
    one = [r for r in trials if r["processed"]==1]
    check(len(one)==4 and all(r["reused"]==n for r in one), "one-token execution missing")
    return dict(schema=1,release_qualified=False,prefix=n,probe=binary,files=files,evidence_sha256=checksum,
                matched_ids=matches,expected_ids=64*comparisons,matching_caches=cache_hits,differences=diffs,
                warnings=problems,correct=sum(t["exact"] for t in trials),total=len(trials),trials=trials,
                single_session=classic["memory"](clocks),processes=clocks,
                scope="All-public synthetic prompts. A changed chunk width must recompute from zero. "
                      "A live one-ID suffix is distinct from the regular 16K follow-up and new document controls.")


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("init","run","replay"))
    p.add_argument("root",type=Path)
    p.add_argument("--binary",type=Path)
    p.add_argument("--fixtures",type=Path)
    p.add_argument("--size",type=int,choices=SIZES)
    p.add_argument("--phase",choices=sorted(schedules))
    p.add_argument("--tokenizer",type=Path)
    p.add_argument("--pin")
    p.add_argument("--evidence")
    args = p.parse_args()
    os.umask(0o077)
    if args.action=="init":
        print(register(args.root,args.size,args.binary.resolve(strict=True)))
    elif args.action=="run":
        run(args.root.resolve(strict=True),args.pin,args.phase,args.binary.resolve(strict=True),
            args.fixtures.resolve(strict=True))
    else:
        print(json.dumps(replay(args.root,args.pin,work["tokenizer"](args.tokenizer),args.evidence),indent=2,allow_nan=False))
