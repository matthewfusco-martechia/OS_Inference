"""Register, capture and replay a diagnostic affine4 KV group-size comparison.

Only run launches a device process. Use --repo to select a trusted research
checkout. All helper code is pinned before import. Output folders are data.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import signal
import subprocess
import tempfile
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HELPER = "889f1864acc3db8e8c81a0958d29bdbbeb1b79eae627679050e99d3e911f7822"
DEPS = ("project/support project/quality project/workload project/verify project/campaign "
        "project/report project/chat project/registration context_capacity compare "
        "weight_residency resident_memory long_context").split()
SOURCE = "6099e885e581666e051e445addebbda3c01918540efc32f1fe8fa16f95c20091"
PRECISION = "c42d28bb515c3b24995ce5cf095d31ae28544217207849998173121ad1c612d3"
PRECISION_PLAN = "3ae770d31b941c01ff88f3f63a9db79aebfaf8125139ad8860e4f1d204326631"
SHORT = "b1afac20df781c365821fcbd01b172bf8817f4170d1950e5b3a8ecc639e78ea2"
SHORT_PROMPT = "05cc02989f4260066170adb39bb6a392f93e4ca114257f19cb8d2f5f3baddb77"
STAGES = {64:"bd5bb63c3c362e87aac5ee1cea3a86215655b795e4c550b6269a169bfe820e4b",
          32:"8049fe44e282cd66c3397bf4b8007dbec3a8324e3c287dd1b847bcd2ba6e9332"}
OBJECTS = [x+".o" for x in ("Cmlx ComplexModule Crypto EventSource Hub HuggingFace InternalCollectionsUtilities "
           "Jinja MLX MLXLLM MLXLMCommon MLXNN MLXOptimizers Numerics OrderedCollections OscillaKernels "
           "RealModule Tokenizers _NumericsShims yyjson").split()]
LENGTHS = {8192:9728,32704:33792}
BYTES = {64:46080,32:51200}
GROUPS = (64,32)
ORDER = (GROUPS,GROUPS[::-1],GROUPS[::-1],GROUPS)*2
GIB = 1 << 30
MAX_GAP = 1.5
TTL = 360
STANDARD = set(("engine prefill kv_bits kv_allocated_bytes dense_prefill split_prefill grouped_prefill "
                "prefill_step reused_tokens split_projections overlapped_attention token_ids prompt_ids "
                "text ttft_s first_text_s decode_tps phys_footprint_peak_bytes resident_bytes").split())


class Invalid(ValueError):
    pass


def check(ok,why):
    if not ok:
        raise Invalid(why)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(value):
    return (json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def write(path,raw):
    with path.open("xb") as output:
        output.write(raw)


def bounded(path,pin=None):
    check(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<4<<20,"invalid record file")
    raw = path.read_bytes()
    check(pin is None or digest(raw)==pin,"record checksum mismatch")
    return raw


def library(repo):
    """Validate all transitively loaded scripts before any checkout code runs."""
    scripts = repo.resolve(strict=True)/"scripts"
    def path(name):
        entry = scripts/name
        check(entry.resolve(strict=True)==entry,"linked runtime code")
        return entry
    hashes = {k+".py":digest(bounded(path(k+".py"))) for k in DEPS}
    check(digest(encode(hashes)[:-1])==SOURCE,"unregistered dependencies")
    runner = path("project/kv_quality.py")
    bounded(runner,HELPER)
    return runpy.run_path(str(runner))


def swift(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("/","\\/").encode()


def substitute(data,old,new):
    """Change exactly two JSON values, preserving original native float spellings."""
    for key in ("prompt_ids","text"):
        prefix = swift(key)+b":"
        target = prefix+swift(old[key])
        check(data.count(target)==1,"ambiguous stock payload")
        data = data.replace(target,prefix+swift(new[key]))
    return data


EMPTY = dict(prompt_ids=None,text=None)


def inflate(lib,tok,kept,prompt,raw_sha):
    row = lib["parse"](kept)
    check(row["prompt_ids"] is None and row["text"] is None and lib["valid_ids"](row["token_ids"],64),
          "unredacted result or invalid IDs")
    payload = dict(prompt_ids=prompt,text=tok.decode(row["token_ids"]))
    raw = substitute(kept,EMPTY,payload)
    check(digest(raw)==raw_sha,"reconstructed CLI bytes changed")
    return dict(row,**payload),raw


def prior(lib,tok,evidence):
    """Replay the redacted study through its original validator, without writing prompts."""
    base = evidence/"precision"
    study = lib["parse"](bounded(base/"study.json",PRECISION))
    def source(name):
        return bounded(base/name,study["files"][name])
    source("records/plan.json")
    jobs = lib["registered"](base/"records",PRECISION_PLAN)
    prompts,cases = lib["prompts"](tok),lib["cases"]()
    previous,stop = PRECISION_PLAN,0
    data = {}
    for job in jobs:
        stem = f'{job["index"]:02}'
        name = job["name"]
        trace = source("records/"+stem+".trace.json")
        t = lib["parse"](trace)
        prompt = prompts[job["command"][1]]
        row,raw = inflate(lib,tok,source("records/"+stem+".result.json"),lib["parse"](prompt),t["result_sha256"])
        _,stop = lib["validate"](row,t,job,cases[name],raw,previous,stop)
        previous = digest(trace)
        if job["bits"]==4:
            association = dict(study="precision",index=job["index"],result_sha256=t["result_sha256"])
            data[32704,name] = (prompt,cases[name],row["token_ids"],association)
    check([v[-1]["index"] for v in data.values()]==[0,3,5,6,8,11,13,14],"wrong controls")
    original = bounded(evidence/"v4-8192/8192-controls/results.jsonl",SHORT)
    control = lib["parse"](original.splitlines()[0])
    project,files = lib["work"]["generate"](tok)
    case, = [x for x in project["cases"] if x["size"]==8192 and x["name"]=="baseline"]
    short = files[case["path"]]
    lib["fields"](control,"8K baseline",case="baseline",size=8192,length=8192,reused=0,
                  route="fresh",cancelled=False,prompt_sha256=SHORT_PROMPT)
    check(digest(short)==SHORT_PROMPT and lib["valid_ids"](control["ids"],64),"wrong 8K control")
    data[8192,"baseline"] = (short,case,control["ids"],dict(study="v4-8192",index=0,result_sha256=SHORT))
    return data


def builds(paths,lib):
    pins,objects = {},None
    for group,path in paths.items():
        check(path.is_file() and os.access(path,os.X_OK),"missing standalone CLI")
        stage = lib["parse"](bounded(path.parent/"stage.json",STAGES[group]))
        for key,pin in stage["output"].items():
            bounded(path.parent/key,pin)
        raw = bounded(path.parent/"build-inputs.json")
        values = lib["parse"](raw)["objects"]
        check(set(values)==set(OBJECTS) and raw==encode(dict(stage=STAGES[group],objects=values)),
              "wrong build receipt")
        check(objects is None or objects==values,"different linked dependencies")
        objects = values
        pins[group] = digest(path.read_bytes())
    return pins,[objects[k] for k in OBJECTS]


class Study:
    def __init__(self,repo,tokenizer):
        self.lib = library(repo)
        self.tok = self.lib["work"]["tokenizer"](tokenizer)
        self.data = prior(self.lib,self.tok,repo/"docs/prefill/project-cycle/evidence")

    def plan(self,pins,objects):
        k = self.lib
        check(set(pins)==set(GROUPS) and len(set(pins.values()))==2 and
              all(type(v) is str and re.fullmatch("[a-f0-9]{64}",v) and v not in ("0"*64,k["CLI"])
                  for v in pins.values()),"two distinct CLI digests required")
        check(type(objects) is list and len(objects)==len(OBJECTS) and
              all(type(h) is str and re.fullmatch("[a-f0-9]{64}",h) and h!="0"*64 for h in objects),
              "incomplete dependency identities")
        linked = dict(zip(OBJECTS,objects,strict=True))
        schedule = [((8192,"baseline"),GROUPS)]
        schedule.extend(zip([key for key in self.data if key[0]==32704],ORDER,strict=True))
        jobs = []
        for (n,name),groups in schedule:
            stimulus,_,control,source = self.data[n,name]
            for group in groups:
                jobs.append(dict(index=len(jobs),n=n,name=name,group=group,
                    command=["probe",name+".ids.json","--kv-bits","4","--max-tokens","64"],
                    prompt_file_sha256=digest(stimulus),allocated=LENGTHS[n]*BYTES[group],
                    control=dict(source,ids_sha256=k["quality"]["stamp"](control))))
        return dict(schema=1,runner=digest(Path(__file__).read_bytes()),helper=HELPER,dependencies=SOURCE,
                    precision=PRECISION,precision_plan=PRECISION_PLAN,short_controls=SHORT,
                    registered_cli={str(g):pins[g] for g in GROUPS},host=k["classic"]["HOST"],
                    objects=objects,stage={str(g):STAGES[g] for g in GROUPS},
                    build_inputs={str(g):digest(encode(dict(stage=STAGES[g],objects=linked))) for g in GROUPS},
                    station=k["STUDY"],project=k["PROJECT"],inputs=k["assets"]["inputs_sha256"],
                    checkpoint=k["assets"]["checkpoint_sha256"],max_poll_interval_s=MAX_GAP,
                    target="Unseen evaluation only. More correct fields or strict answers, no losses, "
                           "no foreign tickets, all sampled peaks below 12 GiB and complete valid pairs.",
                    jobs=jobs)

    def registered(self,root,pin):
        raw = bounded(root/"plan.json",pin)
        actual = self.lib["parse"](raw)
        plan = self.plan({g:actual["registered_cli"][str(g)] for g in GROUPS},actual["objects"])
        check(raw==encode(plan),"registration drift")
        return plan

    def response(self,row,job):
        k = self.lib
        stimulus,_,_,_ = self.data[job["n"],job["name"]]
        check(set(row)==STANDARD|{"kv_group_size"},"unexpected CLI fields")
        k["fields"](row,job["name"],engine="oscilla-cpp-metal",prefill="mlx",dense_prefill=False,
                    split_prefill=False,grouped_prefill=False,split_projections=0,overlapped_attention=0,
                    reused_tokens=0,prefill_step=2048,kv_bits=4,kv_group_size=job["group"],
                    kv_allocated_bytes=job["allocated"])
        check(k["valid_ids"](row["prompt_ids"],job["n"]) and row["prompt_ids"]==k["parse"](stimulus)
              and k["valid_ids"](row["token_ids"],64) and row["text"]==self.tok.decode(row["token_ids"]),
              "wrong prompt, prediction count or forced text")
        for key in ("resident_bytes","phys_footprint_peak_bytes"):
            check(type(row[key]) is int and 0<row[key]<=k["classic"]["HOST"]["ram"],"invalid process counter")
        first,visible,tps = row["ttft_s"],row["first_text_s"],row["decode_tps"]
        check(k["positive"](first) and k["positive"](tps),"bad latency or rate")
        last = first+63/tps
        check((k["positive"](visible) and first<=visible<=last+.5) if row["text"].strip()
              else visible is None,"bad first nonblank clock")
        return max(last,visible or 0)

    def validate(self,kept,trace,job,binary,previous,end):
        k = self.lib
        check(set(trace)==k["TRACE"],"invalid trace fields")
        k["fields"](trace,"trace",index=job["index"],previous_sha256=previous,preflight_swapouts=0,
                    checkpoint_sha256=k["assets"]["checkpoint_sha256"])
        prompt = k["parse"](self.data[job["n"],job["name"]][0])
        row,_ = inflate(k,self.tok,kept,prompt,trace["result_sha256"])
        duration = self.response(row,job)
        proc = k["classic"]["process"](trace,job["command"],binary,duration)
        check(proc["power"]=="AC Power" and proc["elapsed_s"]<=TTL,"power or elapsed guard")
        check(type(trace["spawn_ns"]) is int and trace["spawn_ns"]>end,"overlapping trials")
        check(type(trace["exit_poll"]) is bool and proc["samples"]>=2 and
              proc["missed_polls"]==proc["possible_exit_polls"]==int(trace["exit_poll"]),
              "unconfirmed footprint miss")
        stamps = [0]+[x["seconds"] for x in trace["samples"]]+trace["missed"]+[proc["elapsed_s"]]
        check(max(b-a for a,b in zip(stamps,stamps[1:]))<=MAX_GAP,"unobserved memory interval")
        if trace["exit_poll"]:
            check(proc["elapsed_s"]-trace["missed"][0]<.5,"late exit after missed poll")
        for sample in trace["samples"]:
            check(k["classic"]["estimate"](sample)==k["driver"]["estimate"](sample)["estimated_resident_bytes"],
                  "resident calculation drift")
        stop = trace["spawn_ns"]+round(trace["wall_s"]*1e9)
        return row,proc,stop

    def history(self,root,pin,plan,count):
        evidence = {"plan.json":pin}
        results = {}
        previous,end = pin,0
        for job in plan["jobs"][:count]:
            stem = f'{job["index"]:02}'
            marker,kept,trace = [stem+suffix for suffix in (".attempt.json",".result.json",".trace.json")]
            start = bounded(root/marker)
            check(start==encode(dict(plan=pin,index=job["index"],previous=previous)),"attempt marker drift")
            raw,t = bounded(root/kept),bounded(root/trace)
            binary = plan["registered_cli"][str(job["group"])]
            try:
                row,proc,end = self.validate(raw,self.lib["parse"](t),job,binary,previous,end)
            except (ValueError,TypeError,KeyError,IndexError,ArithmeticError) as exc:
                why = str(exc) if type(exc).__name__=="Invalid" else "invalid record"
                raise Invalid("trial "+stem+" failed "+why) from None
            previous = digest(t)
            evidence.update({marker:digest(start),kept:digest(raw),trace:previous})
            results[job["n"],job["name"],job["group"]] = row,proc
        check(set(evidence)=={p.name for p in root.iterdir()},"missing or extra files")
        return results,digest(encode(evidence)),previous

    def describe(self,key,result):
        k,tok = self.lib,self.tok
        n,name,g = key
        row,proc = result
        _,case,control,_ = self.data[n,name]
        ids = row["token_ids"]
        scored,observed,answer = k["evaluate"](tok,name,case,ids)
        end = scored["visible_ids"]
        full = tok.decode(ids,skip_special_tokens=False)
        others = {s:v for s,v in k["work"]["SECRETS"].items() if s!=case.get("session")}
        foreign = [s for s,v in others.items() if v in full or v in answer]
        changed = [i for i,(u,v) in enumerate(zip(control,ids,strict=True)) if u!=v]
        item = dict(scored,group=g,stop_id=ids[end] if end<64 else None,visible=bool(answer),
                    foreign_markers=foreign,allocated_bytes=row["kv_allocated_bytes"],
                    first_difference_from_archive=changed[0] if changed else None,
                    sampled_peak_gib=proc["sampled_peak_bytes"]/GIB,samples=proc["samples"],
                    exit_misses=proc["possible_exit_polls"],elapsed_s=proc["elapsed_s"],
                    ttft_s=row["ttft_s"],first_text_s=row["first_text_s"],decode_tps=row["decode_tps"])
        return item,observed,answer

    def replay(self,root,pin,partial=False,evidence=None):
        plan = self.registered(root,pin)
        count = len(list(root.glob("*.trace.json"))) if partial else 18
        check(0<count<=18,"missing measurements")
        out,stamp,_ = self.history(root,pin,plan,count)
        check(evidence is None or stamp==evidence,"evidence changed")
        pairs,issues = [],[]
        scores = {}
        for key,result in out.items():
            n,name,g = key
            scores[key] = self.describe(key,result)
            item = scores[key][0]
            failures = []
            if item["foreign_markers"]:
                failures.append("foreign_ticket")
            if item["sampled_peak_gib"]>=12:
                failures.append("sampled_at_or_above_12_gib")
            if g==64 and item["first_difference_from_archive"] is not None:
                failures.append("control_id_drift")
            if failures:
                issues.append(dict(n=n,name=name,group=g,failures=failures))
        for job in plan["jobs"][::2]:
            n,name = job["n"],job["name"]
            keys = [(n,name,g) for g in GROUPS]
            if all(key in scores for key in keys):
                pair = compare(n,name,[scores[key] for key in keys],[out[key][0]["token_ids"] for key in keys])
                pairs.append(pair)
                if pair["lost"] or pair["strict_loss"]:
                    issues.append(dict(n=n,name=name,group=32,failures=["quality_loss"]))
        report = summary(pin,stamp,count,pairs,issues,partial)
        report["pending_indices"] = list(range(count,18))
        if count%2:
            job = plan["jobs"][count-1]
            key = (job["n"],job["name"],job["group"])
            report["unpaired"] = dict(scores[key][0],n=key[0],name=key[1])
        return report


def compare(n,name,scores,streams):
    (a,left,u),(b,right,v) = scores
    diffs = [i for i,(x,y) in enumerate(zip(*streams,strict=True)) if x!=y]
    same = streams[0][:a["visible_ids"]]==streams[1][:b["visible_ids"]]
    change = ("identical" if not diffs else "stop_or_later" if same else
              "same_visible_answer" if u==v else "changed_visible_answer")
    return dict(n=n,name=name,control=a,candidate=b,
                gained=[k for k,x in a["fields"].items() if not x and b["fields"][k]],
                lost=[k for k,x in a["fields"].items() if x and not b["fields"][k]],
                changed_errors=[k for k,x in a["fields"].items() if not x and not b["fields"][k] and left[k]!=right[k]],
                strict_gain=not a["exact"] and b["exact"],strict_loss=a["exact"] and not b["exact"],
                first_changed_index=diffs[0] if diffs else None,different_ids=len(diffs),change=change)


def summary(pin,stamp,count,pairs,issues,partial):
    def totals(subset):
        return dict(prompts=len(subset),fields=sum(len(p["control"]["fields"]) for p in subset),
                    gained=sum(len(p["gained"]) for p in subset),lost=sum(len(p["lost"]) for p in subset),
                    strict_gains=sum(p["strict_gain"] for p in subset),strict_losses=sum(p["strict_loss"] for p in subset),
                    **{arm:dict(correct=sum(p[arm]["correct_positions"] for p in subset),
                                exact=sum(p[arm]["exact"] for p in subset),
                                max_sampled_gib=max((p[arm]["sampled_peak_gib"] for p in subset),default=None),
                                at_or_above_12_gib=sum(p[arm]["sampled_peak_gib"]>=12 for p in subset),
                                samples=sum(p[arm]["samples"] for p in subset),
                                confirmed_exit_misses=sum(p[arm]["exit_misses"] for p in subset),
                                elapsed_s=sum(p[arm]["elapsed_s"] for p in subset)) for arm in ("control","candidate")})
    long = [p for p in pairs if p["n"]==32704]
    total = totals(long)
    improved = total["gained"]>total["lost"] or total["strict_gains"]>total["strict_losses"]
    complete = count==18 and len(pairs)==9 and len(long)==8
    eligible = complete and not partial and improved and not issues
    return dict(plan_sha256=pin,evidence_sha256=stamp,processes=count,complete=complete,partial=partial,
                archive_long_control_ids_verified=64*sum(p["control"]["first_difference_from_archive"] is None for p in long),
                short=totals(pairs[:1]),long=total,stations=totals(long[:4]),project=totals(long[4:]),
                failures=issues,pairs=pairs,improved_long_totals=improved,eligible_for_unseen=eligible,
                release_qualified=False,scope="Seen inputs, including the previously held-out documents. "
                "A change to both prefill and decode arithmetic. Peak estimates are sampled. "
                "First text in forced mode can occur after a stop. Timing is diagnostic.")


def capture(study,cli,model,job,binary,previous,temp):
    k = study.lib
    reg,driver = k["reg"],k["driver"]
    path,raw = temp/job["command"][1],temp/"native.json"
    write(path,study.data[job["n"],job["name"]][0])
    command = [cli,"probe",path,*job["command"][2:]]
    env = {k:v for k,v in os.environ.items() if k in ("TMPDIR","HOME","LANG","PATH")}
    env.update(OSCILLA_MODEL_DIR=str(model.resolve()),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false",OS_CORE_QUEUE="1",OS_LOCAL_M5_QUEUE="1")
    def attest():
        # Reuse only the ten-file identity, not the old execution label.
        inspected = reg["inspect"](model,cli)
        check(inspected["binary_sha256"]==binary and
              inspected["checkpoint_sha256"]==k["assets"]["checkpoint_sha256"] and
              inspected["inputs_sha256"]==k["assets"]["inputs_sha256"],"binary or model drift")
        check(digest(path.read_bytes())==job["prompt_file_sha256"],"changed input")
    before = driver["system_swaps"]()
    attest()
    power,base = driver["power"](),driver["system_swaps"]()
    check(before==base and power=="AC Power","swap or power change in preflight")
    trace = dict(index=job["index"],command=job["command"],binary_sha256=binary,previous_sha256=previous,
                 checkpoint_sha256=k["assets"]["checkpoint_sha256"],preflight_swapouts=base-before,
                 power_start=power,attempted=0,samples=[],missed=[],exit_poll=False)
    with raw.open("xb") as output:
        start = time.monotonic()
        trace["spawn_ns"] = time.time_ns()
        with subprocess.Popen(command,env=env,stdout=output,stderr=subprocess.DEVNULL,stdin=subprocess.DEVNULL) as child:
            try:
                while child.poll() is None:
                    try:
                        child.wait(timeout=.75)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    check(time.monotonic()-start<TTL and driver["system_swaps"]()==base and
                          driver["power"]()==power,"timeout, swap or power change")
                    trace["attempted"] += 1
                    try:
                        sample = driver["observe"](child.pid,start)
                    except (subprocess.SubprocessError,OSError,ValueError,KeyError):
                        trace["missed"].append(round(time.monotonic()-start,6))
                        trace["exit_poll"] = k["observed_exit"](child,raw)
                        check(trace["exit_poll"],"failed process sample")
                        break
                    trace["samples"].append(sample)
                check(child.returncode==0,"nonzero CLI exit")
            except BaseException:
                if child.poll() is None:
                    child.kill()
                raise
        trace.update(elapsed_s=time.monotonic()-start,wall_s=(time.time_ns()-trace["spawn_ns"])/1e9)
    attest()
    data = bounded(raw)
    trace.update(power_end=driver["power"](),swapouts=driver["system_swaps"]()-base,
                 sampled_peak_bytes=max(map(k["classic"]["estimate"],trace["samples"]),default=0),
                 result_sha256=digest(data))
    row = k["parse"](data)
    study.response(row,job)
    return substitute(data,row,EMPTY),trace


def run(study,root,pin,paths,index,model):
    k = study.lib
    check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1","exclusive M5 queue required")
    check(k["driver"]["platform"]()==k["classic"]["HOST"] and shutil.disk_usage(root).free>10*GIB,
          "wrong host or insufficient storage")
    plan = study.registered(root,pin)
    pins,objects = builds(paths,k)
    check(plan["registered_cli"]=={str(g):pins[g] for g in GROUPS} and plan["objects"]==objects,"changed build")
    results,_,previous = study.history(root,pin,plan,index)
    for (n,name,g),(row,_) in results.items():
        check(g!=64 or row["token_ids"]==study.data[n,name][2],"earlier control drift")
    job = plan["jobs"][index]
    g = job["group"]
    write(root/f"{index:02}.attempt.json",encode(dict(plan=pin,index=index,previous=previous)))
    with tempfile.TemporaryDirectory(prefix="affine4-") as scratch:
        kept,trace = capture(study,paths[g],model,job,pins[g],previous,Path(scratch))
    write(root/f"{index:02}.result.json",kept)
    write(root/f"{index:02}.trace.json",encode(trace))
    trial = study.replay(root,pin,partial=True)
    failures = [f for f in trial["failures"] if f["n"]==job["n"] and f["name"]==job["name"]]
    check(not any("control_id_drift" in f["failures"] for f in failures),"control drift, see partial replay")
    print(json.dumps(dict(index=index,n=job["n"],case=job["name"],group=g,
                          sampled_peak_gib=trace["sampled_peak_bytes"]/GIB,failures=failures)))


def interrupted(*_):
    raise InterruptedError


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action",required=True)
    for action in ("init","run","replay"):
        p = modes.add_parser(action)
        p.add_argument("folder",type=Path)
        p.add_argument("--repo",type=Path,default=ROOT)
        if action!="run":
            p.add_argument("--tokenizer",type=Path,required=True)
        if action!="replay":
            p.add_argument("--g64",type=Path,required=True)
            p.add_argument("--g32",type=Path,required=True)
        if action!="init":
            p.add_argument("--pin",required=True)
        if action=="run":
            p.add_argument("--index",type=int,choices=range(18),required=True)
        if action=="replay":
            p.add_argument("--partial",action="store_true")
            p.add_argument("--evidence")
    a = parser.parse_args()
    os.umask(0o077)
    try:
        if a.action=="run":
            for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
                signal.signal(sig,interrupted)
            model = Path(os.environ["OSCILLA_MODEL_DIR"])
            a.tokenizer = model/"tokenizer.json"
        study = Study(a.repo,a.tokenizer)
        if a.action!="replay":
            paths = {64:a.g64.resolve(strict=True),32:a.g32.resolve(strict=True)}
        if a.action=="init":
            plan = study.plan(*builds(paths,study.lib))
            a.folder.mkdir(parents=True,mode=0o700)
            write(a.folder/"plan.json",encode(plan))
            print(digest(encode(plan)))
        elif a.action=="run":
            run(study,a.folder,a.pin,paths,a.index,model)
        else:
            print(json.dumps(study.replay(a.folder,a.pin,a.partial,a.evidence),allow_nan=False,indent=2))
    except Exception as exc:
        message = str(exc) if isinstance(exc,Invalid) else type(exc).__name__
        print(json.dumps(dict(failures=[message],complete=False,eligible_for_unseen=False,release_qualified=False)))
        raise SystemExit(1)
