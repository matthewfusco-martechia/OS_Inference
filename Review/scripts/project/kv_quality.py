"""Frozen stock Qwen3-14B cache precision diagnostic. One fresh process per trial.

Use init ROOT --cli CLI, run ROOT --cli CLI --pin PIN --index I for I=0..15,
then replay ROOT --pin PIN --tokenizer TOKENIZER [--evidence SHA256].
Only run executes inference. The caller owns the exclusive device lock.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import time


HERE = Path(__file__).resolve().parent
CLI = "7bde10beeacaffb3ce3ea487a7f522f91c68956d7ae2cb6efb7c2975631cec90"
STUDY = "13e1e401a9520c23b1ce6e5e7dad0d0c294b5fcd7fd323ed1739f17c853ddf15"
PROJECT = "87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7"
BASE = "6099e885e581666e051e445addebbda3c01918540efc32f1fe8fa16f95c20091"
DEPS = ("project/support project/quality project/workload project/verify project/campaign "
        "project/report project/chat project/registration context_capacity compare "
        "weight_residency resident_memory long_context").split()
N, LIMIT, TIMEOUT = 32704,64,360
NAMES = ("baseline","agent_a","agent_b","chat")
ORDER = ((4,16),(16,4),(16,4),(4,16))*2
ALLOCATED = {4:33792*46080,16:33792*163840}
GIB = 1<<30


def digest(data):
    return sha256(data).hexdigest()


def encode(data):
    return (json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def pins():
    table = {s+".py":digest((HERE.parent/(s+".py")).read_bytes()) for s in DEPS}
    if digest(encode(table)[:-1])!=BASE:
        raise ValueError("changed scorer, sampler or guard")
    return table


pins()
quality = runpy.run_path(str(HERE/"quality.py"))
reg = runpy.run_path(str(HERE/"registration.py"))
driver = runpy.run_path(str(HERE/"campaign.py"))
classic,work = reg["classic"],quality["WORK"]
verify = classic["verify"]
check,parse,fields,positive = (classic[k] for k in ("check","parse","fields","positive"))
assets = reg["registration"](CLI)


def cases():
    raw = quality["REGISTERED"].read_bytes()
    check(digest(raw)==STUDY,"changed station manifest")
    station = parse(raw)
    raw = work["FROZEN"].read_bytes()
    check(digest(raw)==PROJECT,"changed project manifest")
    project = parse(raw)
    check(station["profile"]==project["profile_sha256"]==work["prior"]["PROFILE"],"wrong model")
    result = {}
    for job in station["jobs"]:
        if job["arm"]=="original":
            result[job["split"]+"_"+job["document"]] = job
    check([j["index"] for j in result.values()]==[0,3,5,6],"unexpected original questions")
    for name in NAMES:
        case, = [r for r in project["cases"] if r["name"]==name and r["size"]==N]
        result[name] = case
    return result


def stimulus(case):
    return case["sha256"] if "path" in case else case["prompt_sha256"]


def prompts(tok):
    _,source,_ = quality["registered"](tok)
    project,files = work["generate"](tok)
    check(work["manifest_bytes"](project)==work["FROZEN"].read_bytes(),"project drift")
    inputs = {}
    for name,case in cases().items():
        raw = files[case["path"]] if name in NAMES else source[f'{case["index"]:02}.ids.json']
        check(digest(raw)==stimulus(case) and len(parse(raw))==N,"wrong stimulus "+name)
        inputs[name+".ids.json"] = raw
    check(len(set(inputs.values()))==8,"duplicated prompt")
    return inputs


def plan():
    jobs = []
    for (name,case),bits in zip(cases().items(),ORDER,strict=True):
        for b in bits:
            command = ["probe",name+".ids.json","--kv-bits",str(b),"--max-tokens",str(LIMIT)]
            jobs.append(dict(index=len(jobs),name=name,bits=b,command=command,
                             prompt_file_sha256=stimulus(case)))
    return dict(schema=1,device=classic["HOST"],power="AC Power",binary=CLI,
                runner=digest(Path(__file__).read_bytes()),scripts=pins(),station=STUDY,project=PROJECT,
                inputs=assets["inputs_sha256"],checkpoint=assets["checkpoint_sha256"],
                archived_answers=quality["ANCHORS"],length=N,forced_predictions=LIMIT,
                cache_paths={"4":"affine4 group 64, current BF16, quantized decode",
                             "16":"BF16 history and decode"},
                phase="quality only, fresh process, no reuse, warm files",jobs=jobs)


def register(root,cli,model):
    check(driver["file_hash"](cli)==CLI,"wrong stock CLI")
    inputs = prompts(work["tokenizer"](model/"tokenizer.json"))
    raw = encode(plan())
    root.mkdir(parents=True,mode=0o700)
    for d in ("inputs","records","private"):
        (root/d).mkdir(mode=0o700)
    for name,data in inputs.items():
        (root/"inputs"/name).write_bytes(data)
    (root/"records/plan.json").write_bytes(raw)
    return digest(raw)


def registered(folder,pin):
    raw = (folder/"plan.json").read_bytes()
    check(digest(raw)==pin and encode(plan())==raw,"wrong registration")
    return parse(raw)["jobs"]


def valid_ids(seq,count):
    return type(seq) is list and len(seq)==count and all(type(x) is int and 0<=x<151936 for x in seq)


def response(row,job,case):
    name,bits = job["name"],job["bits"]
    fields(row,name,engine="oscilla-cpp-metal",prefill="mlx",kv_bits=bits,kv_allocated_bytes=ALLOCATED[bits],
           dense_prefill=False,split_prefill=False,grouped_prefill=False,prefill_step=2048,
           reused_tokens=0,split_projections=0,overlapped_attention=0)
    check(set(row)==set(("engine prefill kv_bits kv_allocated_bytes dense_prefill split_prefill "
                         "grouped_prefill prefill_step reused_tokens split_projections overlapped_attention "
                         "token_ids prompt_ids text ttft_s first_text_s decode_tps "
                         "phys_footprint_peak_bytes resident_bytes").split()),"unexpected CLI fields")
    prompt,ids = row["prompt_ids"],row["token_ids"]
    check(valid_ids(prompt,N) and valid_ids(ids,LIMIT) and type(row["text"]) is str,"invalid ID stream")
    # The project file identities include a trailing newline. The original
    # station manifest hashes the compact integer array without one.
    identity = digest(work["encoded"](prompt)) if name in NAMES else quality["stamp"](prompt)
    check(identity==job["prompt_file_sha256"]==stimulus(case),"wrong echoed prompt")
    if case.get("split")=="archive" and bits==4:
        base = quality["anchor"](case["document"])
        check(ids==base["token_ids"] and identity==base["prompt_sha256"],"archived 4-bit control drift")
    first,visible,tps = row["ttft_s"],row["first_text_s"],row["decode_tps"]
    check(positive(first) and positive(tps) and (visible is None or positive(visible) and visible>=first),
          "invalid diagnostic clocks")
    for key in ("resident_bytes","phys_footprint_peak_bytes"):
        check(type(row[key]) is int and row[key]>0,"missing memory counter")
    return max(first+(LIMIT-1)/tps,visible or 0)


TRACE = set(("index command binary_sha256 result_sha256 previous_sha256 checkpoint_sha256 "
             "power_start power_end preflight_swapouts swapouts elapsed_s wall_s spawn_ns "
             "sampled_peak_bytes samples missed attempted exit_poll").split())


def validate(row,trace,job,case,raw,previous,last_ns):
    check(set(trace)==TRACE,"wrong trace schema")
    fields(trace,"capture",index=job["index"],result_sha256=digest(raw),previous_sha256=previous,
           preflight_swapouts=0,checkpoint_sha256=assets["checkpoint_sha256"])
    duration = response(row,job,case)
    process = classic["process"](trace,job["command"],CLI,duration)
    check(process["power"]=="AC Power" and process["elapsed_s"]<=TIMEOUT,"power or elapsed-time guard")
    check(type(trace["spawn_ns"]) is int and trace["spawn_ns"]>last_ns,"overlapping captures")
    check(type(trace["exit_poll"]) is bool and process["samples"]>=2 and
          process["missed_polls"]==process["possible_exit_polls"]==int(trace["exit_poll"]),
          "missing footprint coverage")
    check(job["bits"]==16 or process["sampled_below_12_gib"],"4-bit control exceeded the memory gate")
    return process,trace["spawn_ns"]+round(trace["wall_s"]*1e9)


def history(folder,jobs,pin):
    outputs = {}
    evidence = {"plan.json":pin}
    previous,finish = pin,0
    items = cases()
    for job in jobs:
        stem = f'{job["index"]:02}'
        names = [stem+suffix for suffix in (".result.json",".trace.json")]
        raw,data = [(folder/k).read_bytes() for k in names]
        row,trace = parse(raw),parse(data)
        name,bits = job["name"],job["bits"]
        proc,finish = validate(row,trace,job,items[name],raw,previous,finish)
        outputs[name,bits] = row,proc
        previous = digest(data)
        evidence.update({names[0]:digest(raw),names[1]:previous})
    check({f.name for f in folder.iterdir()}==set(evidence),"incomplete or extra trials")
    return outputs,evidence,previous


def observed_exit(child, path):
    """Only accept a failed sample while reaping an already written answer.

    footprint can fail after output is complete, just before poll() observes
    exit. Keep the missed poll, confirm successful exit within 250 ms and
    reject any change to the completed result. The inner replay separately
    enforces that the failed poll came after the last predicted token.
    """
    try:
        before = path.read_bytes()
        if not before or len(before) >= 4<<20:
            return False
        result = parse(before)
        if not valid_ids(result.get("token_ids"),LIMIT):
            return False
        return child.wait(timeout=.25)==0 and before==path.read_bytes()
    except (subprocess.TimeoutExpired,OSError,ValueError,AttributeError):
        return False


def capture(cli,model,path,raw,log,job,previous):
    cmd = [cli,"probe",path,*job["command"][2:]]
    env = {k:v for k,v in os.environ.items() if k in ("TMPDIR","HOME","LANG","PATH")}
    env.update(OSCILLA_MODEL_DIR=str(model),TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1")
    before = driver["system_swaps"]()
    check(driver["power"]()=="AC Power" and reg["inspect"](model,cli)==assets,"power or asset drift")
    check(digest(path.read_bytes())==job["prompt_file_sha256"],"changed private input")
    power,base = driver["power"](),driver["system_swaps"]()
    check(before==base and power=="AC Power","swap-out or power change in preflight")
    trace = dict(index=job["index"],command=job["command"],binary_sha256=CLI,
                 previous_sha256=previous,checkpoint_sha256=assets["checkpoint_sha256"],
                 preflight_swapouts=base-before,power_start=power,attempted=0,samples=[],missed=[],
                 exit_poll=False)
    with raw.open("xb") as stdout, log.open("xb") as stderr:
        trace["spawn_ns"] = time.time_ns()
        start = time.monotonic()
        with subprocess.Popen(cmd,stdout=stdout,stderr=stderr,stdin=subprocess.DEVNULL,env=env) as child:
            try:
                while child.poll() is None:
                    try:
                        child.wait(timeout=0.75)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    check(time.monotonic()-start<TIMEOUT and driver["system_swaps"]()==base and
                          driver["power"]()=="AC Power","swap-out, power or timeout")
                    trace["attempted"] += 1
                    try:
                        item = driver["observe"](child.pid,start)
                    except (subprocess.SubprocessError,OSError,ValueError,KeyError):
                        trace["missed"].append(round(time.monotonic()-start,6))
                        trace["exit_poll"] = observed_exit(child,raw)
                        check(trace["exit_poll"],"nonterminal footprint error")
                        break
                    check(classic["estimate"](item)==driver["estimate"](item)["estimated_resident_bytes"],
                          "resident estimate disagreement")
                    trace["samples"].append(item)
                check(child.returncode==0,"probe failed, retain the private attempt")
            except BaseException:
                if child.poll() is None:
                    child.terminate()
                raise
        trace.update(elapsed_s=time.monotonic()-start,wall_s=(time.time_ns()-trace["spawn_ns"])/1e9)
    check(reg["inspect"](model,cli)==assets,"changed checkpoint or binary")
    trace.update(power_end=driver["power"](),swapouts=driver["system_swaps"]()-base,
                 sampled_peak_bytes=max(map(classic["estimate"],trace["samples"]),default=0),
                 result_sha256=driver["file_hash"](raw))
    return trace


def run(root,pin,index,cli,model):
    check(os.environ.get("OS_CORE_QUEUE")==os.environ.get("OS_LOCAL_M5_QUEUE")=="1",
          "caller must hold the exclusive M5 queue")
    check(driver["platform"]()==classic["HOST"] and shutil.disk_usage(root).free>10*GIB,
          "wrong host or low storage")
    folder = root/"records"
    jobs = registered(folder,pin)
    check(type(index) is int and 0<=index<len(jobs),"invalid trial")
    _,_,previous = history(folder,jobs[:index],pin)
    job = jobs[index]
    stem = f"{index:02}"
    path = root/"inputs"/job["command"][1]
    trace = capture(cli,model,path,folder/(stem+".result.json"),root/"private"/(stem+".stderr"),
                    job,previous)
    with (folder/(stem+".trace.json")).open("xb") as f:
        f.write(encode(trace))
    history(folder,jobs[:index+1],pin)
    print(stem,job["name"],job["bits"],trace["result_sha256"],
          round(trace["sampled_peak_bytes"]/GIB,3),"sampled GiB",flush=True)


def evaluate(tok,name,case,ids):
    end = next((i for i,v in enumerate(ids) if v in verify["STOPS"]),len(ids))
    answer = tok.decode(ids[:end],skip_special_tokens=True).strip()
    extracted = re.findall(r"(?<!\d)\d{6}(?!\d)",answer)
    if name in NAMES:
        official = verify["score"](tok,ids,case)
        labels,expected = case["field_names"],case["expected"]
        exact,correct = official["exact"],official["correct"]
        detail = {k:official[k] for k in ("foreign_visible","foreign_anywhere","malformed_runs",
                                         "visible","limit_without_answer")}
    else:
        official = quality["prior"]["score"](tok,ids,case["seed"])
        detail = quality["diagnose"](tok,ids,case)
        labels,expected = case["request_order"],official["expected"]
        exact = official["exact_answer"]
        correct = {key:i<len(extracted) and extracted[i]==want
                   for i,(key,want) in enumerate(zip(labels,expected,strict=True))}
        check(sum(correct.values())==official["correct_positions"]==detail["correct_positions"] and
              answer==official["answer"] and end==official["answer_tokens"],"station scorer drift")
        detail["raw_slot_kind"] = {r["station"]:r["kind"] for r in detail.pop("slots")}
    observed = {key:extracted[i] if i<len(extracted) else None for i,key in enumerate(labels)}
    check(correct=={key:observed[key]==v for key,v in zip(labels,expected,strict=True)},
          "positional extraction mismatch")
    result = dict(exact=exact,fields=correct,correct_positions=sum(correct.values()),visible_ids=end,
                  reached_limit=end==LIMIT,extracted_count=len(extracted),diagnostics=detail,
                  predictions_sha256=quality["stamp"](ids))
    return result,observed,answer


def pair(tok,name,case,outputs):
    scored,observed,answers,streams = {},{},{},{}
    for bits in (4,16):
        row,proc = outputs[name,bits]
        streams[bits] = row["token_ids"]
        result,observed[bits],answers[bits] = evaluate(tok,name,case,streams[bits])
        scored[bits] = dict(result,allocated_bytes=row["kv_allocated_bytes"],
                            sampled_peak_gib=proc["sampled_peak_bytes"]/GIB,
                            samples=proc["samples"],possible_exit_polls=proc["possible_exit_polls"])
    a,b = scored[4],scored[16]
    fields = {}
    for label,left in a["fields"].items():
        right = b["fields"][label]
        fields[label] = ("correct_both" if left and right else "lost" if left else "gained" if right else
                         "same_error" if observed[4][label]==observed[16][label] else "changed_error")
    diff = [i for i,(u,v) in enumerate(zip(streams[4],streams[16],strict=True)) if u!=v]
    same_prefix = streams[4][:a["visible_ids"]]==streams[16][:b["visible_ids"]]
    change = ("identical_ids" if not diff else "only_stop_or_later" if same_prefix else
              "same_visible_answer" if answers[4]==answers[16] else "changed_visible_answer")
    return dict(name=name,split=case.get("split","project"),cache4=a,cache16=b,changes=fields,
                delta_correct=b["correct_positions"]-a["correct_positions"],
                delta_exact=int(b["exact"])-int(a["exact"]),prediction_change=change,
                different_ids=len(diff),first_changed_index=diff[0] if diff else None)


def summarize(pairs):
    out = dict(prompts=len(pairs),prediction_changes=dict(Counter(r["prediction_change"] for r in pairs)),
               transitions=dict(Counter(v for r in pairs for v in r["changes"].values())),
               fields=sum(len(r["changes"]) for r in pairs))
    for key in ("cache4","cache16"):
        data = [p[key] for p in pairs]
        out[key] = dict(correct=sum(r["correct_positions"] for r in data),
                        exact=sum(r["exact"] for r in data),reached_limit=sum(r["reached_limit"] for r in data),
                        max_sampled_gib=max(r["sampled_peak_gib"] for r in data),
                        at_or_above_12_gib=sum(r["sampled_peak_gib"]>=12 for r in data))
    return out


def replay(root,pin,tok,evidence=None):
    folder = root/"records"
    jobs = registered(folder,pin)
    outputs,files,_ = history(folder,jobs,pin)
    checksum = digest(encode(files))
    check(evidence is None or checksum==evidence,"changed raw measurements")
    pairs = [pair(tok,name,case,outputs) for name,case in cases().items()]
    groups = {g:summarize([p for p in pairs if p["split"]==g]) for g in ("archive","held_out","project")}
    groups["stations"] = summarize(pairs[:4])
    peaks = {}
    for bits in (4,16):
        summary = classic["memory"]([proc for (_,b),(_,proc) in outputs.items() if b==bits])
        peaks[str(bits)] = dict(summary,sampled_peak_gib=summary["sampled_peak_bytes"]/GIB)
    warnings = [{"case":p["name"],"arm":key} for p in pairs for key in ("cache4","cache16")
                if p[key]["diagnostics"].get("foreign_anywhere")]
    return dict(schema=1,registration=pin,evidence_sha256=checksum,files=files,
                trials=len(jobs),forced_ids=LIMIT*len(jobs),archive4_matched_ids=2*LIMIT,
                power="AC Power",swapouts=0,release_qualified=False,memory=peaks,
                foreign_ticket_warnings=warnings,by_workload=groups,pairs=pairs,
                scope="One fresh 32,704-ID trial per setting and prompt. Deltas are BF16 cache minus "
                      "affine4. The stock prompt and decode paths differ numerically. Changes cannot "
                      "identify which stage caused them. Project prompts share common text. "
                      "Footprint is sampled. The BF16 diagnostic may exceed 12 GiB.")


if __name__=="__main__":
    cmd = ArgumentParser(description=__doc__)
    modes = cmd.add_subparsers(dest="action",required=True)
    for action in ("init","run","replay"):
        p = modes.add_parser(action)
        p.add_argument("root",type=Path)
        if action!="replay":
            p.add_argument("--cli",type=Path,required=True)
        if action!="init":
            p.add_argument("--pin",required=True)
        if action=="run":
            p.add_argument("--index",type=int,choices=range(16),required=True)
        if action=="replay":
            p.add_argument("--tokenizer",type=Path,required=True)
            p.add_argument("--evidence")
    args = cmd.parse_args()
    os.umask(0o077)
    if args.action=="replay":
        report = replay(args.root,args.pin,work["tokenizer"](args.tokenizer),args.evidence)
        print(json.dumps(report,indent=2,allow_nan=False))
    else:
        model = Path(os.environ["OSCILLA_MODEL_DIR"])
        cli = args.cli.resolve(strict=True)
        if args.action=="init":
            print(register(args.root,cli,model))
        else:
            run(args.root.resolve(strict=True),args.pin,args.index,cli,model)
