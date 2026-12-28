"""One fresh list, eight single-station tails, and a reused list per seen document.

init and verify are CPU only. Run each index once under the shared queue.
Use --primary DIR for a second registration and replay of the fresh singletons.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import runpy
import signal
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]/"scripts/project/quality.py"
EVALUATOR = "977add8f4d11d9cbc11ccb34765c459913faecdb96752fd18adbcf690ee0f87e"
MANIFEST = "13e1e401a9520c23b1ce6e5e7dad0d0c294b5fcd7fd323ed1739f17c853ddf15"
WORDING = "55d43bbdc24b4a87d0fb5c65ab2aedc1e1d7073ae9f669f9bdab420123cf40b6"
CONTROLS = "ccf17da56a00f65c0c58dfab2f4ace7d71c7d69382f7d9ee7059ef8ff54c5a99"
CLI = "7bde10beeacaffb3ce3ea487a7f522f91c68956d7ae2cb6efb7c2975631cec90"
HOST = dict(device="Apple M5 Pro", os="27.2", ram=48 << 30)
OPTIONS = ["--kv-bits","4","--max-tokens","64"]
N, START, WIDTH, REUSE, LIMIT = 32704, 32656, 2044, 30660, 64
LEAD = ("\nUse the eight station records in this document to answer the following question. "
        "What is the six-digit code for Station")
ENDING = "Reply with only the six digits, without spaces or labels."
FRESH = ["Alder", "Hazel", "Pine", "Maple"]
REGIONS = ("beginning","middle","end")
STOPS = {151645:"im_end", 151643:"endoftext"}
STATIC = dict(engine="oscilla-cpp-metal", prefill="mlx", dense_prefill=False, split_prefill=False,
              prefill_step=2048, grouped_prefill=False, overlapped_attention=0, split_projections=0,
              kv_bits=4, kv_allocated_bytes=33792*46080)
MEASURED = {"token_ids","ttft_s","first_text_s","decode_tps","phys_footprint_peak_bytes","resident_bytes"}
TIMEOUT = 420


class Invalid(ValueError):
    pass


def check(ok, message):
    if not ok:
        raise Invalid(message)


def digest(raw):
    return sha256(raw).hexdigest()


def file_hash(path):
    h = sha256()
    with path.open("rb") as f:
        while part := f.read(4 << 20):
            h.update(part)
    return h.hexdigest()


def encode(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":")).encode()


def stamp(obj):
    return digest(encode(obj))


def write(path,obj):
    with path.open("xb") as f:
        f.write(encode(obj)+b"\n")


check(file_hash(STUDY)==EVALUATOR,"changed quality study")
Q = runpy.run_path(str(STUDY))
prior, parse = Q["prior"], Q["parse"]


def single(tok, station):
    def ids(s):
        return tok.encode(s,add_special_tokens=False).ids
    name = ids(" "+station)
    # Preserve each station's encoding from the record. Balance the blank line
    # with either one double newline token or two single newline tokens.
    gap = ids("\n\n") if station=="Alder" else ids("\n")*2
    tail = ids(LEAD)+name+ids("?")+gap+ids(ENDING+Q["END"])
    text = LEAD+" "+station+"?\n\n"+ENDING+Q["END"]
    check(len(name)+len(gap)==3 and len(tail)==N-START and not re.search(r"\d",text)
          and tok.decode(tail,skip_special_tokens=False)==text and tail[-9:]==ids(Q["END"]),
          "incorrect single-station question")
    return tail


def prepare(tok, wording=None):
    manifest, inputs, raw = Q["registered"](tok)
    check(digest(raw)==MANIFEST and file_hash(HERE/"controls.jsonl")==CONTROLS,"changed source")
    originals = [job for job in manifest["jobs"] if job["arm"]=="original"]
    controls = [parse(line) for line in (HERE/"controls.jsonl").read_bytes().splitlines()]
    if wording:
        check(file_hash(wording/"registration.json")==WORDING,"changed wording registration")
    jobs, packets = [], []
    for i,(job,control) in enumerate(zip(originals,controls,strict=True)):
        key = job["index"]
        check(key==control["index"]==[0,3,5,6][i] and len(control["ids"])==LIMIT,"wrong anchor")
        base = parse(inputs[f"{key:02}.ids.json"])
        if wording:
            result = (wording/f"{key:02}.result.json").read_bytes()
            check(digest(result)==control["output_sha256"] and parse(result)["token_ids"]==control["ids"]
                  and parse(result)["prompt_ids"]==base,"changed wording control")
        codes, order = prior["records_for_seed"](job["seed"])
        names = prior["NAMES"]
        targets = dict(zip(names,codes,strict=True))
        starts = dict(zip(names,job["record_starts"],strict=True))
        query = ("\nList the six-digit codes in this exact station order: "
                 +", ".join(names[j] for j in order)+Q["BASELINE"]+Q["END"])
        check(base[START:]==tok.encode(query,add_special_tokens=False).ids and len(base)==N
              and job["request_order"]==[names[j] for j in order] and stamp(base)==job["prompt_sha256"],
              "original question changed")
        for name, pos in starts.items():
            record = tok.encode(f"\n[Station {name}] code = {targets[name]}\n",add_special_tokens=False).ids
            check(pos+len(record)<=START and base[pos:pos+len(record)]==record,"moved station")
        prompts = {"list":base}
        for station in job["request_order"]:
            prompts[station] = base[:START]+single(tok,station)
        turns = []
        previous = []
        for name in [*prompts,"list"]:
            prompt = prompts[name]
            common = next((j for j,(a,b) in enumerate(zip(previous,prompt)) if a!=b),len(previous))
            reused = min(common,N-1)//WIDTH*WIDTH
            check(reused==(REUSE if turns else 0) and common<N,"invalid balanced reuse")
            turns.append(dict(name=name,prompt_sha256=stamp(prompt),common=common,reused=reused))
            previous = prompt
        check(len(set(t["prompt_sha256"] for t in turns))==9,"duplicate input")
        jobs.append(dict(index=i,original=key,split=job["split"],document=job["document"],
                         positions=starts,turns=turns,fresh_subset=FRESH[i]))
        packets.append(dict(prompts=prompts,job=job,control=control["ids"],targets=targets))
    check(len(jobs)==4,"missing document")
    plan = dict(schema=1,stage="questions",study=file_hash(Path(__file__)),host=HOST,binary=CLI,
                controls=CONTROLS,wording=WORDING,manifest=MANIFEST,evaluator=EVALUATOR,
                profile=manifest["profile"],command="probe",independent="--independent-ids",options=OPTIONS,
                length=N,width=WIDTH,question_start=START,generated=LIMIT,jobs=jobs,
                score="Exact stripped text before first im_end or endoftext. All 64 IDs checked for parity.")
    return plan,packets


def visible(tok,ids):
    end = next((i for i,t in enumerate(ids) if t in STOPS),len(ids))
    return tok.decode(ids[:end],skip_special_tokens=True).strip(),end,STOPS[ids[end]] if end<len(ids) else "limit"


def grade(tok,ids,name,targets,position):
    text,count,stop = visible(tok,ids)
    runs = re.findall("[0-9]+",text)
    value = runs[0] if len(runs)==1 else None
    other = next((k for k,v in targets.items() if value==v and k!=name),None)
    if not text:
        kind = "empty"
    elif len(runs)>1:
        kind = "multiple_runs"
    elif value==targets[name]:
        kind = "target"
    elif other:
        kind = "other_station"
    elif value and len(value)==6:
        kind = "unknown_code"
    elif stop=="limit" and value and text.endswith(value) and targets[name].startswith(value):
        kind = "unfinished_prefix"
    else:
        kind = "malformed"
    return dict(station=name,position=position,region=REGIONS[3*position//N],kind=kind,other_station=other,
                exact=text==targets[name],bare_code=bool(re.fullmatch("[0-9]{6}",text)),
                visible_ids=count,stop=stop)


def summarize(rows):
    return dict(questions=len(rows),exact=sum(x["exact"] for x in rows),
                bare_codes=sum(x["bare_code"] for x in rows),
                kinds=dict(Counter(x["kind"] for x in rows)),stops=dict(Counter(x["stop"] for x in rows)))


def positive(x):
    return type(x) in (int,float) and math.isfinite(x) and x>0


def responses(obj):
    root = obj.copy()
    children = root.pop("independent",[])
    check(type(children) is list and ("independent" not in obj or children),"invalid independent result")
    return [root,*children]


def compact(tok,raw,job,packet):
    """Verify echoed inputs and all forced text. Drop both before writing evidence."""
    output = parse(raw)
    result = []
    for row,turn in zip(responses(output),job["turns"],strict=True):
        ids = row["token_ids"]
        check(encode(row["prompt_ids"])==encode(packet["prompts"][turn["name"]])
              and row["text"]==tok.decode(ids),"prompt or forced text mismatch")
        result.append({k:v for k,v in row.items() if k not in ("prompt_ids","text")})
    return dict(normalized_sha256=stamp(output),rows=result)


def unpack(tok,record,job,packet):
    """Rebuild the normalized CLI object from compact records and frozen prompts."""
    full, duration = [], 0
    check(type(record["rows"]) is list,"missing rows")
    for row,turn in zip(record["rows"],job["turns"],strict=True):
        fixed = dict(STATIC,reused_tokens=turn["reused"])
        check(type(row) is dict and set(row)==set(fixed)|MEASURED
              and encode({k:row[k] for k in fixed})==encode(fixed),"engine, cache or reuse drift")
        ids = row["token_ids"]
        check(type(ids) is list and len(ids)==LIMIT and all(type(t) is int and 0<=t<151936 for t in ids),
              "expected all 64 IDs")
        text = tok.decode(ids)
        latency,first,tps = row["ttft_s"],row["first_text_s"],row["decode_tps"]
        check(positive(latency) and positive(tps) and
              all(type(row[k]) is int and 0<row[k]<=HOST["ram"] for k in ("phys_footprint_peak_bytes","resident_bytes")),
              "invalid measurement")
        last = latency+(LIMIT-1)/tps
        check((positive(first) and latency<=first<=last+.5) if text.strip() else first is None,
              "invalid first text clock")
        duration += last
        full.append(dict(row,text=text,prompt_ids=packet["prompts"][turn["name"]]))
    obj = dict(full[0],independent=full[1:]) if len(full)>1 else full[0]
    check(stamp(obj)==record["normalized_sha256"] and duration<=record["elapsed_s"]+.001,
          "normalized output or elapsed time mismatch")
    return [row["token_ids"] for row in full]


def report(tok,plan,packets,outputs):
    docs,fields = [], []
    for job,packet,answers in zip(plan["jobs"],packets,outputs,strict=True):
        singles = []
        prior_score = None
        if plan["stage"]=="questions":
            check(answers[0]==packet["control"]==answers[-1],"fresh, reused or prior list IDs disagree")
            prior_score = Q["diagnose"](tok,answers[0],packet["job"])
            check(prior_score["correct_positions"]==[0,4,8,8][job["index"]],"legacy score drift")
            original = {s["station"]:s["kind"] for s in prior_score["slots"]}
        else:
            check(answers==[packet["expected"]],"fresh and reused single IDs disagree")
        for turn,ids in zip(job["turns"],answers,strict=True):
            name = turn["name"]
            if name!="list":
                result = grade(tok,ids,name,packet["targets"],job["positions"][name])
                result["split"] = job["split"]
                if prior_score:
                    result["prior_digit_run"] = original[name]
                singles.append(result)
                fields.append(result)
        docs.append(dict(index=job["index"],document=job["document"],split=job["split"],
                         list_positions=prior_score["correct_positions"] if prior_score else None,
                         list_exact=prior_score["exact_answer"] if prior_score else None,singles=singles))
    return dict(stage=plan["stage"],documents=docs,total=summarize(fields),
                by_region={z:summarize([x for x in fields if x["region"]==z]) for z in REGIONS},
                by_prior_split={z:summarize([x for x in fields if x["split"]==z]) for z in ("archive","held_out")},
                checked_ids=({"fresh_list_vs_wording":4*LIMIT,"reused_list_vs_fresh":4*LIMIT}
                             if plan["stage"]=="questions" else {"fresh_single_vs_reused":4*LIMIT}),
                release_qualified=False,
                scope="Previously evaluated documents. An easier single-code task changes retrieval and output demand. "
                      "No evidence of an engine or general quality improvement.")


def plan_hash(plan):
    return digest(encode(plan)+b"\n")


def verify(root,pin,plan,packets,tok,count=4):
    check(plan_hash(plan)==pin,"incorrect registration pin")
    expected = {"plan.json"} | {f"{i:02}.{part}.json" for i in range(count) for part in ("attempt","result")}
    check({p.name for p in root.iterdir()}==expected and all(p.is_file() and not p.is_symlink() for p in root.iterdir()),
          "unexpected or missing records")
    check((root/"plan.json").read_bytes()==encode(plan)+b"\n","plan changed")
    hashes = {p.name:file_hash(p) for p in root.iterdir()}
    outputs,end = [],plan.get("primary_end",0)
    for i in range(count):
        job,packet = plan["jobs"][i],packets[i]
        attempt = dict(index=i,plan=pin)
        check((root/f"{i:02}.attempt.json").read_bytes()==encode(attempt)+b"\n","missing run marker")
        record = parse((root/f"{i:02}.result.json").read_bytes())
        fixed = dict(attempt,host=HOST,binary=CLI,profile=stamp(plan["profile"]),power_start="AC Power",
                     power_end="AC Power",swapouts=0)
        check(set(record)==set(fixed)|{"started","ended","elapsed_s","rows","normalized_sha256"}
              and encode({k:record[k] for k in fixed})==encode(fixed),"wrong provenance")
        start,stop,duration = record["started"],record["ended"],record["elapsed_s"]
        check(all(map(positive,(start,stop,duration))) and end<=start<stop and duration<=TIMEOUT
              and abs(stop-start-duration)<.5,"overlap or clock drift")
        end = stop
        answers = unpack(tok,record,job,packet)
        if plan["stage"]=="questions":
            check(answers[0]==packet["control"]==answers[-1],"original output drift")
        else:
            check(answers==[packet["expected"]],"fresh singleton mismatch")
        outputs.append(answers)
    return outputs,stamp(hashes),end


def specification(tok,primary=None,wording=None):
    plan,packets = prepare(tok,wording)
    if primary is not None:
        pin = plan_hash(plan)
        answers,evidence,end = verify(primary,pin,plan,packets,tok)
        plan.update(stage="fresh",primary_pin=pin,primary_evidence=evidence,primary_end=end)
        for job,packet,batch in zip(plan["jobs"],packets,answers,strict=True):
            index = next(j for j,t in enumerate(job["turns"]) if t["name"]==job["fresh_subset"])
            packet["expected"] = batch[index]
            job["turns"] = [dict(job["turns"][index],common=0,reused=0)]
            job["expected_sha256"] = stamp(batch[index])
    return plan,packets


def system(*args):
    return subprocess.check_output(args,text=True,stderr=subprocess.DEVNULL,timeout=6).strip()


def host():
    return dict(device=system("/usr/sbin/sysctl","-n","machdep.cpu.brand_string"),
                os=system("/usr/bin/sw_vers","-productVersion"),ram=int(system("/usr/sbin/sysctl","-n","hw.memsize")))


def power():
    return system("/usr/bin/pmset","-g","batt").splitlines()[0].split("'")[1]


def swaps():
    return int(re.search(r"^Swapouts:\s+(\d+)",system("/usr/bin/vm_stat"),re.M)[1])


def execute(command,model):
    env = {k:v for k,v in os.environ.items() if k in ("TMPDIR","HOME","LANG","PATH")}
    env.update(HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",OSCILLA_MODEL_DIR=str(model.resolve()))
    source,initial = power(),swaps()
    check(source=="AC Power","AC power required")
    start,wall = time.monotonic(),time.time()
    with subprocess.Popen(command,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as child:
        try:
            while True:
                try:
                    raw,_ = child.communicate(timeout=2)
                    break
                except subprocess.TimeoutExpired:
                    check(time.monotonic()-start<TIMEOUT and swaps()==initial and power()==source,
                          "timeout, swap or power change")
            check(child.returncode==0,"stock probe failed")
        except BaseException:
            if child.poll() is None:
                child.kill()
            raise
    clocks = dict(started=wall,ended=time.time(),elapsed_s=time.monotonic()-start,
                  power_start=source,power_end=power(),swapouts=swaps()-initial)
    return raw,clocks


def run(root,pin,plan,packets,tok,index,cli,model):
    check(os.getenv("OS_CORE_QUEUE")=="1" and host()==HOST,"host or queue mismatch")
    verify(root,pin,plan,packets,tok,index)
    def identity():
        check(file_hash(cli)==CLI and all(file_hash(model/f)==v for f,v in plan["profile"].items()),
              "wrong stock CLI or profile")
    job,packet = plan["jobs"][index],packets[index]
    identity()
    attempt = dict(index=index,plan=pin)
    with tempfile.TemporaryDirectory(prefix="recall-") as temp:
        paths = []
        for i,turn in enumerate(job["turns"]):
            path = Path(temp)/f"{i:02}.ids.json"
            path.write_bytes(encode(packet["prompts"][turn["name"]]))
            check(file_hash(path)==turn["prompt_sha256"],"changed question")
            paths.append(path)
        command = [cli,"probe",paths[0]]
        for path in paths[1:]:
            command.extend(["--independent-ids",path])
        write(root/f"{index:02}.attempt.json",attempt)
        raw,clocks = execute(command+OPTIONS,model)
    identity()
    saved = dict(attempt,host=HOST,binary=CLI,profile=stamp(plan["profile"]),**clocks,
                 **compact(tok,raw,job,packet))
    unpack(tok,saved,job,packet)
    write(root/f"{index:02}.result.json",saved)
    verify(root,pin,plan,packets,tok,index+1)


def interrupt(*_):
    raise InterruptedError


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action",required=True)
    for action in ("init","run","verify"):
        p = modes.add_parser(action)
        p.add_argument("folder",type=Path)
        p.add_argument("--primary",type=Path)
        if action!="run":
            p.add_argument("--tokenizer",type=Path,required=True)
        if action!="init":
            p.add_argument("--pin",required=True)
        if action=="init":
            p.add_argument("--wording",type=Path,help="Also check the four original wording results directly")
        elif action=="run":
            p.add_argument("--cli",type=Path,required=True)
            p.add_argument("--index",type=int,choices=range(4),required=True)
        else:
            p.add_argument("--evidence")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.action=="run":
            for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
                signal.signal(sig,interrupt)
            model = Path(os.environ["OSCILLA_MODEL_DIR"])
            args.tokenizer = model/"tokenizer.json"
        tok = Q["WORK"]["tokenizer"](args.tokenizer)
        spec,packets = specification(tok,args.primary,getattr(args,"wording",None))
        if args.action=="init":
            args.folder.mkdir(mode=0o700,parents=True)
            write(args.folder/"plan.json",spec)
            print(plan_hash(spec))
        elif args.action=="run":
            run(args.folder,args.pin,spec,packets,tok,args.index,args.cli.resolve(),model)
            print(f"Verified document {args.index}")
        else:
            outputs,evidence,_ = verify(args.folder,args.pin,spec,packets,tok)
            check(args.evidence is None or args.evidence==evidence,"changed evidence")
            print(json.dumps(dict(plan_sha256=args.pin,evidence_sha256=evidence,
                                  **report(tok,spec,packets,outputs)),allow_nan=False,indent=2))
    except Invalid as exc:
        raise SystemExit("Recall check failed. "+str(exc)) from None
    except Exception as exc:
        raise SystemExit("Recall check failed ("+type(exc).__name__+")") from None
