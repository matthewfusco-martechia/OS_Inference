"""Natural K32 completion on the four Fast-02 questions. Only run starts a process."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import re
import runpy
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
BANK = HERE.parents[1]/"docs/prefill/project-cycle2/evidence"
STAGER = "c302d9d3e0325788802a7d76b22ea9bc44d1bb23da0100b0caba3f31940b332c"
TEMPLATE = "2430fef8c2908752fb31f5308b50d6f37d23823e0daa094b38dd11e64b65b2ef"
STAGE = "115813e4eefd4829a073c30db34febe17c40433e6b9897d27188c29d5ff04f7e"
NATURAL = "982250ea90c4c3ff7329905320a954191b60e6dd05353534aecd9e52b7912640"
FAST = "0a5942c3c928fbad2e3085bc9cfca87bd26ef87cfb5e7ac2d8728fa53b2c156d"
INDEX = {"fast-k32-02":"80c1c38600a6c07146e4125ee11d45cd8d02fafcfa0161baf6499b8231d014a1",
         "k32-02":"94a76b8a8bdac96859684776123919b6c6cae624873c6fbfca2f17c38f1f606b"}
PIN = "e90de834c8b97a1cc9d4c2b7a9efad230cbd5ba051a7003fc7e47c562898df9d"
EVIDENCE = "5c61ea22c699bd512864cc1eb6cefb036294e05fe4b22f205fe4b9a249bc0cad"
SCREEN = "ed4ac870c7ed7b1753d124b7f8c05eb6dbac3fe9561593b44a933926e150421b"


def load(path, pin):
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("unregistered dependency")
    return runpy.run_path(str(path))


S = load(HERE/"stage.py", STAGER)
S["read"](S["MAIN"], TEMPLATE)
F = load(HERE.parent/"ProjectFastK32Check/fast.py", FAST)
N = load(HERE.parent/"ProjectNaturalState/study.py", NATURAL)
check, same, enc, parse, digest, bounded, put, C, T, A, R = (N[k] for k in
    ("check","same","enc","parse","digest","bounded","put","C","T","A","R"))
c, lib, kv = F["c"], F["lib"], F["kv"]
bind, W, positive = C["bind"], C["W"], C["positive"]
CASES, ARMS = c["CASES"], c["ARMS"]
COUNTS = dict(zip(CASES, (28,28,49,56)))
ORDER = [(name,arm) for name,arm,_ in F["ORDER"]]
JOBS = [f"{name}-{arm}-{i//8+1}" for i,(name,arm) in enumerate(ORDER)]
COMMAND = ["probe","prompt.ids.json","--kv-bits","4","--max-tokens","64","--stop-at-eos"]
NROWS, PITCH, WIDTH = 32704, 33792, 48640


class Parent(SimpleNamespace):
    """Expose the two evidence link keys expected by NaturalState.review."""
    def __getitem__(self,key):
        return {"pin":self.pin,"evidence":self.evidence}[key]


def published(bank):
    """Validate both inventories before reading the four allowed question anchors."""
    data = {}
    for name, h in INDEX.items():
        root = Path(bank)/name
        ix = parse(bounded(root/"index.json",h))
        meta = ix["study"]
        folder = root/"data"
        check(folder.resolve()==folder.absolute() and not meta["stopped"] and
              set(ix["files"])=={p.name for p in folder.iterdir()},"parent inventory")
        for filename, checksum in ix["files"].items():
            bounded(folder/filename,checksum)
        check(digest(enc(ix["files"]))==meta["evidence"] and
              ix["files"]["plan.json"]==meta["pin"],"parent receipt")
        report = parse(bounded(root/"verified.json",ix["report_sha256"]))
        bounded(root/"summary.json",ix["summary_sha256"])
        data[name] = (folder,meta,report)
    folder,meta,report = data["fast-k32-02"]
    old,prior,_ = data["k32-02"]
    check((meta["pin"],meta["evidence"],prior["pin"],prior["evidence"])==
          (PIN,EVIDENCE,c["PIN"],SCREEN),"wrong prior study")
    plan = parse(bounded(folder/"plan.json",PIN))
    check(report["complete"] and not report["failures"] and report["faster_screen"] and
          report["matched_ids"]==1024 and report["matched_active_pairs"]==4 and
          len(plan["jobs"])==16 and plan["stage"]==S["BASE"] and plan["checkpoint"]==kv["CHECKPOINT"],
          "Fast-02 eligibility")
    anchors = {}
    for i,(name,arm) in enumerate(ORDER):
        j = plan["jobs"][i]
        prompt = c["PROMPTS"][f"{NROWS}/{name}"]
        check((j["index"],j["name"],j["arm"],j["audit"],j["prompt_file_sha256"])==
              (i,name,arm,i<8,prompt),"parent case")
        stream = parse(bounded(folder/f"{i:02}.result.json"))["token_ids"]
        reference = parse(bounded(old/f'{j["prior"]["index"]:02}.result.json'))["token_ids"]
        natural = C["natural"](stream)
        grade = j["prior"]["score"]
        check(stream==reference and len(stream)==64 and len(natural)==COUNTS[name] and
              natural[-1]==grade["stop_id"]==151645 and c["stamp"](natural)==grade["through_stop_sha256"]
              and grade["strict"]==(name!="archive_logbook"),"parent through-stop anchor")
        trace = parse(bounded(folder/f"{i:02}.trace.json"))
        proof = trace["route"]["active_kv"]
        c["sidecar"](trace["route"],j)
        anchor = dict(ids=natural,score=grade,prompt=prompt)
        if proof:
            anchor["prefix"] = proof["prefill"]["sha256"]
        previous = anchors.setdefault(name,anchor)
        same(anchor,{k:previous[k] for k in anchor},"parent paired controls")
    check(sum(v["score"]["correct"] for v in anchors.values())==23,"prior score")
    return Parent(pin=PIN,evidence=EVIDENCE,plan=plan,report=report,anchors=anchors,
                  folder=folder,old=old)


def history(tokenizer,bank=BANK):
    import tokenizers
    check(tokenizers.__version__=="0.22.2","tokenizer version")
    parent = published(bank)
    pilot = F["Study"](Path(tokenizer),(parent.old,c["PIN"],SCREEN))
    same(pilot.replay(parent.folder,PIN,evidence=EVIDENCE),parent.report,"prior replay")
    parent.tok = pilot.tok
    parent.cases = {k:pilot.data[NROWS,k][1] for k in CASES}
    parent.inputs = {k:pilot.data[NROWS,k][0] for k in CASES}
    return parent


def inventory(slot, parent):
    check(slot.is_absolute() and slot.resolve()==slot,"stage location")
    manifest = parse(bounded(slot/"stage.json",STAGE))
    check(manifest["generator"]=={"stage.py":STAGER,"Completion.swift.in":TEMPLATE}
          and manifest["fast_stage"]==S["BASE"] and manifest["prompts"]==c["PROMPTS"]
          and manifest["model"]==parent.plan["inputs"],"stage metadata")
    for rel,pin in manifest["output"].items():
        S["read"](slot/rel,pin)
    check(bounded(slot/"build-inputs.json")==enc(dict(stage=STAGE,objects=parent.plan["objects"])),
          "different Release objects")
    cli = slot/"oscilla"
    check(cli.is_file() and not cli.is_symlink() and os.access(cli,os.X_OK),"executable")
    return dict(stage=STAGE,binary=lib["driver"]["file_hash"](cli),
                build_inputs=digest(bounded(slot/"build-inputs.json")))


def registration(build,parent):
    binary = build["binary"]
    check(kv["stamp"](binary) and binary not in (parent.plan["binary"],parent.plan["screen"]["executable"]),
          "expected new executable")
    same(build,dict(stage=STAGE,binary=binary,build_inputs=digest(enc(
        dict(stage=STAGE,objects=parent.plan["objects"])))),"build identity")
    jobs = []
    for i,(name,arm) in enumerate(ORDER):
        a = parent.anchors[name]
        jobs.append(dict(index=i,n=NROWS,archive=JOBS[i],repeat=1+i//8,document=name,
                         arm=arm,route=arm,binary=binary,prompt=a["prompt"],prompt_sha256=a["prompt"],
                         seed=parent.cases[name].get("seed"),prefix_anchor=a["prefix"],active_anchor=None,
                         count=len(a["ids"]),stop=a["ids"][-1],tokens_sha256=a["score"]["through_stop_sha256"],
                         prior_correct=a["score"]["correct"],prior_strict=a["score"]["strict"],
                         settings=dict(OS_FAST_K32=arm,OS_FAST_K32_AUDIT="1",OS_K32_COMPLETION="1")))
    return dict(schema=1,study="fast-k32-natural-v1",build=build,jobs=jobs,command=COMMAND,
                parent=dict(fast=PIN,evidence=EVIDENCE,prior=c["PIN"],prior_evidence=SCREEN,indices=INDEX),
                sources=dict(stager=STAGER,template=TEMPLATE,fast=FAST,natural=NATURAL,
                             study=digest(bounded(HERE/"study.py"))),
                host=parent.plan["host"],checkpoint=parent.plan["checkpoint"],inputs=parent.plan["inputs"],
                tokenizers="0.22.2",limit=64,stops=list(W["STOPS"]),reuse=0,queue_depth=2,
                pitch=PITCH,row_bytes=WIDTH,peak_exclusive=N["LIMIT"],power="AC Power",swapouts=0,
                max_ns=C["TTL"],poll_ns=R["POLL"],gap_ns=R["GAP"],late_poll_ns=250000000,
                cpu_min=65,gpu_max=15,max_load_checks=3,wall_skew_ns=100000000,min_live_samples=2,
                release=False,ranking_eligible=False,timing_eligible=False)


def contract(j,policy):
    check(policy=="natural" and (j["document"],j["arm"])==ORDER[j["index"]] and
          j["prompt_sha256"]==c["PROMPTS"][f'{NROWS}/{j["document"]}'],"wire identity")
    return dict(schema=1,policy=policy,limit=64,archive=PIN,index=j["index"],route=j["route"],
                n=NROWS,arm=j["arm"],prompt_sha256=j["prompt_sha256"],binary=j["binary"],timeout_ns=C["TTL"])


def grade(tok,case,name,ids):
    # The station diagnostic assumes 64 IDs. Call its actual original scorer
    # directly so no padding or generated suffix can enter this evaluation.
    stopped = ids[-1] in W["STOPS"]
    body = ids[:-1] if stopped else ids
    text = tok.decode(body,skip_special_tokens=True).strip()
    if name.startswith("agent_"):
        original = lib["verify"]["score"](tok,ids,case)
        labels,want = case["field_names"],case["expected"]
        strict,correct = original["exact"],original["correct"]
    else:
        original = lib["quality"]["prior"]["score"](tok,ids,case["seed"])
        labels,want = case["request_order"],original["expected"]
        strict,correct = original["exact_answer"],None
        check(text==original["answer"] and original["answer_tokens"]==len(body),"station stop")
    words = re.findall(r"(?<!\d)\d{6}(?!\d)",text)
    flags = {label:words[i:i+1]==[v] for i,(label,v) in enumerate(zip(labels,want,strict=True))}
    check((flags==correct if correct is not None else sum(flags.values())==original["correct_positions"])
          and (text.split()==want)==strict,"original score")
    full = tok.decode(ids,skip_special_tokens=False)
    leak = any(v in full or v in text
               for k,v in lib["work"]["SECRETS"].items() if k!=case.get("session"))
    return dict(fields=flags,correct_positions=sum(flags.values()),exact_answer=strict,
                foreign_marker=leak,stop_id=ids[-1] if stopped else None)


class Renderer:
    def __init__(self,parent):
        self.parent = parent

    def __call__(self,ids):
        return self.parent.tok.decode(ids,skip_special_tokens=True)


def clock(record,j,decode,wire_sha=None):
    p = decode.parent
    name = j["document"]
    previous = p.anchors[name]
    ref = dict(token_ids=previous["ids"],exact_answer=previous["score"]["strict"],
               correct_positions=previous["score"]["correct"])
    observed = {}
    def score(_adapter,ids,seed):
        observed.update(grade(p.tok,p.cases[name],name,ids))
        return observed
    # Keep the original timestamp, prefix renderer, exact-order frame and
    # stop checks. Substitute only the study's registered question and scorer.
    transfer = dict(T,ENTRIES={j["archive"]:{"row":ref}},long=dict(T["long"],score=score))
    out = bind(C["replay"],T=transfer,contract=contract)(record,j,decode,wire_sha)
    if record["status"]=="ok":
        ids = [e[0] for e in record["events"]]
        if observed["foreign_marker"]:
            out["issues"].append("foreign_ticket")
        if observed["fields"]!=previous["score"]["fields"]:
            out["issues"].append("field_drift")
        if observed["stop_id"]!=j["stop"] or len(ids)!=j["count"]:
            out["issues"].append("stop_drift")
        first = next((i for i,(x,y) in enumerate(zip(ids,previous["ids"])) if x!=y),None)
        if first is None and len(ids)!=j["count"]:
            first = min(len(ids),j["count"])
        out.update(fields=observed["fields"],stop_id=observed["stop_id"],
                   tokens_sha256=record["tokens_sha256"],first_changed_index=first,
                   matched_ids=sum(x==y for x,y in zip(ids,previous["ids"])),
                   prepared_to_wire_drain_ns=record["host_drain_ns"]-record["go_ns"])
    return out


failed = bind(W["failed"],contract=contract)
observe = bind(W["observe"],contract=contract,replay=clock,failed=failed,TIMEOUT=C["TTL"])
capture = bind(C["collect"],replay=clock,observe=observe,failed=failed)


def mark(prompt,rows,planes):
    check(NROWS<=rows<=NROWS+63 and type(planes) is list and len(planes)==240 and
          all(map(kv["stamp"],planes)) and len(set(planes))==240,"logical planes")
    header = f'oscilla-kv-v1|{kv["CHECKPOINT"]}|{prompt}|{NROWS}|{rows}|40|8|4|32|64\nroot\n'
    return dict(active_tokens=rows,active_bytes=rows*WIDTH,planes=planes,
                sha256=digest((header+"\n".join(planes)+"\n").encode()))


def route(j,count,prefix,final):
    native = j["arm"]=="native"
    h = j["prompt"]
    extent = NROWS+count-1
    check((prefix==final)==(count==1) and (count==1 or set(prefix).isdisjoint(final)),"plane reuse")
    kvs = dict(schema=1,profile="k32",key=32,value=64,pitch=PITCH,
               checkpoint=kv["CHECKPOINT"],prompt_sha256=h,
               prompt_after=mark(h,NROWS,prefix),final=mark(h,extent,final))
    return dict(schema=1,arm=j["arm"],audit=True,prompt_sha256=h,n=NROWS,reused=0,limit=64,
                width=2044,chunks=16,pitch=PITCH,kg=32,vg=64,active=extent,appends=680,
                projections=3120*native,tails=195*native,histories=585*native,
                history_tails=39*native,fused=624*native,active_kv=kvs)


def state_check(e,j,r,health):
    a = e["state"]
    k = a["proof"]["active_kv"]
    count = len(r["events"])
    timing = {key:a[key] for key in ("setup_ns","ready_ns","turn_ns","drained_ns","audit_start_ns","audit_end_ns")}
    expect = dict(schema=1,proof=route(j,count,k["prompt_after"]["planes"],k["final"]["planes"]),
                  tokens_sha256=r["tokens_sha256"],count=count,allocated_bytes=PITCH*WIDTH,
                  first_ns=r["events"][0][1],last_ns=r["events"][-1][1],returned_ns=r["engine_drain_ns"],**timing)
    same(a,expect,"proof fields")
    check(e["side_order"]==sorted(a) and digest(S["PROBE"]+enc(a))==e["stderr_sha256"],"side receipt")
    memory=e["memory"]
    check(set(memory)=={"footprint","resident"} and all(map(positive,memory.values()))
          and digest(enc(memory))==e["stdout_sha256"],"memory receipt")
    check(all(map(positive,timing.values())) and
          a["setup_ns"]<=a["ready_ns"]<=a["turn_ns"] and a["ready_ns"]<=r["ready_ns"] and
          a["last_ns"]<=a["drained_ns"]<=a["returned_ns"]<=a["audit_start_ns"]<a["audit_end_ns"] and
          max(r["go_ns"],a["turn_ns"])+a["audit_end_ns"]<=health["launch_to_exit_seen_ns"],"clock chronology")
    return dict(active_sha256=k["final"]["sha256"],prompt_after_sha256=k["prompt_after"]["sha256"],
                active_rows=r["cache_rows"],active_bytes=k["final"]["active_bytes"],
                allocated_bytes=a["allocated_bytes"],engine_drained_ns=a["drained_ns"],
                last_to_native_drain_ns=a["drained_ns"]-a["last_ns"],
                audit_ns=a["audit_end_ns"]-a["audit_start_ns"],
                engine_setup_ns=a["setup_ns"],engine_ready_ns=a["ready_ns"],**memory)


validate = bind(N["validate"],C=dict(C,replay=clock),state_check=state_check)
marker = bind(N["marker"],JOBS=JOBS)
outer = bind(N["outer"],marker=marker)


def summary(rows):
    groups = {}
    for row in rows:
        good = row["verified"] and row["outcome"]=="correct_stop"
        row["credited"] = good
        for origin in ("launch","prepared"):
            raw = row.pop(origin+"_to_correct_ns",None)
            row[origin+"_to_credited_stop_ns"] = raw if good else None
        if row["verified"]:
            row["launch_to_submission_ns"]=row["go_ns"]
            row["prepared_to_exit_seen_ns"]=row["launch_to_exit_seen_ns"]-row["go_ns"]
            row["answer_to_wire_drain_ns"]=row["launch_to_wire_drain_ns"]-row["launch_to_answer_ns"]
            row["prepared_to_observer_done_ns"]=row["elapsed_ns"]-row["go_ns"]
    for arm in ARMS:
        panel = [r for r in rows if r["arm"]==arm]
        good = [r for r in panel if r["verified"]]
        strict = [r for r in panel if r["credited"]]
        outcomes = ("correct_stop","wrong_stop","capped_exact","capped_wrong","unknown")
        metrics = ("launch_to_submission_ns","launch_to_visible_ns","prepared_to_visible_ns","engine_ttft_ns",
                   "launch_to_stop_ns","prepared_to_stop_ns","engine_stop_ns","engine_drained_ns",
                   "launch_to_wire_drain_ns","prepared_to_wire_drain_ns","launch_to_exit_seen_ns",
                   "prepared_to_exit_seen_ns","elapsed_ns","supervision_ns")
        groups[arm] = dict(scheduled=8,verified=len(good),correct_stops=len(strict),
            observed={o:sum(r["outcome"]==o for r in panel) for o in outcomes},
            deferred=sum(r["status"]=="deferred" for r in panel),
            unverified_attempts=sum(not r["verified"] and r["status"]!="deferred" for r in panel),
            observed_processes=sum("elapsed_ns" in r for r in panel),
            observed_process_ns=sum(r.get("elapsed_ns",0) for r in panel) or None,
            measured_supervision_ns=sum(r.get("supervision_ns",0) for r in panel) or None,
            complete_totals_ns={k:sum(r[k] for r in panel) if len(good)==8 and
                                all(r.get(k) is not None for r in panel) else None for k in metrics},
            credited_stops_ns={x:[r[x+"_to_credited_stop_ns"] for r in strict] for x in ("launch","prepared")})
    return groups


_raw_review = bind(N["review"],registration=registration,marker=marker,validate=validate,summary=summary)


def review(root,pin,parent,decode=None):
    plan,files,doc = _raw_review(root,pin,parent,decode or Renderer(parent))
    doc["fast_pin"] = doc.pop("timed_pin")
    doc["fast_evidence"] = doc.pop("timed_evidence")
    rows=doc["rows"]
    doc["matched_ids"]=sum(r["matched_ids"] for r in rows if r["verified"])
    doc["expected_ids"]=4*sum(COUNTS.values())
    pairs=[]
    for i in range(0,len(rows),2):
        left,right=rows[i:i+2]
        pair = {r["arm"]:r for r in (left,right)}
        ref,native = (pair[k] for k in ARMS)
        valid = left["verified"] and right["verified"]
        strict = left["credited"] and right["credited"]
        diffs = {}
        for k in ("prepared_to_visible_ns","launch_to_visible_ns","engine_stop_ns","engine_drained_ns",
                  "prepared_to_wire_drain_ns","launch_to_wire_drain_ns","elapsed_ns",
                  "prepared_to_credited_stop_ns","launch_to_credited_stop_ns"):
            diffs[k]=native[k]-ref[k] if valid and native[k] is not None and ref[k] is not None else None
        pairs.append(dict(document=left["document"],repeat=left["repeat"],first=left["arm"],
                          verified=valid,correct_stops=strict,native_minus_reference_ns=diffs))
    doc.update(pairs=pairs,archived_correct_through_stop_requests=12,
               correct_stops=sum(r["credited"] for r in rows),
               strict_unique=sum(all(r["credited"] for r in rows if r["document"]==k) for k in CASES),
               scheduled_unique=4,
               matched_state_pairs=sum(p["verified"] for p in pairs),
               covered_questions=sum(all(r["verified"] for r in rows if r["document"]==k) for k in CASES),
               scope="Four seen prompts, two orders each. Socket delivery, audited state and exit are separate.")
    return plan,files,doc


copy_seal = bind(N["seal"],review=review)


def seal(root,pin,parent,out):
    report = review(root,pin,parent)[2]
    check(report["complete"] or report["failure"],"unstarted suffix without terminal failure")
    return copy_seal(root,pin,parent,Renderer(parent),out)


def replay(root,pin,evidence,tokenizer,bank=BANK):
    doc=review(Path(root).absolute(),pin,history(tokenizer,bank))[2]
    check(doc["evidence"]==evidence and (doc["complete"] or doc["failure"]),"seal")
    return doc


def verify_host(base,root,unused,slot,plan,model,j):
    cli = slot/"oscilla"
    lease=T["reg"]["inspect"](model,cli)
    same(lease,T["reg"]["registration"](j["binary"]),"checkpoint files and executable")
    check(lease["checkpoint_sha256"]==plan["checkpoint"] and lease["inputs_sha256"]==plan["inputs"],"assets")
    A["guard"](base,root)
    return cli


def attach(tmp,event,j):
    raw,stdout = bounded(tmp/"stderr"),bounded(tmp/"stdout")
    check(raw.startswith(S["PROBE"]),"state")
    a = parse(raw[len(S["PROBE"]):])
    memory = parse(stdout)
    check(raw==S["PROBE"]+enc(a) and stdout==enc(memory),"noncanonical output")
    event.update(memory=memory,state=a,side_order=list(a),stdout_sha256=digest(stdout),stderr_sha256=digest(raw))


def init(folder,slot,parent):
    check(folder.resolve()==folder and not folder.exists() and ".build" in folder.parts,"new private folder")
    base=T["guarded"](folder.parent)
    plan=registration(inventory(slot,parent),parent)
    model=Path(os.environ["OSCILLA_MODEL_DIR"]).resolve(strict=True)
    verify_host(base,folder.parent,None,slot,plan,model,plan["jobs"][0])
    for name,raw in parent.inputs.items():
        check(digest(raw)==parent.anchors[name]["prompt"],"prompt bytes")
    folder.mkdir(mode=0o700)
    put(folder/"plan.json",plan)
    return digest(enc(plan))


def launch(a,parent):
    def attest(base,root,_pb,slot,plan,model,j):
        same(inventory(slot,parent),plan["build"],"build drift")
        return verify_host(base,root,None,slot,plan,model,j)

    def stimulus(_tok,j):
        raw = parent.inputs[j["document"]]
        check(digest(raw)==j["prompt"] and lib["valid_ids"](parse(raw),NROWS),"prompt")
        return raw

    # Reuse the serialized supervisor. Preserve exact bytes for the two inputs
    # with a final LF and the two without one. Never encode an input twice.
    runner = bind(N["launch"],marker=marker,review=review,verify_host=attest,validate=validate,
                  decoder=lambda _: (parent.tok,Renderer(parent)),T=dict(T,stimulus=stimulus),
                  C=dict(C,collect=capture),attach=attach,COMMAND=COMMAND,
                  enc=lambda x:x if type(x) is bytes else enc(x))
    return runner(SimpleNamespace(**vars(a),pbench=None),parent)


def main():
    p=ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest="mode",required=True)
    for action in ("init","run","outer","status","seal","replay"):
        q=modes.add_parser(action)
        q.add_argument("folder",type=Path)
        if action!="init":
            q.add_argument("--pin",required=True)
        if action!="outer":
            q.add_argument("--bank",type=Path,default=BANK)
        if action in ("init","run"):
            q.add_argument("--slot",type=Path,required=True)
        elif action!="outer":
            q.add_argument("--tokenizer",type=Path,required=True)
        if action in ("run","outer"):
            q.add_argument("--index",type=int,choices=range(16),required=True)
        if action=="outer":
            q.add_argument("--code",type=int,required=True)
        if action=="seal":
            q.add_argument("--out",type=Path,required=True)
        if action=="replay":
            q.add_argument("--evidence",required=True)
    a=p.parse_args()
    if a.mode=="outer":
        outer(a.folder,a.pin,a.index,a.code)
        return 0
    if a.mode in ("init","run"):
        check(all(os.getenv(k)=="1" for k in T["GUARD"]),"supervised launch required")
        tokenizer=Path(os.environ["OSCILLA_MODEL_DIR"])/"tokenizer.json"
    else:
        tokenizer=a.tokenizer
    parent=history(tokenizer,a.bank)
    if a.mode=="init":
        print(init(a.folder,a.slot,parent))
        return 0
    if a.mode=="run":
        return launch(a,parent)
    if a.mode=="seal":
        doc=seal(a.folder,a.pin,parent,a.out)
    else:
        doc=review(a.folder,a.pin,parent)[2]
        if a.mode=="replay":
            check(doc["evidence"]==a.evidence and (doc["complete"] or doc["failure"]),"seal")
    print(enc(doc).decode(),end="")
    return int(doc["failure"] is not None or (a.mode!="status" and not doc["complete"]))


if __name__=="__main__":
    os.umask(0o077)
    raise SystemExit(main())
