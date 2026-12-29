"""Trace two public 32K agent questions from standalone scores to scheduled turns."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2] / "docs/prefill"
MANIFEST = "87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7"
CHECKPOINT = "19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754"
PRECISION = "c42d28bb515c3b24995ce5cf095d31ae28544217207849998173121ad1c612d3"
STOP = "41e85944222160fef70e29c940d65596759521cbbba3ba1c8aa9b7150dc7bba1"
CLASSIC = {
    "v6-32704":"b5ece2e7c7b09cb89146da8517a2d194959752752d753cd3bb0aa4051096d116",
    "v7-32704":"0996e644fbb5389b5ee724c99b9a9a618d8a821ec1286c39db79dd93b3491d68",
    "v9-32704":"e9497c936a222cb98b11a72adfd108b824e470a6bf90450c0724d849d7cef4d3"}
INDEX = {
    "k32-02":"94a76b8a8bdac96859684776123919b6c6cae624873c6fbfca2f17c38f1f606b",
    "fast-k32-01":"ba4605eafcdd752e6eeb938ce1d0b994b1e371f7e2e201a6438ffb97fbeb67b4",
    "c-smoke-32704-01":"0cae81aa6162869a3478fff980ad5a325dc470c0fc80a8b48adc1f2b714762cf",
    "i-pilot-32704-01":"0fece76fec169deabdf1dd458b5e526c9703d140488893b019a9954bb679aebe",
    "h-edge-32704-01":"9f54ae51e8928f5c7a8340f7eea5ffc78d621ca595dbf57fb936ffe419fb7035",
    "b-screen-32704-01":"dbf284c67fa3a62b5e9d14cb43a40db6d7db5fa0f30de178ed1cf59bfd23159f",
    "b-audit-32704-01":"d7b0f294904ed305a5d1079f1579bde764de7dc20bd69538373153c9829abd80"}
N, HIT = 32704, 30660
AB = ("agent_a","agent_b")
STOPS = [151643,151645]
K32 = {"key":32,"value":64}


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def compact(v):
    return json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False)


def fields(obj,**expected):
    for k,v in expected.items():
        check(k in obj and compact(obj[k])==compact(v),"mismatch "+k)


def read(path,pin,lines=False):
    raw = path.read_bytes()
    check(not path.is_symlink() and sha256(raw).hexdigest()==pin,"unregistered "+path.name)
    return [json.loads(x) for x in raw.splitlines()] if lines else json.loads(raw)


def package(root,name):
    d = root/name
    idx = read(d/"index.json",INDEX[name])
    def load(k):
        return read(d/"data"/k,idx["files"][k])
    fields(idx["study"],pin=idx["files"]["plan.json"],stopped=(name=="fast-k32-01"))
    return load("plan.json"),load,idx


def through(ids):
    check(type(ids) is list and len(ids)==64 and
          all(type(i) is int and 0<=i<151936 for i in ids),"forced inventory")
    end = next((i for i,x in enumerate(ids) if x in STOPS),None)
    check(end is not None and 0<end<63,"expected a visible answer and post-stop IDs")
    return ids[:end+1]


def grade(ids,case,report):
    # These particular visible streams use only the ten digit IDs and space.
    prefix = through(ids)
    check(all(i==220 or 15<=i<=24 for i in prefix[:-1]),"unexpected visible vocabulary")
    text = "".join(" " if i==220 else str(i-15) for i in prefix[:-1])
    runs = re.findall(r"(?<!\d)\d{6}(?!\d)",text)
    expected = dict(zip(case["field_names"],case["expected"],strict=True))
    correct = {k:i<len(runs) and runs[i]==v for i,(k,v) in enumerate(expected.items())}
    exact = text.split()==case["expected"]
    key = sha256(compact(ids).encode()).hexdigest()
    fields(report,fields=correct,exact=exact,correct_positions=sum(correct.values()),
           predictions_sha256=key,visible_ids=len(prefix)-1)
    return dict(answer=text,stop_inclusive=len(prefix),positions=sum(correct.values()),
                exact=exact,anywhere=[k for k,v in expected.items() if v in runs],ids_sha256=key)


def difference(x,y):
    return next((i for i,(a,b) in enumerate(zip(x,y,strict=True)) if a!=b),None)


def question(root,name,case,inputs):
    old,new = root/"project-cycle/evidence",root/"project-cycle2/evidence"
    precision = old/"precision"
    meta = read(precision/"study.json",PRECISION)
    pp = read(precision/"records/plan.json",meta["pins"]["plan"])
    pv = read(precision/"verified.json",meta["review_sha256"])
    kp,get,index = package(new,"k32-02")
    kv = read(new/"k32-02/verified.json",index["report_sha256"])
    fields(kv,complete=True,plan_sha256=index["study"]["pin"],evidence_sha256=index["study"]["evidence"])
    fields(kp,groups=K32,precision=PRECISION,precision_plan=meta["pins"]["plan"])
    for plan in (kp,pp):
        fields(plan,checkpoint=CHECKPOINT,project=MANIFEST,inputs=inputs)
    ap,ar,_ = package(new,"fast-k32-01")
    fields(ap,checkpoint=CHECKPOINT,inputs=inputs)
    fields(ap["screen"],plan=index["study"]["pin"],evidence=index["study"]["evidence"])
    i = AB.index(name)
    orig,k = (10+2*i,14-10*i)
    (prec,) = [x for x in pv["pairs"] if x["name"]==name]
    (pair,) = [x for x in kv["pairs"] if x["name"]==name]
    prompt = case["sha256"]
    ids,table = {},{}
    for mode,j,group,score in (("bf16",orig,16,prec["cache16"]),("g64",orig+1,4,prec["cache4"]),
                               ("repeat",k+1,64,pair["control"]),("k32",k,"k32",pair["candidate"])):
        first = mode in ("bf16","g64")
        job = (pp if first else kp)["jobs"][j]
        bits = group if first else 4
        fields(job,name=name,index=j,prompt_file_sha256=prompt,
               command=["probe",name+".ids.json","--kv-bits",str(bits),"--max-tokens","64"])
        def record(ext):
            tag = f"{j:02}.{ext}.json"
            return read(precision/"records"/tag,meta["files"]["records/"+tag]) if first else get(tag)
        r,t = record("result"),record("trace")
        fields(t,index=j,checkpoint_sha256=CHECKPOINT,command=job["command"],
               binary_sha256=pp["binary"] if first else kp["registered_cli"][str(group)])
        fields(r,kv_bits=bits,reused_tokens=0,kv_allocated_bytes=33792*(
            163840 if bits==16 else 48640 if mode=="k32" else 46080))
        if first:
            fields(job,bits=bits)
            fields(t,result_sha256=pv["files"][f"{j}.result.json"])
        else:
            fields(job,group=group,n=N)
            fields(job["control"],index=orig+1,study="precision",ids_sha256=table["g64"]["ids_sha256"],
                   result_sha256=pv["files"][f"{orig+1}.result.json"])
            fields(r,kv_group_size=K32 if mode=="k32" else 64)
        ids[mode] = r["token_ids"]
        table[mode] = grade(ids[mode],case,score)
        if not first:
            fields(score,visible_text=table[mode]["answer"],stop_id=through(ids[mode])[-1],foreign_markers=[])
        table[mode]["sampled_peak_bytes"] = t["sampled_peak_bytes"]
    check(ids["repeat"]==ids["g64"],"stock G64 stream not reproduced")
    # A failed later dictionary job means these successful fresh pairs carry
    # no timing qualification and cannot be treated as a completed study.
    audit = []
    for j in (2*i,2*i+1):
        job = ap["jobs"][j]
        fields(job,index=j,name=name,n=N,prompt_file_sha256=prompt,group="k32",audit=True,
               arm="reference" if j in (0,3) else "native")
        fields(job["prior"],index=k,result=get(f"{k:02}.trace.json")["result_sha256"])
        fields(ar(f"{j:02}.result.json"),kv_group_size=K32,reused_tokens=0,token_ids=ids["k32"])
        route = ar(f"{j:02}.trace.json")["route"]
        fields(route,arm=job["arm"],prompt_sha256=prompt,audit=True,reused=0,kg=32,vg=64,n=N)
        state = route["active_kv"]
        fields(state,prompt_sha256=prompt,checkpoint=CHECKPOINT,profile="k32",key=32,value=64)
        for phase,count in (("prefill",N),("final",N+63)):
            fields(state[phase],active_tokens=count,active_bytes=count*48640)
            check(len(state[phase]["planes"])==240,"incomplete private audit")
        fields(state,prefix_after_decode=state["prefill"]["sha256"])
        audit.append(state)
    check(audit[0]==audit[1],"fresh K32 state mismatch")
    return ids["g64"],dict(prompt_sha256=prompt,expected=case["expected"],answers=table,
                           k32_first_change_from_g64=difference(ids["g64"],ids["k32"]),
                           k32_first_change_from_bf16=difference(ids["bf16"],ids["k32"]),
                           k32_fresh_audit_pair_equal=True)


def match(turn,ref,reused):
    fields(turn,**ref,reused=reused)
    check(ref["active_tokens"]==N+len(ref["ids"])-1,"active length")


def witness(name,mode,refs,turn,reused,counts):
    ref = refs[mode+"-"+name]
    match(turn,ref,reused)
    counts[mode+"_"+name] += 1
    counts[mode+"_prefix_hit_"+name] += int(reused==HIT)


def classic(root,name,pin,inputs,refs):
    d = root/name
    reg = read(d/"registry.json",pin)
    report = read(d/"project.json",reg["summary_sha256"]["project"])
    fields(report,manifest_sha256=MANIFEST,evidence_sha256=reg["reports"]["project"])
    counts = Counter()
    for phase in ("controls","agents","restart")+(("reverse",) if name=="v7-32704" else ()):
        def load(filename):
            path = f"{N}-{phase}/{filename}"
            return read(d/path,report["files"][path],filename.endswith(".jsonl"))
        plan = load("plan.json")
        fields(plan,manifest_sha256=MANIFEST,binary_sha256=report["binary_sha256"])
        check(plan["model"].items()<=inputs.items(),"different model")
        records = [r for r in load("results.jsonl") if r["case"] in AB]
        order = [(route,case) for route in ("independent","shared","live") for case in AB]
        expected = {"controls":[("fresh",case) for case in AB],"agents":order,
                    "reverse":order[::-1],"restart":[("restored","agent_a")]}[phase]
        check([(r["route"],r["case"]) for r in records]==expected,"missing or reordered agent")
        for r in records:
            fields(r,size=N,length=N,audit=True,cancelled=False,cache_bytes=(N+63)*46080)
            hit = HIT if r["route"] in ("live","shared","restored") else 0
            fields(r,processed=N-hit)
            # This archive reports active bytes, without a separate token count.
            witness(r["case"],"forced",refs,dict(r,active_tokens=r["cache_bytes"]//46080),hit,counts)
    return dict(counts)


def review(root=ROOT):
    old,new = root/"project-cycle/evidence",root/"project-cycle2/evidence"
    manifest = read(root/"project-verification/manifest.json",MANIFEST)
    cases = {c["name"]:c for c in manifest["cases"] if c["size"]==N and c["name"] in AB}
    reg = read(old/"stop-32704/registry.json",STOP)
    stop = read(old/"stop-32704/plan.json",reg["pin"])
    inputs = stop["inputs_sha256"]
    fields(stop,n=N,checkpoint_sha256=CHECKPOINT,max_tokens=64,stop_inclusive=STOPS)
    refs,quality,counts = {},{},{}
    for j,name in enumerate(AB):
        case = cases[name]
        fields(case,length=N,width=2044,project_tokens=HIT,session=name)
        ids,quality[name] = question(root,name,case,inputs)
        for mode,i in (("forced",j),("natural",j+3)):
            row = read(old/f"stop-32704/{i:02}.json",reg["files"][f"{i:02}.json"])["events"][0]
            fields(row,prompt_sha256=case["sha256"],case=name,length=N,reused=0,
                   ids=ids if mode=="forced" else through(ids))
            refs[mode+"-"+name] = {k:row[k] for k in ("prompt_sha256","ids","active_tokens","cache_sha256")}
        check(refs["forced-"+name]["cache_sha256"]!=refs["natural-"+name]["cache_sha256"],"state length conflation")
    check(len({c["sha256"] for c in cases.values()})==2,"duplicate prompt")
    for name,pin in CLASSIC.items():
        counts[name] = classic(old,name,pin,inputs,refs)

    def load_stop(k):
        return read(old/"stop-32704"/k,reg["files"][k])
    for label in ("stop-32704",*list(INDEX)[2:]):
        combined = label=="c-smoke-32704-01"
        original = label=="stop-32704"
        if original:
            plan,load,pin = stop,load_stop,reg["pin"]
        else:
            plan,load,idx = package(new,label)
            pin = idx["study"]["pin"]
        fields(plan,n=N)
        counts[label] = count = Counter()
        sender = not (original or combined)
        if sender:
            fields(plan,inputs=inputs,checkpoint=CHECKPOINT,stops=STOPS,max_predictions=64)
            check(plan["controls"][:2]==[refs["natural-"+a] for a in AB],"wrong sender controls")
        else:
            fields(plan,inputs_sha256=inputs,checkpoint_sha256=CHECKPOINT,stop_inclusive=STOPS,max_tokens=64)
            if combined:
                fields(plan["original_controls"],**refs)
        for i,cmd in enumerate(plan["commands"]):
            data = load(f"{i:02}.json")
            fields(data,pin=pin,index=i)
            fields(data["trace"],command=cmd)
            if sender:
                e, = data["events"]
                fields(e,n=N,run=cmd[1],mode=cmd[2])
                for slot,name in enumerate(AB):
                    r = e[name]
                    if cmd[2]=="alone":
                        check(r is None,"unexpected agents")
                        continue
                    fields(r,slot=slot,status="served",limit=64)
                    witness(name,"natural",refs,r,HIT*slot,count)
                    fields(e["final"][str(slot)],cache_sha256=r["cache_sha256"],active_tokens=r["active_tokens"])
                continue
            records = [r for r in data["events"] if r["case"] in AB]
            check([r["case"] for r in records]==[k for k in cmd if k in AB],"agent order")
            forced = cmd[2]=="forced" if combined else cmd[0]=="stop-forced"
            shared = cmd[3]=="1" if combined else i>=6
            for r in records:
                agent = r["case"]
                fields(r,slot=AB.index(agent),run=cmd[1],route=cmd[0],forced=forced,size=N,length=N,
                       owner_denied=True,reuse_enabled=shared)
                witness(agent,"forced" if forced else "natural",refs,r,HIT*AB.index(agent) if shared else 0,count)
                if combined and not shared and i>=6 and agent==AB[0]:
                    check("0" not in r["final"],"retired slot still present")
                else:
                    fields(r["final"][str(r["slot"])],cache_sha256=r["cache_sha256"],active_tokens=r["active_tokens"])
    a,b = (cases[key] for key in AB)
    check(a["project"]==b["project"] and a["expected"][:3]==b["expected"][:3] and
          a["expected"][-1]!=b["expected"][-1],"different shared project or private marker")
    scores = {}
    for profile in ("g64","bf16","k32"):
        answers = [x["answers"][profile] for x in quality.values()]
        scores[profile] = dict(exact_of_2=sum(x["exact"] for x in answers),
                               positions_of_8=sum(x["positions"] for x in answers),
                               anywhere_of_8=sum(len(x["anywhere"]) for x in answers))
    return dict(distinct_prompts=2,shared_project_documents=1,quality=quality,score_by_prompt=scores,
                parity_checks=counts,scheduled_k32_evaluated=False,release_qualified=False)


if __name__=="__main__":
    print(json.dumps(review(),sort_keys=True,indent=2))
