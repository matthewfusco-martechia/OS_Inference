"""Offline attribution on fixed, already published list replies. No new generation."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import random

BANK=Path(__file__).resolve().parents[2]/"docs/prefill/project-cycle2/evidence"
PINS={
    "k32-02":("94a76b8a8bdac96859684776123919b6c6cae624873c6fbfca2f17c38f1f606b","selective",(8,9,12,13)),
    "order-01":("e0c4ebd07bb8ded88097359e6430660466ff230ea436911601c9b43b7e3a0c6c","list-order",range(6)),
    "schema-01":("a5aaec3907fadf28bca443242ac59fa091c4aaf7f653e0f5ef221e924c3190c7","schema",range(8))}
PROMPTS={
    "original":"229f084a4246613c7c7df4507b2611fca60e984d61174e853deb91239f88b1b8",
    "exchange":"72f8f8c00ef7c0a03bc0e7aa47fb6d9db2ee79955b79ae263f12fea897ca3ac1",
    "sham":"12e989659d4f8da91b0b97d3625a492036c0928dca5872118bbdf24bc30ee5af",
    "other":"534be9ef0b589e26101507d005bfa077f9903ed201f8fbe57cfaf1839cd6e0e4"}
STATIONS="Alder Birch Cedar Elm Hazel Maple Oak Pine".split()
SOURCE=dict(zip(STATIONS,[1001,5243,9809,14050,18617,22858,27424,31665],strict=True))
# Only the observed pre-stop label heads from this bundle. Delimiter 2303
# separates labelled lines. The old scorer tolerates either casing of Pine.
HEADS={(39,68326):"Hazel",(34,33215):"Cedar",(2227,273):"Maple",(47,641,68):"Pine",
       (47,482):"Pine",(85839,):"Oak",(32,76869):"Alder",(6582,76):"Elm"}
DIFF={"original":[],"exchange":[32670,32683],"sham":[32670,32676]}
ARMS=("g64","k32")
STOPS=(151643,151645)
CUT=48


def check(value,why):
    if not value:
        raise ValueError(why)


def compact(x):
    return json.dumps(x,separators=(",",":"),sort_keys=True,allow_nan=False).encode()


def eq(x,y,why):
    check(compact(x)==compact(y),why)


def stamp(x):
    return sha256(compact(x)).hexdigest()


def fields(obj,**expected):
    eq({k:obj[k] for k in expected},expected,"inconsistent "+", ".join(expected))


def read(path,pin):
    check(path.is_file() and not path.is_symlink() and path.stat().st_size<1<<21,"unsafe input")
    raw=path.read_bytes()
    check(sha256(raw).hexdigest()==pin,"unregistered "+path.name)
    return json.loads(raw)


def load(bank):
    data={}
    for name,(pin,kind,indices) in PINS.items():
        root=Path(bank)/name
        idx=read(root/"index.json",pin)
        files,lease=idx["files"],idx["study"]
        fields(lease,kind=kind,stopped=False,pin=files["plan.json"],
               evidence=sha256(compact(files)+b"\n").hexdigest())
        def get(k):
            return read(root/"data"/k,files[k])
        plan=get("plan.json")
        report=read(root/"verified.json",idx["report_sha256"])
        fields(report,plan_sha256=lease["pin"],evidence_sha256=lease["evidence"],complete=True,
               failures=[],release_qualified=False)
        rows,raw_hashes={},{}
        for i in indices:
            j=plan["jobs"][i]
            prev=files[f"{i-1:02}.trace.json"] if i else lease["pin"]
            result=f"{i:02}.result.json"
            eq(get(f"{i:02}.attempt.json"),dict(index=i,plan=lease["pin"],previous=prev),"attempt link")
            trace=get(f"{i:02}.trace.json")
            fields(trace,index=i,previous_sha256=prev,
                   command=j["command"],binary_sha256=plan["registered_cli"][str(j["group"])],
                   checkpoint_sha256=plan["checkpoint"])
            rows[i]=get(result)
            # The trace names the unredacted result. The pinned index separately
            # authenticates the exported record with prompt_ids and text removed.
            raw_hashes[i]=trace["result_sha256"]
        data[name]=(plan,report,rows,raw_hashes)
    return data


def reference(case):
    # Independent reconstruction of the published shuffle metadata only.
    rng=random.Random(731938597 if case=="other" else 523649910)
    codes=dict(zip(STATIONS,map(str,rng.sample(range(100000,1000000),8)),strict=True))
    order=rng.sample(STATIONS,8)
    if case!="other":
        check(order=="Hazel Cedar Maple Pine Oak Alder Birch Elm".split(),"original order")
        index={"original":1,"exchange":7,"sham":4}[case]
        order[1],order[index]=order[index],order[1]
    return codes,order


def stream(pack,i,case,arm):
    plan,_,rows,_=pack
    j,r=plan["jobs"][i],rows[i]
    value=64 if arm=="g64" else {"key":32,"value":64}
    allocated=33792*(46080 if arm=="g64" else 48640)
    fields(j,index=i,n=32704,prompt_file_sha256=PROMPTS[case],allocated=allocated,
           group=arm if plan.get("study")=="list_order" or arm=="k32" else 64)
    fields(r,kv_bits=4,kv_group_size=value,kv_allocated_bytes=allocated,prompt_ids=None,text=None,
           reused_tokens=0,engine="oscilla-cpp-metal",prefill="mlx",prefill_step=2048)
    ids=r["token_ids"]
    check(type(ids) is list and len(ids)==64 and all(type(t) is int and 0<=t<151936 for t in ids),
          "forced stream")
    return ids


def list_shape(ids,fields):
    return len(ids)==7*fields-1 and all(t==220 if i%7==6 else 15<=t<=24 for i,t in enumerate(ids))


def eligible(ids):
    # This action cannot inspect the prompt, requested labels or correct digits.
    return len(ids)==64 and ids[CUT] in STOPS and list_shape(ids[:CUT],7)


def runs(ids,order):
    """Decode only this fixed corpus' visible number/label grammar. Fail on unfamiliar forms."""
    labelled=ids[:1]==[39]
    cursor=0
    result=[]
    while cursor<len(ids):
        if cursor:
            check(ids[cursor]==(2303 if labelled else 220),"separator")
            cursor+=1
        check(len(result)<8,"extra item")
        if labelled:
            colon=ids.index(25,cursor)
            check(HEADS.get(tuple(ids[cursor:colon]))==order[len(result)] and ids[colon+1:colon+2]==[220],
                  "different output label")
            cursor=colon+2
        start=cursor
        while cursor<len(ids) and 15<=ids[cursor]<=24:
            cursor+=1
        check(cursor>start,"non-numeric item")
        result.append("".join(str(t-15) for t in ids[start:cursor]))
    return result,"labelled" if labelled else "plain"


def score(ids,case):
    codes,order=reference(case)
    sources={c:k for k,c in codes.items()}
    end=next((i for i,t in enumerate(ids) if t in STOPS),64)
    numbers,shape=runs(ids[:end],order)
    whole=[v for v in numbers if len(v)==6]
    positions=[]
    for i,key in enumerate(order):
        item=numbers[i] if i<len(numbers) else None
        source=sources.get(item)
        status=("absent" if item is None else "malformed" if len(item)!=6 else "correct"
                if key==source else "other_station" if source else "other_number")
        positions.append(dict(slot=i+1,requested=key,source_index=SOURCE[key],status=status,
                              emitted_source=source,emitted_source_index=SOURCE.get(source),
                              digits=len(item) if item is not None else 0,
                              official=i<len(whole) and whole[i]==codes[key],
                              raw_slot=item==codes[key],anywhere=codes[key] in whole))
    strict=shape=="plain" and numbers==[codes[k] for k in order]
    return dict(prompt_sha256=PROMPTS[case],predictions_sha256=stamp(ids),shape=shape,
                visible_ids=end,stop_index=end if end<64 else None,stop_id=ids[end] if end<64 else None,
                format_ok=shape=="plain" and len(numbers)==len(whole)==8,
                strict=strict,correct_slots=sum(p["official"] for p in positions),
                present_anywhere=sum(p["anywhere"] for p in positions),slots=positions,
                missing=[p["requested"] for p in positions if not p["anywhere"]])


def grades(result):
    return {v["requested"]:v["official"] for v in result["slots"]}


def base_records(pack):
    p,r,_,raw_hashes=pack
    ref={}
    for i,case,arm in ((8,"other","g64"),(9,"other","k32"),(12,"original","k32"),(13,"original","g64")):
        row=p["jobs"][i]
        name="held_out_logbook" if case=="other" else "archive_logbook"
        fields(row,name=name)
        ids=stream(pack,i,case,arm)
        v=score(ids,case)
        pair=r["pairs"][i//2]
        fields(pair,n=32704,name=name)
        a=pair["control" if arm=="g64" else "candidate"]
        fields(a,expected=reference(case)[0],fields=grades(v),exact=v["strict"],correct_positions=v["correct_slots"],
               visible_ids=v["visible_ids"],stop_id=v["stop_id"],predictions_sha256=stamp(ids),group=row["group"])
        ref[case,arm]=(name,ids,dict(index=i,prior_ids=stamp(ids),result=raw_hashes[i]))
    return ref


def check_schema_grade(row,ids,v):
    fields(row,ids_sha256=stamp(ids),correct=v["correct_slots"],exact=v["strict"],fields=grades(v),
           strict_list=list_shape(ids[:v["visible_ids"]],8),visible_ids=v["visible_ids"],format_ok=v["format_ok"],
           raw_slots={s["requested"]:s["raw_slot"] for s in v["slots"]},final_slot=v["slots"][-1]["status"],
           stopped=v["stop_id"] is not None,stop_id=v["stop_id"],foreign_marker=False)


def linked(data):
    p,r,_,_=data["k32-02"]
    op,order,_,_=data["order-01"]
    sp,schema,_,_=data["schema-01"]
    for plan in (op,sp):
        fields(plan,checkpoint=p["checkpoint"],host=p["host"],inputs=p["inputs"])
    eq([len(plan["jobs"]) for plan in (p,op,sp)],[18,6,8],"job counts")
    eq([sorted(op["objects"]),sorted(sp["objects"].values())],[sorted(p["objects"])]*2,"engine objects")
    for item in (op,order):
        fields(item,parent_pin=r["plan_sha256"],parent_evidence=r["evidence_sha256"])
    fields(order,documents=1,eligible_for_unseen=False)
    link=dict(plan=r["plan_sha256"],evidence=r["evidence_sha256"],executables=p["registered_cli"],
              rows_bound=18,rows_replayed=[8,9,12,13])
    eq(sp["screen"],link,"schema screen")
    fields(schema,prior=link,unassisted_scores_changed=False,eligible_for_unseen=False)
    eq([len(order["cases"]),len(schema["pairs"]),len(schema["rows"])],[6,4,8],"report lengths")


def interventions(pack,anchors):
    p,r,rows,_=pack
    observed={}
    for (case,arm),(name,old,prior) in anchors.items():
        # Negative controls are a separate historical document.
        start=2*len(observed)
        group=64 if arm=="g64" else arm
        base=score(old,case)
        allow=eligible(old)
        modes=("on","shadow") if case=="other" else ("shadow","on")
        for i,mode in enumerate(modes,start):
            j,report=p["jobs"][i],r["rows"][i]
            ids=stream(pack,i,case,arm)
            fields(j,case=name,name=f"{name}_{mode}",mode=mode,prior=prior,
                   command=["probe",name+".ids.json","--kv-bits","4","--max-tokens","64",
                            "--list","8","6","--stop",mode])
            replaced=allow and mode=="on"
            selected=220 if replaced else old[CUT]
            event=dict(calls=[49,16],consumed_rows=[32752,32767],count=8,width=6,mode=mode,
                       prefix_ids=CUT,eligible=allow,raw_id=old[CUT],replaced=replaced,selected_id=selected)
            eq(rows[i]["schema_stop"],event,"observed stop action")
            eq(ids[:CUT+1],old[:CUT]+[selected],"fixed prefix and boundary")
            if not replaced:
                eq(ids,old,"unmodified 64 IDs")
            grade=score(ids,case)
            gained=[k for k in STATIONS if grades(grade)[k] and not grades(base)[k]]
            lost=[k for k in STATIONS if grades(base)[k] and not grades(grade)[k]]
            fields(report,index=i,mode=mode,case=name,group=group,prior=prior,failures=[],event=event,
                   input_sha256=PROMPTS[case],first_changed_index=CUT if replaced else None,gained=gained,lost=lost)
            check_schema_grade(report["observed"],ids,grade)
            check_schema_grade(report["unassisted"],old,base)
            if mode=="on":
                acted=grade
        last=acted["slots"][-1]
        recovered=allow and last["raw_slot"] and not base["slots"][-1]["raw_slot"]
        fields(r["pairs"][start//2],case=name,group=group,verified=True,eligible=allow,
               intervened=allow,recovered_last_field=recovered,final_slot=last["status"],
               exact_gain=acted["strict"] and not base["strict"],structured_correct=acted["correct_slots"],
               unassisted_correct=base["correct_slots"])
        observed[PROMPTS[case],arm]=dict(
            shadow_index=start+modes.index("shadow"),on_index=start+modes.index("on"),
            prior_index=prior["index"],prompt_sha256=PROMPTS[case],shadow_sha256=stamp(old),
            on_sha256=acted["predictions_sha256"],eligible=allow,intervened=allow,
            first_change=CUT if allow else None,recovered=recovered,strict=acted["strict"],
            correct_slots=acted["correct_slots"],last_emitted_source=last["emitted_source"],
            stop_index=acted["stop_index"],stop_id=acted["stop_id"])
    return observed


def check_order_grade(report,i,arm,name,v):
    slots={s["requested"]:dict(slot=s["slot"],source=s["emitted_source"],observed=s["status"],
                               official=s["official"],raw_slot=s["raw_slot"],anywhere=s["anywhere"])
           for s in v["slots"]}
    fields(report,index=i,arm=arm,name=name,slots=slots,stop=v["stop_id"],visible_ids=v["visible_ids"],
           predictions_sha256=v["predictions_sha256"],exact=v["strict"],correct_positions=v["correct_slots"],
           shape=v["shape"],format_ok=v["format_ok"],malformed_runs=sum(s["status"]=="malformed" for s in v["slots"]),
           numeric_runs=sum(s["digits"]>0 for s in v["slots"]),failures=[])


def analyze(data):
    linked(data)
    anchors=base_records(data["k32-02"])
    observed=interventions(data["schema-01"],anchors)
    pack=data["order-01"]
    p,r,_,_=pack
    cases={arm:{} for arm in ARMS}
    schedule=[("original","g64"),("original","k32"),("exchange","k32"),
              ("exchange","g64"),("sham","g64"),("sham","k32")]
    for i,(name,arm) in enumerate(schedule):
        ids=stream(pack,i,name,arm)
        old=anchors["original",arm][1]
        codes,order=reference(name)
        # Every job carries the original anchor. It identifies a control, not that job's input.
        fields(p["jobs"][i],name=name,order=[STATIONS.index(k) for k in order],
               changed_ids=DIFF[name],anchor_sha256=stamp(old),
               command=["probe",name+".ids.json","--kv-bits","4","--max-tokens","64"])
        v=score(ids,name)
        check_order_grade(r["cases"][i],i,arm,name,v)
        paired=observed.get((v["prompt_sha256"],arm))
        eq(paired is not None,name=="original","cross-order join")
        if paired is not None:
            eq(ids,old,"original 64 IDs")
            fields(paired,shadow_sha256=stamp(ids),eligible=eligible(ids))
        # The one permitted change cannot affect the preceding seven fields.
        possible=False
        wrong=None
        if eligible(ids):
            digits=[t-15 for j,t in enumerate(ids[:CUT]) if j%7!=6]
            target=[int(t) for key in order[:7] for t in codes[key]]
            diff=next((j for j,(a,b) in enumerate(zip(digits,target,strict=True)) if a!=b),None)
            wrong=diff+diff//6 if diff is not None else None
            possible=wrong is None
        v.update(index=i,eligible=eligible(ids),first_wrong_prefix_id_index=wrong,
                 prefix_allows_strict_completion=possible,schema=paired)
        cases[arm][name]=v
    by_arm={}
    for arm,group in cases.items():
        cells=list(group.values())
        # A previously untouched request regresses under a permutation. This defeats
        # attribution to Elm's slot alone even though the exchanged K32 list is exact.
        untouched=("Hazel","Maple","Pine","Alder","Birch")
        changed=[k for k in untouched if len({grades(v)[k] for v in cells})>1]
        check(changed,"expected a change outside the exchanged slots")
        fields(r["contrasts"][arm],controls_stable=False,pattern="inconclusive",
               other_changed_slot_assessments=changed)
        untested=[v for v in cells if v["eligible"] and v["schema"] is None]
        by_arm[arm]=dict(cases=group,orders=len(cells),fields=8*len(cells),order_pattern="inconclusive",
                         **{k:sum(v[k] for v in cells) for k in ("strict","correct_slots","present_anywhere","eligible")},
                         observed_recoveries=sum(v["schema"]["recovered"] for v in cells if v["schema"]),
                         untouched_requests_with_grade_changes=changed,
                         remaining_slot_opportunities=len(untested),
                         remaining_strict_opportunities=sum(v["prefix_allows_strict_completion"] for v in untested))
    return dict(schema=1,ordered_documents=1,by_arm=by_arm,
                schema_only_controls={arm:observed[PROMPTS["other"],arm] for arm in ARMS},
                evidence={k:report["evidence_sha256"] for k,(_,report,_,_) in data.items()},
                scope="Seen prompts only. Original grades exclude assisted output. No new continuation predicted.")


def review(bank=BANK):
    return analyze(load(bank))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("evidence",type=Path,nargs="?",default=BANK)
    print(json.dumps(review(parser.parse_args().evidence),sort_keys=True,indent=2))
