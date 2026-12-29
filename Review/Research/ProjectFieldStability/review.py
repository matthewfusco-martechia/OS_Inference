"""Seen 32K questions only. Compare fixed whole-reader policies without mixing answers."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import re
import runpy

HERE = Path(__file__).resolve().parent
source = HERE.parent/"ProjectPrecisionCrossover/review.py"
if source.resolve()!=source or sha256(source.read_bytes()).hexdigest()!=(
        "6c0a3a8743610dfb3e70313a81ee43f6340e69d11aebd92684bd683ab5fc8689"):
    raise ValueError("changed public scoring helper")
C=runpy.run_path(str(source))
ROOT,N,BASE,STOPS=(C[k] for k in ("ROOT","N","NAMES","STOPS"))
check,expect,read,encode=(C[k] for k in ("check","expect","read","encode"))
GROUPS="33b6047a9efb96d4a1f2225f56a019363f799b53070821c28c13e8ad425fbf2e"
INDEX={
    "k32-02":C["INDEX"]["k32-02"],
    "v32-01":"92f7f3b6ac0a24ba7f437ab480dbb6205ec972d595b1a3a97e510f023b2d46c5",
    "range-01":"b22cd537670b5e551b0b3b1adfb50aa31609ffcf037b46c111b93760a284126c",
    "order-01":"e0c4ebd07bb8ded88097359e6430660466ff230ea436911601c9b43b7e3a0c6c",
}
DIAGNOSTICS={
    "choice-01":"d6eeb95f8ec23882cb9644e435bee8bcc05e802b78a4a162b0ddd4a97a0f4a94",
    "early-02":"2f23f534e24469eb08e74d2f1c540d29dd69acbec2c4df2b7835e503b907d5dc",
}
GROUP={"G64":64,"G32":32,"K32":dict(key=32,value=64),"V32":dict(key=64,value=32),
       "unscaled":64,"BF16":None}
STRIDE=dict(G64=46080,K32=48640,G32=51200,V32=48640,unscaled=46080,BF16=163840)
# Additional non-digit pieces in the labelled G32 project and reordered G64 answers.
EXTRA={76,482,6582,284,334,869,1372,2038,4879,5050,9273,11727,15202,16141,16403,18611,66963}
BOOK="archive_logbook"
CASES=(*BASE,"exchange","sham")


def sha(raw):
    return sha256(raw).hexdigest()


def package(root,name):
    if name=="precision":
        d=root/"project-cycle/evidence/precision"
        s=read(d/"study.json",C["PRECISION"])
        load=lambda key:read(d/"records"/key,s["files"]["records/"+key])
        r=read(d/"verified.json",s["review_sha256"])
        expect(r,registration=s["pins"]["plan"],trials=16,forced_ids=1024)
    elif name=="groups-comparison":
        d=root/"project-cycle/evidence/groups-comparison"
        r=read(d/"verified.json",GROUPS)
        expect(r,complete=True,processes=18,pending_indices=[])
        keys=["plan.json"]+[f"{i:02}.{k}.json" for i in range(18) for k in ("attempt","result","trace")]
        files={}
        for k in keys:
            path=d/"records"/k
            check(path.resolve()==path,"redirected evidence")
            files[k]=sha(path.read_bytes())
        check(sha(encode(files)+b"\n")==r["evidence_sha256"] and files["plan.json"]==r["plan_sha256"],
              "unlinked G32 receipt")
        load=lambda key:read(d/"records"/key,files[key])
    else:
        d=root/"project-cycle2/evidence"/name
        ix=read(d/"index.json",INDEX[name])
        files=ix["files"]
        r=read(d/"verified.json",ix["report_sha256"])
        expect(ix["study"],pin=files["plan.json"],evidence=r["evidence_sha256"],stopped=not r["complete"])
        expect(r,plan_sha256=files["plan.json"],complete=name in ("k32-02","order-01"))
        load=lambda key:read(d/"data"/key,files[key])
    return load("plan.json"),r,load


def score(ids,target):
    """Cross-check approved visible numeric runs only. Unknown token pieces fail closed."""
    check(type(ids) is list and len(ids)==64 and all(type(x) is int and 0<=x<151936 for x in ids),"IDs")
    prefix=C["through"](ids)
    stop=prefix[-1] if prefix[-1] in STOPS else None
    shown=prefix[:-1] if stop else prefix
    pieces={220,*C["LABELS"],*EXTRA}
    check(shown and all(15<=x<=24 or x in pieces for x in shown),"unknown boundary")
    # On these published replies every non-digit other than space breaks the bare grammar.
    text="".join(str(t-15) if 15<=t<=24 else " " if t==220 else "#" for t in shown)
    runs=re.findall("[0-9]+",text)
    full=[x for x in runs if len(x)==6]
    inv={v:k for k,v in target.items()}
    check(len(inv)==len(target),"ambiguous field")
    def aligned(items):
        return {k:items[i:i+1]==[v] for i,(k,v) in enumerate(target.items())}
    return dict(ids=ids,fields=aligned(full),raw=aligned(runs),
                present={k:v in full for k,v in target.items()},exact=text.split()==list(target.values()),
                sources=[inv.get(x,"other" if len(x)==6 else "malformed") for x in runs],
                stop=stop,stop_index=len(shown) if stop else None)


def add(rows,case,profile,prompt,grade):
    table=rows.setdefault(case,{})
    if table:
        check(next(iter(table.values()))["prompt"]==prompt,"different question")
    if profile in table:
        check(table[profile]["ids"]==grade["ids"],"repeated control drift")
        return
    table[profile]=dict(grade,prompt=prompt)


def assemble(root):
    projects={q["name"]:q for q in read(root/"project-verification/manifest.json",C["PROJECT"])["cases"]
              if q["size"]==N and q["name"] in BASE}
    targets={n:C["target"](n,projects) for n in BASE}
    rows={}
    p0,r0,_=package(root,"groups-comparison")
    p1,r1,_=package(root,"k32-02")
    originals={}
    observations=0
    for study,alt,count in (("precision","BF16",8),("groups-comparison","G32",8),
                            ("k32-02","K32",8),("v32-01","V32",1),("range-01","unscaled",6),
                            ("order-01",None,3)):
        p,r,load=package(root,study)
        expect(p,checkpoint=C["CHECKPOINT"],inputs=p1["inputs"])
        order=study=="order-01"
        bf=study=="precision"
        if not bf:
            expect(p,objects=p1["objects"])
        if order:
            expect(p,parent_pin=r1["plan_sha256"],parent_evidence=r1["evidence_sha256"])
        elif not bf:
            expect(p,precision=C["PRECISION"],precision_plan=p1["precision_plan"])
            check(p["registered_cli"]["64"]==p0["registered_cli"]["64"],"changed stock executable")
            if alt!="G32":
                expect(p,parent=r0["plan_sha256"])
            expect(r,processes=2*(count+1),pending_indices=list(range(2*(count+1),18)))
        seen=set()
        for j in p["jobs"]:
            i=j["index"]
            if j.get("n",N)!=N or i in r.get("pending_indices",[]): continue
            if order:
                case=BOOK if j["name"]=="original" else j["name"]
                profile=j["group"].upper()
                check(case in (BOOK,"sham","exchange") and profile in ("G64","K32"),"order family")
                gold={C["STATIONS"][k]:targets[BOOK][C["STATIONS"][k]] for k in j["order"]}
                check(len(gold)==8 and list(targets.setdefault(case,gold))==list(gold),"order")
                summary=r["cases"][i]
                expect(summary,index=i,arm=j["group"],name=j["name"])
            else:
                case=j["name"]
                check(case in BASE,"unregistered")
                gold=targets[case]
                control=j["bits"]==4 if bf else j["group"]==64
                profile="G64" if control else alt
                pair,=[row for row in r["pairs"] if row.get("n",N)==N and row["name"]==case]
                summary=pair[f"cache{j['bits']}" if bf else "control" if control else "candidate"]
                if not bf: expect(j["control"],**originals[case])
            check((case,profile) not in seen,"duplicate trial")
            seen.add((case,profile))
            raw=load(f"{i:02}.result.json")
            expect(raw,kv_bits=16 if profile=="BF16" else 4,kv_allocated_bytes=33792*STRIDE[profile],
                   engine="oscilla-cpp-metal",prefill="mlx",prefill_step=2048,reused_tokens=0)
            if not bf:
                expect(raw,kv_group_size=GROUP[profile])
            if profile=="unscaled":
                expect(j,checkpoint="59f87f1f65d961c198cf7c93dee17b50d89be24c9d153157d16b15adaf19bea1",
                       policy="native")
                expect(raw,position_scope="f97e96613717a4b5db45ce9117ea6ab54699e6ddc3e216025a3de77e6877b119")
            elif study=="range-01":
                expect(j,checkpoint=p["checkpoint"])
            a=score(raw["token_ids"],gold)
            h=sha(encode(a["ids"]))
            expect(summary,exact=a["exact"],correct_positions=sum(a["fields"].values()),
                   predictions_sha256=h,visible_ids=64 if a["stop"] is None else a["stop_index"])
            if order:
                expect(summary,stop=a["stop"])
                for slot,label in enumerate(gold,1):
                    expect(summary["slots"][label],slot=slot,official=a["fields"][label],
                           raw_slot=a["raw"][label],anywhere=a["present"][label])
            else:
                expect(summary,fields=a["fields"],reached_limit=a["stop"] is None)
                if not bf:
                    expect(summary,group=j["group"],stop_id=a["stop"],foreign_markers=[])
                if "raw_slot_correct" in summary:
                    expect(summary,raw_slot_correct=a["raw"],expected=gold)
                if bf and control:
                    originals[case]=dict(study="precision",index=i,ids_sha256=h,
                                         result_sha256=load(f"{i:02}.trace.json")["result_sha256"])
            add(rows,case,profile,j["prompt_file_sha256"],a)
            observations+=1
        check(len(seen)==count*2,"incomplete scope")
    check(set(rows)==set(CASES) and len({v["G64"]["prompt"] for v in rows.values()})==10,"question count")
    for case in CASES:
        expected={"G64","K32"}
        if case in BASE: expected.update(("BF16","G32"))
        if case in BASE and case not in ("agent_a","chat"): expected.add("unscaled")
        if case=="baseline": expected.add("V32")
        check(set(rows[case])==expected,"wrong support")
    return rows,observations


def exact(a):
    return a["exact"] and a["stop"] is not None


def lost(a,b,key):
    return [k for k,yes in a[key].items() if yes and not b[key][k]]


def profile_view(rows,profile):
    common=[k for k in CASES if profile in rows[k]]
    original=[k for k in BASE if k in common]
    def failures(key):
        return {k:v for k in common if (v:=lost(rows[k]["G64"],rows[k][profile],key))}
    return dict(core_answers=len(original),core_fields=sum(len(rows[k][profile]["fields"]) for k in original),
                core_right=sum(sum(rows[k][profile]["fields"].values()) for k in original),
                core_strict_stopped=sum(exact(rows[k][profile]) for k in original),
                missing=[k for k in CASES if k not in common],
                strict_stopped_failures=[k for k in common if not exact(rows[k][profile])],
                lost_strict=[k for k in common if exact(rows[k]["G64"]) and not exact(rows[k][profile])],
                lost_position=failures("fields"),lost_raw=failures("raw"),lost_presence=failures("present"),
                lost_stop=[k for k in common if rows[k]["G64"]["stop"] and not rows[k][profile]["stop"]])


def witnesses(failures,scope):
    """Minimal subsets containing an observed strict failure for each fixed profile."""
    check(bool(failures),"empty comparison")
    for size in range(1,len(scope)+1):
        hit=[list(combo) for combo in combinations(scope,size)
             if all(set(combo).intersection(bad) for bad in failures.values())]
        if hit: return hit
    return []


def divergence(a,b):
    # A later stop after an earlier disagreement is not a common-prefix continuation.
    l,r=C["through"](a["ids"]),C["through"](b["ids"])
    return next((i for i,(x,y) in enumerate(zip(l,r)) if x!=y),None)


def first_choice(rows):
    """Compare V widths at each fixed key width only where all four cells exist."""
    family=("G64","K32","V32","G32")
    overlap=[k for k in BASE if all(p in rows[k] for p in family)]
    out={}
    for case in overlap:
        a=rows[case]
        out[case]=dict(
            profiles={k:dict(initial="digit" if 15<=a[k]["ids"][0]<=24 else "non_digit",
                             fields=sum(a[k]["fields"].values()),strict_stopped=exact(a[k]),
                             stop_index=a[k]["stop_index"]) for k in family},
            same_initial_by_value_width=all(a[x]["ids"][0]==a[y]["ids"][0] for x,y in
                                            (("G64","K32"),("V32","G32"))),
            first_change_on_value_narrowing={"key64":divergence(a["G64"],a["V32"]),
                                            "key32":divergence(a["K32"],a["G32"])})
    return out


def linked_diagnostics(root,rows):
    # Repetition or a changed reader on just sham gives no new prompt or core pair.
    _,order,_=package(root,"order-01")
    for name,pin in DIAGNOSTICS.items():
        d=root/"project-cycle2/evidence"/name
        ix=read(d/"index.json",pin)
        r=read(d/"verified.json",ix["report_sha256"])
        expect(r,parent_pin=order["plan_sha256"],parent_evidence=order["evidence_sha256"],
               plan_sha256=ix["study"]["pin"],evidence_sha256=ix["study"]["evidence"],
               original_gate_unchanged=True,documents=1)
        for q in r["cases"]:
            case=BOOK if q["name"]=="original" else q["name"]
            anchor=rows[case]["K32"]
            expect(q,arm="k32",token_ids=anchor["ids"],correct_positions=sum(anchor["fields"].values()),
                   exact=anchor["exact"],stop=anchor["stop"])
            expect(q["state"],prompt_sha256=anchor["prompt"])
        if name=="choice-01":
            expect(r,complete=True,failures=[],assisted=False)
            check(len(r["cases"])==6,"observer controls")
            contrasts={x["name"]:[d["index"] for d in x["decisions"]] for x in r["pairs"]}
        else:
            expect(r,complete=False,pending=list(range(3,9)))
            check([(q["name"],q["mode"]) for q in r["cases"]]==
                  [("sham",mode) for mode in ("reference","shadow","bf16")],"early scope")
            hold=r["cases"][2]["failures"]
            check("birch_not_recovered" in hold,"lost terminal failure")
    return dict(choice_k32_observed_indices=contrasts,early_keys_sham_hold=hold,
                repeated_k32_observer_streams=6,sham_triplet_streams=3,new_prompts=0)


def review(root=ROOT):
    root=Path(root).resolve()
    rows,n=assemble(root)
    profiles={k:profile_view(rows,k) for k in GROUP}
    eligible=[k for k,x in profiles.items() if k!="G64" and not x["missing"] and
              not any(v for key,v in x.items() if key.startswith("lost_")) and
              x["core_strict_stopped"]>profiles["G64"]["core_strict_stopped"]]
    misses={k:x["strict_stopped_failures"] for k,x in profiles.items()}
    core={k:v for k,v in misses.items() if not set(BASE).intersection(profiles[k]["missing"])}
    book=rows[BOOK]
    observed={k:dict(first_difference_from_k32=divergence(book["K32"],v),stop_index=v["stop_index"],
                     fields=sum(v["fields"].values()),raw_slots=sum(v["raw"].values()),
                     seventh_repeats_prior=len(v["sources"])>=7 and v["sources"][6] in v["sources"][:6]
                         and v["sources"][6] not in ("other","malformed"),
                     seventh_source=v["sources"][6] if len(v["sources"])>=7 else None,
                     eighth_source=v["sources"][7] if len(v["sources"])>=8 else None)
              for k,v in book.items()}
    contrasts={}
    for case in BASE:
        k,g=rows[case]["K32"],rows[case]["G32"]
        contrasts[case]=dict(k32_to_g32_lost=lost(k,g,"fields"),k32_to_g32_gained=lost(g,k,"fields"),
                             strict_stopped_lost=exact(k) and not exact(g),
                             first_difference_through_stop=divergence(k,g))
    variants={}
    for k in ("K32","G64"):
        names=(BOOK,"exchange","sham")
        series=[rows[c][k] for c in names]
        variants[k]=dict(right_by_order={c:sum(rows[c][k]["fields"].values()) for c in names},
                         always_correct=[label for label in series[0]["fields"]
                                         if all(v["fields"][label] for v in series)])
    return dict(observed_32k_streams=n,distinct_prompt_profile_cells=sum(map(len,rows.values())),
                core_prompts=8,additional_orders_same_document=2,policies=profiles,
                original_logbook=observed,k32_to_g32=contrasts,order_control=variants,
                four_way_key_value_overlap=first_choice(rows),
                minimum_strict_failure_sets_complete_core=witnesses(core,BASE),
                minimum_strict_failure_sets_all_observed=witnesses(misses,BASE),
                complete_seen_no_loss_improvements_vs_g64=eligible,
                linked_diagnostics=linked_diagnostics(root,rows),
                evidence_sha256={**INDEX,**DIAGNOSTICS,"groups_report":GROUPS,"precision":C["PRECISION"]},
                release_qualified=False,eligible_for_unseen=False,timing_eligible=False)


if __name__=="__main__":
    print(json.dumps(review(),sort_keys=True,indent=2,allow_nan=False))
