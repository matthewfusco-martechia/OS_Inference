"""Descriptive checks on one published ordered list and a separate diagnostic panel."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]/"docs/prefill/project-cycle2/evidence"


def checked(relative, pin):
    p=HERE.parent/relative
    if p.resolve()!=p or sha256(p.read_bytes()).hexdigest()!=pin:
        raise ValueError("different helper")
    return runpy.run_path(str(p))


A=checked("ProjectOrderAttribution/review.py","7e73acc81286d9d0a57a6c13996d4818db4a48c76a15a627d49eae18e72a2c35")
P=checked("ProjectPrecisionDecision/review.py","791c5d490cf45cfa2d99a170432e4c22557ee790dab5c362638b308c2b1dca9c")
check,eq,read=(A[k] for k in ("check","eq","read"))
ORDERS=("original","exchange","sham")
ARMS=("g64","k32")
PIN={"order-01":A["PINS"]["order-01"][0],
     "panel-01":"fe0339c0625b6f99375fd99bea8d65e8de4ec5d99e2e5d18312999297e2712fc"}


def package(root,name):
    path=Path(root)/name
    index=read(path/"index.json",PIN[name])
    files=index["files"]
    report=read(path/"verified.json",index["report_sha256"])
    A["fields"](report,complete=True,failures=[],plan_sha256=files["plan.json"],
                evidence_sha256=index["study"]["evidence"],release_qualified=False)
    def data(f):
        return read(path/"data"/f,files[f])
    return report,data


def observed(ids):
    check(type(ids) is list and len(ids)==64 and all(type(t) is int and 0<=t<151936 for t in ids),
          "64 forced IDs required")
    end=next((i for i,t in enumerate(ids) if t in A["STOPS"]),64)
    return ids[:end],ids[end] if end<64 else None


def first(x,y):
    a,_=observed(x)
    b,_=observed(y)
    idx=next((i for i in range(64) if x[i]!=y[i]),None)
    boundary=min(len(a),len(b))
    phase=("equal" if idx is None else "visible" if idx<boundary else
           "stop" if idx==boundary else "post_stop")
    return dict(forced_id=idx,through_stop_id=None if phase=="post_stop" else idx,phase=phase,
                differing_before_first_stop=sum(i!=j for i,j in zip(a,b)),
                differing_after_both_stops=sum(x[i]!=y[i] for i in range(max(len(a),len(b))+1,64)),
                differing_tokens=sum(i!=j for i,j in zip(x,y)))


def spans(ids):
    """Digit-run boundaries and exact ID charges. Never complete a truncated run."""
    out=[]
    cursor=0
    while cursor<len(ids):
        begin=cursor
        while cursor<len(ids) and not 15<=ids[cursor]<=24:
            cursor+=1
        end=cursor
        while cursor<len(ids) and 15<=ids[cursor]<=24:
            cursor+=1
        check(cursor>end,"dangling label or separator")
        out.append((ids[begin:end],end,ids[end:cursor]))
    return out


def digits(labels,codes):
    return [220 if c==" " else 15+int(c) for c in " ".join(codes[x] for x in labels)]


def deletion(ids,order,codes):
    """An exact list minus one whole field, with single spaces and a real stop."""
    text,stop=observed(ids)
    if stop is None or len(text)!=48: return None
    removed=[name for k,name in enumerate(order) if digits(order[:k]+order[k+1:],codes)==text]
    check(len(removed)<=1,"ambiguous deletion")
    return removed[0] if removed else None


def describe(ids,case):
    visible,stop=observed(ids)
    codes,names=A["reference"](case)
    groups=spans(visible)
    score=A["score"](ids,case)
    tail=score["slots"][-1]
    if tail["status"]=="absent":
        status=("early_stop" if stop is not None else "budget_cap")
    else:
        status=tail["status"]
    # Independently reconstruct which requested identifiers match at each slot.
    values=["".join(str(t-15) for t in ds) for _,_,ds in groups if len(ds)==6]
    hits=sorted(n for n,v in zip(names,values) if codes[n]==v)
    eq(hits,sorted(k for k,v in A["grades"](score).items() if v),"position score")
    ideal=digits(names,codes)
    wrong=next((i for i,t in enumerate(ideal) if ids[i]!=t),None)
    if wrong is None and ids[len(ideal)] not in A["STOPS"]:
        wrong=len(ideal)
    out=dict(correct=hits,strict=score["strict"],visible_ids=len(visible),stop_id=stop,
             first_mismatch_to_bare_list_and_stop=wrong,
             final_request=names[-1],last_slot=status,final_code_present=codes[names[-1]] in values,
             single_deletion=deletion(ids,names,codes),slots=score["correct_slots"])
    if score["shape"]=="labelled":
        check(len(groups)==6 and names[5]=="Alder" and stop is None,"changed capped pattern")
        label_ids={}
        for i,(prefix,_,ds) in enumerate(groups):
            pad=[2303] if i else []
            heading=prefix[len(pad):-2]
            check(prefix==pad+heading+[25,220] and A["HEADS"][tuple(heading)]==names[i],"label spelling")
            label_ids[names[i]]=len(heading)
        _,at,ds=groups[5]
        target=[15+int(d) for d in codes["Alder"]]
        overhead=at-sum(label_ids.values())-sum(len(g[2]) for g in groups[:5])
        check(at+len(ds)==64 and overhead==17,"unaccounted prefix cost")
        out["sixth"]=dict(start=at,digits=len(ds),digits_match_prefix=ds==target[:len(ds)],
                           complete_correct=ds==target,label_ids=label_ids,nonlabel_overhead=overhead)
    return out


def compare(x,y):
    a,b=map(set,(x["correct"],y["correct"]))
    return dict(gained=sorted(b-a),lost=sorted(a-b),net=len(b)-len(a))


def ordered(root=ROOT):
    report,get=package(root,"order-01")
    plan=get("plan.json")
    check(len(plan["jobs"])==len(report["cases"])==6 and report["documents"]==1,"one complete document")
    ids={}; by={}
    for i,job in enumerate(plan["jobs"]):
        arm,name=job["group"],job["name"]
        scheduled=ARMS[::-1] if i//2==1 else ARMS
        eq([name,arm],[ORDERS[i//2],scheduled[i%2]],"order or profile")
        _,order=A["reference"](name)
        eq(job["order"],[A["STATIONS"].index(k) for k in order],"requested order")
        raw=get(f"{i:02}.result.json")
        seq=A["stream"]((plan,report,{i:raw},{}),i,name,arm)
        A["check_order_grade"](report["cases"][i],i,arm,name,A["score"](seq,name))
        ids[arm,name]=seq
        by[arm,name]=describe(seq,name)
    out={}
    for arm in ARMS:
        registered=report["contrasts"][arm]
        A["fields"](registered,pattern="inconclusive",controls_stable=False)
        rows={k:by[arm,k] for k in ORDERS}
        sets=[set(r["correct"]) for r in rows.values()]
        changed={a+"_to_"+b:dict(**first(ids[arm,a],ids[arm,b]),**compare(rows[a],rows[b]))
                 for a,b in combinations(ORDERS,2)}
        for k in ORDERS[1:]:
            diff=changed["original_to_"+k]
            A["fields"](registered["changes"][k]["official"],gained=diff["gained"],lost=diff["lost"])
        out[arm]=dict(rows=rows,all_three=sorted(set.intersection(*sets)),
                      never_correct=sorted(set(A["STATIONS"])-set.union(*sets)),changes=changed)
    report_widths={k:dict(**first(ids["g64",k],ids["k32",k]),**compare(by["g64",k],by["k32",k]))
                   for k in ORDERS}
    return dict(documents=1,questions=3,includes_screen_original=True,profiles=out,
                g64_to_k32=report_widths,order_effect="inconclusive")


def verify_ids(row,seq,require_numeric=False):
    visible,stop=observed(seq)
    A["fields"](row,visible_ids=len(visible),stop_id=stop,predictions_sha256=A["stamp"](seq))
    numeric=all(15<=t<=24 or t==220 for t in visible)
    check(numeric or not require_numeric,"unfamiliar numeric control")
    if numeric:
        decoded="".join(" " if t==220 else str(t-15) for t in visible)
        eq(decoded,row["visible_text"],"numeric pre-stop text")


def crossed(control,paired=None,streams=None):
    """Only trusted diagnostic replays. Optionally check raw 64-ID pairs in launch order."""
    if paired is not None:
        check(paired.get("phase")=="diagnostic","diagnostic use only")
    audited=P["panel"](control,paired)
    cells=audited["cells"]
    differences=[]
    if streams is not None:
        check(paired is not None and len(streams)==len(paired["rows"]),"launch coverage")
        for row,seq in zip(paired["rows"],streams,strict=True):
            verify_ids(row,seq)
        for i,pair in enumerate(paired["pairs"]):
            diff=first(*streams[2*i:2*i+2])
            A["fields"](pair,first_changed_index=diff["forced_id"],different_ids=diff["differing_tokens"],
                        different_before_either_stop=diff["differing_before_first_stop"],
                        different_after_both_stops=diff["differing_after_both_stops"])
            differences.append(dict(cell=i,**diff))
    docs=[]
    for i in range(4):
        rows=cells[4*i:4*i+4]
        first_labels={x["label"] for x in rows if x["first"]=="g64"}
        check(len(first_labels)==1 and len({(x["label"],x["position"]) for x in rows})==4,"crossing")
        answers={next(iter(r["expected"].values())) for r in control["rows"][4*i:4*i+4]}
        check(len(answers)==1,"different target within document")
        done=[x for x in rows if x["status"]=="compared"]
        base={x["i"] for x in rows if x["original_g64_exact"]}
        gains=[x["i"] for x in done if x["strict"]=="gained"]
        losses=[x["i"] for x in done if x["strict"]=="lost"]
        vetoes=[x["i"] for x in done if x["veto"]]
        docs.append(dict(document=i,g64_first_label=next(iter(first_labels)),
            g64_correct=len(base),room_for_gain=4-len(base),compared=len(done),
            g64_missed=[dict(cell=x["i"],label=x["label"],position=x["position"])
                        for x in rows if x["i"] not in base],
            protected_cells_not_compared=sorted(base-{x["i"] for x in done}),
            gains=gains,losses=losses,vetoes=vetoes,
            k32_correct=sum(x["k32_exact"] for x in done) if len(done)==4 else None,
            all_four_k32_stopped_exact=all(x["correct_stop"][1] for x in done) if len(done)==4 else None))
    measured=[r for r in docs if r["compared"]==4]
    return dict(documents=docs,complete_documents=len(measured),original_all_four=sum(r["g64_correct"]==4 for r in docs),
        documents_with_room_for_gain=sum(r["room_for_gain"]>0 for r in docs),
        k32_all_four_stopped_exact=sum(r["all_four_k32_stopped_exact"] for r in measured) if len(measured)==4 else None,
        failures=audited["failures"],loss_free_complete=audited["paired_preserved"],
        measured_first_differences_checked=streams is not None,paired_id_changes=differences)


def review(root=ROOT,paired=None,streams=None):
    base,get=package(root,"panel-01")
    for i,r in enumerate(base["rows"]):
        verify_ids(r,get(f"{i:02}.result.json")["token_ids"],True)
    return dict(ordered=ordered(root),singletons=crossed(base,paired,streams),
                changes_scores=False,release_qualified=False)


if __name__=="__main__":
    print(json.dumps(review(),indent=2,sort_keys=True,allow_nan=False))
