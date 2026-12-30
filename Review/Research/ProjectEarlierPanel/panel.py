"""Read back visible fields and first divergence without changing the registered grade."""
from hashlib import sha256
from html import escape
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
def checked(name, pin):
    path = HERE.parent / name
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("changed evidence reader")
    return runpy.run_path(str(path))

S = checked("ProjectEarlierValue/study.py","40b894a1cfd17c32b16865209698bce47c1965a1709faf4e800a072a61afb5ba")
P = checked("ProjectSplitPanel/check.py","2180199292dbb2fef4fff94c1dc9bd80e03277fa795b1512b5711c62aa23f76d")
V,R,O,need = (S[k] for k in ("V","R","O","check"))
inventory = P["inventory"]
BASE,STATE = V["anchors"]()
CODES,ORIGINAL = O["prior"]["records_for_seed"](O["SEED"])
ORDER = list(ORIGINAL)
ORDER[1],ORDER[4] = ORDER[4],ORDER[1]
TARGET = V["expected"](CODES,ORDER)
NAMES = [O["prior"]["NAMES"][i] for i in ORDER]
EXPECTED = [CODES[i] for i in ORDER]
LABELS = ["Original K32","Rounded control","Earlier BF16 values"]


def same(a,b):
    need(R["same"](a,b),"earlier-value receipt differs")


def visible(row):
    ids = row["token_ids"]
    need(O["lib"]["valid_ids"](ids,64),"invalid forced predictions")
    end = next((i for i,t in enumerate(ids) if t in (151643,151645)),64)
    stop = ids[end] if end<64 else None
    same(row["stop"],stop)
    same(row["visible_ids"],end)
    same(row["predictions_sha256"],O["stamp"](ids))
    same(row["state"]["predictions_sha256"],row["predictions_sha256"])
    same(row["state"]["stop_index"],end if stop else None)
    same(row["state"]["stop_id"],stop)
    # Unknown tokens are never guessed, removed or reinterpreted as whitespace.
    known = all(t==220 or 15<=t<=24 for t in ids[:end])
    exact = ids[:56]==TARGET and end==55 and stop==151645
    slots = None
    if known:
        text = "".join(" " if t==220 else str(t-15) for t in ids[:end]).strip()
        words = text.split()
        official = re.findall(r"(?<!\d)\d{6}(?!\d)",text)
        slots = 0
        for i,(label,key) in enumerate(zip(NAMES,EXPECTED,strict=True)):
            literal = i<len(words) and words[i]==key
            same(row["slots"][label]["raw_slot"],literal)
            same(row["slots"][label]["official"],i<len(official) and official[i]==key)
            slots += literal
        same(row["exact"],words==EXPECTED)
        same(row["correct_positions"],sum(a==b for a,b in zip(official,EXPECTED)))
    same(sorted(row["slots"]),sorted(NAMES))
    need(type(row["correct_positions"]) is int and 0<=row["correct_positions"]<=8,
         "invalid field count")
    diff=[i for i in range(64) if ids[i]!=BASE[i]]
    same(row["differences_vs_anchor"],diff)
    first=diff[0] if diff else None
    first_visible=first if diff and first<=min(48,end) else None
    return dict(official=row["correct_positions"],literal=slots,stop=end if stop else None,
                recovered=exact,first_difference=first,through_first_stop=first_visible)


def validate(doc,pin,stamp,stopped):
    need(R["stamp"](pin) and R["stamp"](stamp) and type(stopped) is bool,"terminal identity")
    for key,value in dict(plan_sha256=pin,evidence_sha256=stamp,parent_pin=V["PIN"],parent_evidence=V["EVIDENCE"],
                          prior_joint_failure=True,stage=S["STAGE"],assisted=False,supplied_history=False,
                          eligible_for_unseen=False,release_qualified=False,timing_eligible=False,
                          documents_planned=1,questions_planned=1,original_gate_unchanged=True,
                          complete=not stopped).items():
        same(doc[key],value)
    cases=doc["cases"]
    need(1<=len(cases)<=3 and (stopped or len(cases)==3),"missing attempt")
    same(doc["pending"],list(range(len(cases),3)))
    active = {k:STATE[k]["sha256"] for k in ("prefill","final")}
    scores=[]
    for i,row in enumerate(cases):
        same(row["index"],i)
        same((row["name"],row["mode"]),S["SCHEDULE"][i])
        failed=bool(row["failures"])
        same(failed,stopped and i+1==len(cases))
        if "token_ids" not in row:
            need(failed,"missing scored result")
            scores.append(None)
            continue
        scores.append(visible(row))
        if i<2 and not failed:
            same(row["token_ids"],BASE)
            same(scores[i]["official"],6)
            same(scores[i]["literal"],6)
            for k,value in active.items():
                same(row["state"][k+"_sha256"],value)
        if i==2:
            same(doc["decision"],row["decision"])
            same(row["decision"]["first_difference"],scores[i]["first_difference"])
            same(row["decision"]["first_difference_through_stop"],scores[i]["through_first_stop"])
            same(row["decision"]["first_stop"],row["stop"])
            same(row["decision"]["first_stop_index"],scores[i]["stop"])
    first=doc["first_failure"]
    if stopped:
        same(doc["failures"],[first])
        same(first["index"],len(cases)-1)
        same(first["codes"],cases[-1]["failures"])
        same(first["mode"],cases[-1]["mode"])
    else:
        same(doc["failures"],[])
        same(first,None)
    status=doc["decision"]["status"]
    if len(scores)<3 or scores[2] is None:
        same(status,"unverified")
    elif stopped:
        same(status,"unverified" if doc["decision"]["integrity_holds"] else "scored_failure")
    else:
        same(status,"recovered_both")
        need(scores[2]["recovered"] and scores[2]["literal"]==8 and scores[2]["first_difference"]==42,
             "unverified recovery")
        same(doc["decision"]["quality_holds"],[])
        same(doc["decision"]["integrity_holds"],[])
        trial=cases[2]
        need(trial["state"]["changed_key_words"]==0 and trial["state"]["changed_value_words"]>0
             and trial["comparison"]["first_seam_contrast"] is True
             and trial["comparison"]["prefix_contrast_retained"] is True,"operand contrast")
    return dict(status=status,attempts=len(scores),skipped=3-len(scores),first_failure=first,rows=scores,
                assisted=False,original_score=6,release_qualified=False,timing_eligible=False,questions=1)


def replay(folder,pin,stamp,tokenizer,parent,stopped):
    where=Path(folder).absolute()
    prior=P["snapshot"](where,pin,stamp)
    doc=S["replay"](where,pin,stamp,Path(tokenizer),parent,stopped)
    validate(doc,pin,stamp,stopped)
    need(prior==P["snapshot"](where,pin,stamp),"unstable evidence")
    return doc


def render(name,doc,link,table):
    result=validate(doc,doc["plan_sha256"],doc["evidence_sha256"],not doc["complete"])
    status={"recovered_both":"Both positions recovered on this input",
            "scored_failure":"Recovery criterion missed","unverified":"Comparison withheld"}[result["status"]]
    rows=[]
    for i,label in enumerate(LABELS):
        if i>=len(result["rows"]):
            rows.append([label,"Unattempted","—","—","—"])
            continue
        r=result["rows"][i]
        if r is None:
            rows.append([label,"Unverified","—","—","—"])
            continue
        slots="Unknown" if r["literal"] is None else str(r["literal"])+"/8"
        rows.append([label,str(r["official"])+"/8",slots,str(r["stop"]) if r["stop"] is not None else "No stop",
                     str(r["through_first_stop"]) if r["through_first_stop"] is not None else "None"])
    loss=result["first_failure"]
    note=("<p>First failed check · "+escape(", ".join(loss["codes"]).replace("_"," "))+".</p>" if loss else "")
    return ("<h3>Earlier values on the reordered logbook · "+status+"</h3>"+
        table(["Process","Official","Literal","Stop index","First changed ID through earlier stop"],rows,
              "One already scored order. Indices start at zero.")+note+
        "<p>The original 6/8 answer placed Elm under Birch and omitted Elm. Recovery requires all 42 opening IDs, "+
        "both final fields and a stop at 55. Keep the original grade. "+link(name,"Review the evidence")+"</p>")
