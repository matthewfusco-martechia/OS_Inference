"""Public replay and report checks for two independently stoppable dictionary probes."""
from functools import lru_cache
from hashlib import sha256
from html import escape
from pathlib import Path
import re
import runpy

READER = Path(__file__).resolve().parent.parent/"ProjectHistorySplit/study.py"
SOURCE = "97314b5d7c1a9eb8561290bb7efae00e9cca9c1f2b6462e98246d28af1cdb7d2"
SIDES = ("key","value")
MODES = {"reference":"Original K32","rounded":"Rounded K32","key":"Earlier BF16 keys","value":"Earlier BF16 values"}
STATUS = {"exact_retention":"Original answer retained","same_first_substitution":"Elm again in the first slot",
          "different_regression":"A different regression","unverified":"Evidence hold","pending":"Pending"}


def need(ok,why):
    if not ok:
        raise ValueError(why)


@lru_cache(maxsize=1)
def reader():
    need(READER.resolve()==READER and sha256(READER.read_bytes()).hexdigest()==SOURCE,"split source")
    return runpy.run_path(str(READER))


def expect(row,**want):
    same = reader()["R"]["same"]
    for k,value in want.items():
        need(same(row[k],value),"changed "+k)


def inventory(names):
    names = list(names)
    files = set(names)
    n = sum(f"{i:02}.attempt.json" in files for i in range(3))
    need(1<=n<=3 and len(files)==len(names),"missing or repeated name")
    head = {"plan.json"}|{f"{i:02}.{ext}.json" for i in range(n-1) for ext in ("attempt","trace","result")}
    last = f"{n-1:02}."
    need(any(files==head|{last+x+".json" for x in end} for end in
             (("attempt",),("attempt","failure"),("attempt","trace","result"))),"noncontiguous history")
    return sorted(names)


def snapshot(root,pin,stamp):
    s = reader()
    need(root.resolve()==root and root.is_dir(),"evidence directory")
    files = {k:s["digest"](s["read"](root/k)) for k in inventory(x.name for x in root.iterdir())}
    need(files["plan.json"]==pin and s["digest"](s["encode"](files))==stamp,"data identity")
    return files


def replay(folder,pin,stamp,tokenizer,parent,stopped):
    """Use the caller's catalog-resolved LayerHistory triple, never an input-specified path."""
    s = reader()
    root = Path(folder).absolute()
    data,p,e = parent
    data = Path(data).absolute()
    need((p,e)==(s["V"]["PIN"],s["V"]["EVIDENCE"]) and root!=data,"joint parent")
    files = snapshot(root,pin,stamp)
    side = s["parse"](s["read"](root/"plan.json",pin))["side"]
    run = s["Study"](Path(tokenizer),(data,p,e),side)
    need(run.authority["rows"][2]["token_ids"]==anchors()[1],"different joint answer")
    report = run.replay(root,pin,stamp)
    need(files==snapshot(root,pin,stamp),"changed during replay")
    validate(report,pin,stamp,stopped)
    return report


@lru_cache(maxsize=1)
def anchors():
    # The archived substitutions replace the first and last six digits only.
    # replay checks this exact 64-ID identity, including after the stop.
    s = reader()
    ids = s["R"]["anchor"](s["D"])
    return ids,ids[42:48]+ids[6:49]+ids[:6]+ids[55:]


class Digits:
    def decode(self,ids,skip_special_tokens=True):
        return "".join(str(x-15) if 15<=x<=24 else " " if x==220 else "#" for x in ids)


def scored(s,r,rows,i,side):
    a,joint = anchors()
    ids,state = r["token_ids"],r["state"]
    need(s["O"]["lib"]["valid_ids"](ids,64),"prediction count")
    stop = next((k for k,t in enumerate(ids) if t in (151643,151645)),64)
    changed = [k for k in range(64) if ids[k]!=a[k]]
    expect(r,visible_ids=stop,stop=ids[stop] if stop<64 else None,
           predictions_sha256=s["O"]["stamp"](ids),differences_vs_anchor=changed,power="AC Power",swapouts=0)
    codes,order = s["O"]["prior"]["records_for_seed"](s["R"]["SEED"])
    if all(t==220 or 15<=t<=24 for t in ids[:stop]):
        expect(r,**s["O"]["grade"](Digits(),ids,codes,order))
    else:
        # Only the authenticated tokenizer replay can decode other symbols.
        need(r["failures"] and len(r["slots"])==8,"unexplained alphabet")
        for slot,k in enumerate(order,1):
            expect(r["slots"][s["O"]["prior"]["NAMES"][k]],slot=slot)
        expect(r,correct_positions=sum(x["official"] for x in r["slots"].values()))
    ticks = r["callback_ns"]
    need(len(ticks)==64 and all(type(x) is int and x>0 for x in ticks)
         and all(a<b for a,b in zip(ticks,ticks[1:])) and ticks[-1]<=r["elapsed_s"]*1e9<=360e9,"clock")
    expect(state,prior_ids_sha256=s["O"]["stamp"](a),predictions_sha256=r["predictions_sha256"],
           stop_index=None if stop==64 else stop,stop_id=r["stop"],anchor_match=not changed,
           first_difference=changed[0] if changed else None,prompt_rows=32704,final_rows=32767,
           active_bytes=32767*48640,first_callback_ns=ticks[0],last_callback_ns=ticks[-1],
           stop_callback_ns=ticks[stop] if stop<64 else None,
           ledger=s["R"]["budget"](("reference","rounded","bf16")[i]),
           historical_attention_calls=585 if i else 0,layer_appends=640 if i else 0,
           historical_words_per_operand=s["R"]["WORDS"] if i else 0)
    for key in SIDES:
        n = state["changed_"+key+"_words"]
        need(type(n) is int and (585<=n<=s["R"]["WORDS"] if i==2 and side==key else n==0),"wrong operand")
    roots = ("prefill_sha256","final_sha256")
    need(all(s["R"]["stamp"](state[k]) for k in (*roots,"witness_sha256")) and
         state[roots[0]]!=state[roots[1]],"active receipts")
    holds = []
    if r["peak_bytes"]>=12<<30:
        holds.append("memory")
    if max(state["mlx_peak_bytes"],r["phys_footprint_peak_bytes"],r["resident_bytes"])>=12<<30:
        holds.append("high_water")
    if i:
        comp,ref = r["comparison"],rows[0]
        expect(comp,same_64_ids=ids==ref["token_ids"],same_consumed_suffix=ids[:-1]==ref["token_ids"][:-1])
        for part in ("prefill","final"):
            eq = state[part+"_sha256"]==ref["state"][part+"_sha256"]
            item = comp[part]
            need((item["different_planes"]==0)==eq==(item["layers"]==[]),"plane comparison")
    if i<2:
        if changed:
            holds.append("anchor_drift")
        if i:
            drift = []
            if changed:
                drift.append("rounded_predictions")
            if any(state[k]!=ref["state"][k] for k in roots):
                drift.append("rounded_active_planes")
            expect(comp,state_holds=drift)
            holds.extend(drift)
        holds.extend(x for x in ("prior_active_drift","prior_seam_drift") if x in r["failures"])
        expect(r,failures=holds)
        return None
    structural = []
    if 0 in comp["prefill"]["layers"] or comp["same_consumed_suffix"] and 0 in comp["final"]["layers"]:
        structural.append("layer_zero_drift")
    if any(not comp[k]["layers"] for k in ("prefill","final")):
        structural.append("no_state_contrast")
    expect(comp,state_holds=structural)
    if comp["first_seam_contrast"] is not True:
        structural.append("seam_mismatch")
    holds = structural+holds
    q = s["R"]["quality"](s["D"],ref,r,ids)
    decision = dict(status="unverified",holds=holds) if holds else s["V"]["contrast"](ids,joint,r,q)
    expect(r,quality=q,failures=holds+q["quality_holds"],decision=decision)
    return decision


def validate(doc,pin,stamp,stopped):
    """Summarize an authenticated report. Only replay reads the individual KV planes."""
    try:
        s = reader()
        side,rows,pins = doc["side"],doc["cases"],doc["pair_pins"]
        need(type(stopped) is bool and side in SIDES and set(pins)==set(SIDES) and pins[side]==pin and
             all(s["R"]["stamp"](h) for h in (*pins.values(),stamp)) and len({*pins.values(),stamp})==3,
             "split identifiers")
        n = len(rows)
        need(type(rows) is list and 1<=n<=3 and (stopped or n==3),"attempts")
        expect(doc,plan_sha256=pin,evidence_sha256=stamp,stage=s["STAGE"],parent_pin=s["V"]["PIN"],
               parent_evidence=s["V"]["EVIDENCE"],k32_pin=s["O"]["OLD"],k32_evidence=s["O"]["EVIDENCE"],
               order_pin=s["H"]["E"]["PIN"],order_evidence=s["H"]["E"]["EVIDENCE"],
               pending=list(range(n,3)),complete=not stopped,prior_joint_failure=True,original_gate_unchanged=True,
               assisted=False,supplied_history=False,release_qualified=False,timing_eligible=False,
               eligible_for_unseen=False,questions_planned=1,documents_planned=1)
        decision,failures = dict(status="unverified"),[]
        for i,r in enumerate(rows):
            mode = ("reference","rounded",side)[i]
            expect(r,index=i,name=s["D"],arm="k32",mode=mode)
            need(type(r["failures"]) is list and bool(r["failures"])==(stopped and i==n-1),"stop boundary")
            if "token_ids" in r:
                decision = scored(s,r,rows,i,side) or decision
                phase = "scored"
            else:
                phase = r.get("phase","interrupted")
                keys = {"index","mode","name","arm","failures"}
                if "phase" in r:
                    need(phase in ("collect","identity","verify") and len(r["failures"])==1 and
                         r["failures"][0] in {phase,*s["H"]["CODES"].values()},"failure code")
                    keys.add("phase")
                else:
                    expect(r,failures=["interrupted"])
                need(set(r)==keys,"unscored attempt")
            if r["failures"]:
                failures.append(dict(index=i,name=s["D"],mode=mode,phase=phase,codes=r["failures"]))
        controls = n>=2 and all(not r["failures"] for r in rows[:2])
        expect(doc,decision=decision,failures=failures,first_failure=failures[0] if stopped else None,
               triplets=[dict(name=s["D"],indices=list(range(n)),accepted=not stopped,controls_match=controls,
                              quality=rows[-1].get("quality"))])
        need((decision["status"]=="exact_retention")==doc["complete"],"false credit")
        return dict(side=side,status=decision["status"],attempted=n,pending=3-n,controls_match=controls,
                    fields=decision.get("correct_positions"),stop_index=decision.get("stop_index"),
                    first_failure=doc["first_failure"],prior_joint_failure=True)
    except (KeyError,TypeError,AttributeError,IndexError,OverflowError) as exc:
        raise ValueError("malformed split report") from exc


def named(item):
    if isinstance(item,tuple):
        name,doc = item
        need(type(name) is str and re.fullmatch("[a-z0-9][a-z0-9-]{0,62}",name),"unsafe catalog name")
        return name,doc
    return None,item


def summary(doc):
    return validate(doc,doc["plan_sha256"],doc["evidence_sha256"],not doc["complete"])


def join(key=None,value=None):
    """Preserve each authenticated side independently. No missing side can earn a comparison."""
    names,docs,out = [],{},{}
    for side,item in zip(SIDES,(key,value)):
        if item is None:
            out[side] = dict(side=side,status="pending")
            continue
        name,doc = named(item)
        need(doc["side"]==side,"wrong side")
        if name is not None:
            names.append(name)
        docs[side] = doc
        out[side] = summary(doc)
    need(len(names)==len(set(names)),"same catalog name")
    valid = False
    if len(docs)==2:
        need(key is not value and docs["key"]["evidence_sha256"]!=docs["value"]["evidence_sha256"],
             "same evidence")
        valid = reader()["V"]["paired"](**docs)["paired_observations"]
        if all(s["controls_match"] for s in out.values()):
            for i in (0,1):
                a,b = (d["cases"][i]["state"] for d in docs.values())
                expect(a,**{k:b[k] for k in ("prefill_sha256","final_sha256","predictions_sha256")})
    return dict(sides=out,paired_observations=valid,prior_joint_failure=True,questions=1)


def render(name,doc,link,table):
    named((name,doc))
    s = summary(doc)
    rows = []
    for i,mode in enumerate(("reference","rounded",s["side"])):
        cells = ["Skipped","—","—"]
        if i<s["attempted"]:
            r = doc["cases"][i]
            if "token_ids" in r:
                cells = [str(r["correct_positions"])+"/8",str(r["visible_ids"]) if r["stop"] else "No stop",
                         "Exact" if r["exact"] else "Inexact"]
            else:
                cells = ["Unverified","—","—"]
        rows.append([MODES[mode],*cells])
    loss = s["first_failure"]
    note = ""
    if loss:
        why = ", ".join("whole-answer check failed" if k=="incomplete_or_changed_format" else
                        k.replace("_"," ") for k in loss["codes"])
        note = "<p>Stopped at "+escape(MODES[loss["mode"]])+" · "+escape(why)+".</p>"
    return ("<h3>"+MODES[s["side"]]+" only · "+STATUS[s["status"]]+"</h3>"+
            table(["Traversal","Fields","Stop index","Answer"],rows,"One previously scored dictionary")+
            note+"<p>The joint BF16 run lost two positions. This side has its own controls. "+
            link(name,"View measurements")+"</p>")
