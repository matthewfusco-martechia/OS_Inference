"""Independent report check following full registration, receipt and tokenizer replay."""
from functools import lru_cache
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
STUDY = "18e95c983f2ff7859636b78c3a104340a79b711fd69da06321daed8ef24f206e"
KIND = "order-robustness"
QUESTIONS = ("sham","held_out_dictionary","original","exchange")
LABELS = ("Cedar and Oak swapped","Second dictionary","Original logbook","Cedar and Elm swapped")
RESOURCE = {"memory","resource","power","clock_power","swap","preflight","resident",
            "load","poll_gap","poll_miss","poll_exit","sample"}


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def canonical(v):
    return json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False)


def expect(r,**want):
    for k,x in want.items():
        need(canonical(r[k])==canonical(x),"Changed "+k)


def integer(n,lo=1,hi=2**63-1):
    return type(n) is int and lo<=n<=hi


@lru_cache(maxsize=1)
def controls():
    path = HERE/"study.py"
    need(path.resolve()==path and sha256(path.read_bytes()).hexdigest()==STUDY,"Wrong reader")
    s = runpy.run_path(str(path))
    anchors = s["C"]["history"]()[0]
    anchors[QUESTIONS[1]] = anchors.pop("dictionary")
    need(s["CASES"]==QUESTIONS and set(anchors)==set(QUESTIONS),"Unexpected questions")
    return s,anchors


class Digits:
    def decode(self,ids,skip_special_tokens=True):
        return "".join(str(x-15) if 15<=x<=24 else " " if x==220 else "#" for x in ids)


def grade(s,r,a):
    ids,gold = r["token_ids"],a["gold"]
    need(type(ids) is list and len(ids)==64 and all(integer(t,0,151935) for t in ids),"64 predictions")
    end = next((j for j,t in enumerate(ids) if t in (151643,151645)),64)
    after = [j for j,t in enumerate(ids) if t!=a["ids"][j]]
    prior = a["grade"]["visible_ids"]
    expect(r,prompt_sha256=a["prompt"],anchor_ids_sha256=s["O"]["stamp"](a["ids"]),
           predictions_sha256=s["O"]["stamp"](ids),prior_stop_index=prior,visible_ids=end,
           stop=ids[end] if end<64 else None,differing_indices=after,
           first_difference=after[0] if after else None,
           first_difference_through_stop=after[0] if after and after[0]<=min(prior,end) else None)
    if all(15<=t<=24 or t==220 for t in ids[:end]):
        names = s["O"]["prior"]["NAMES"]
        expect(r,**s["O"]["grade"](Digits(),ids,[gold[n] for n in names],[names.index(n) for n in gold]))
    else:
        # The tokenizer is available only to the primary replay. Do not infer a repair.
        need(r["failures"] and set(r["slots"])==set(gold),"Unverified alphabet")
        for j,k in enumerate(gold):
            expect(r["slots"][k],slot=j+1)
            need(all(type(r["slots"][k][f]) is bool for f in ("official","raw_slot","anywhere")),"Field")
        expect(r,correct_positions=sum(v["official"] for v in r["slots"].values()))
    return end


def witness(s,r,stop):
    st,mode,ticks = r["state"],r["mode"],r["callback_ns"]
    scaled = mode=="scaled"
    peak,b = st["mlx_prefill_peak_bytes"],st["blocks"]
    need(type(b) is int and b in (64,128,256) and integer(peak,1,48<<30),"Witness scope")
    bits = 0x3d8b22ca if scaled else 0x3db504f3
    ids = r["token_ids"]
    # Every field of the 63 readbacks is implied by these IDs and the registered scale.
    words = [[32704+j,32705+j,2**32-1,(j+1)%3,bits,0x3f91be9c,b,ids[j],ids[j+1],ids[j+1]] for j in range(63)]
    mark = dict(schema=1,mode=mode,prompt_sha256=r["prompt_sha256"],bytes=16384,
                mlx_prefill_peak_bytes=peak,commands=words)
    need(type(ticks) is list and len(ticks)==64 and all(integer(t,1,360*10**9) for t in ticks)
         and all(a<b for a,b in zip(ticks,ticks[1:])) and type(r["ttft_s"]) in (int,float)
         and 0<r["ttft_s"] and abs(1e9*r["ttft_s"]-ticks[0])<1
         and type(r["elapsed_s"]) in (int,float) and ticks[-1]<=r["elapsed_s"]*1e9<=360*10**9,
         "Callback order or extent")
    roots = [st[k] for k in ("prefill_sha256","final_sha256")]
    need(all(s["R"]["stamp"](k) for k in roots) and roots[0]!=roots[1],"Cache roots")
    expect(st,prompt_rows=32704,final_rows=32767,active_bytes=32767*48640,
           first_callback_ns=ticks[0],last_callback_ns=ticks[-1],stop_index=None if stop==64 else stop,
           stop_callback_ns=None if stop==64 else ticks[stop],steps=63,scale_bits=bits,gain_bits=0x3f91be9c,
           witness_sha256=sha256((canonical(mark)+"\n").encode()).hexdigest())
    expect(r,power="AC Power",swapouts=0)
    s["L"]["idle"](r["before"])
    peaks = [r["peak_bytes"],r["resident_bytes"],r["phys_footprint_peak_bytes"],peak]
    need(all(integer(x) for x in peaks) and max(peaks[1:])<=48<<30
         and integer(r["samples"],2) and integer(r["exit_misses"],0,1),"Process measurement")
    return roots, ["memory"] if max(peaks)>=12<<30 else []


def check_pair(s,stock,r,anchor):
    a,b = stock["state"],r["state"]
    comp = r["comparison"]
    layers,n = comp["layers"],comp["changed_final_planes"]
    need(type(layers) is list and layers==sorted(set(layers)) and all(integer(l,0,39) for l in layers)
         and integer(n,len(layers),6*len(layers)) and bool(n)==(a["final_sha256"]!=b["final_sha256"]),
         "Changed planes")
    pre = a["prefill_sha256"]==b["prefill_sha256"]
    same = stock["token_ids"][:63]==r["token_ids"][:63]
    holds = [k for k,bad in [
        ("prefill_changed",not pre),
        ("first_mlx_prediction_changed",stock["token_ids"][0]!=r["token_ids"][0]),
        ("partition_changed",a["blocks"]!=b["blocks"]),
        ("layer_zero_changed_with_identical_feedback",same and 0 in layers),
        ("no_deeper_state_contrast",not any(l>0 for l in layers))] if bad]
    expect(comp,prefill_equal=pre,same_consumed=same,state_holds=holds)
    name = r["name"]
    quality = s["E"]["decision"]("exchange" if name==QUESTIONS[1] else name,stock,r)
    faults = quality["quality_holds"]
    if not r["exact"] or not r["format_ok"] or r["visible_ids"]!=55:
        faults.append("incomplete_or_changed_format")
    cut = {"sham":42,"original":48}.get(name,56)
    if r["token_ids"][:cut]!=anchor["ids"][:cut]:
        faults.append("correct_prefix_changed")
    if cut<56 and r["first_difference"]!=cut:
        faults.append("wrong_first_repair")
    expect(r,quality=quality)
    return holds,faults


def failed_attempt(s,r):
    expected = {"index","name","mode","arm","failures"}
    if "phase" in r:
        phase = r["phase"]
        need(set(r)==expected|{"phase"} and phase in ("identity","collect","verify")
             and len(r["failures"])==1 and r["failures"][0] in {phase,*s["CODES"].values()},"Failure code")
    else:
        need(set(r)==expected and r["failures"]==["interrupted"],"Incomplete receipt")


def validate(kind,doc,pin,evidence,stopped):
    """Require all four pairs or precisely the measured prefix through its first failure."""
    try:
        need(kind==KIND and type(stopped) is bool and type(doc) is dict,"Panel scope")
        canonical(doc)
        s,anchors = controls()
        rows = doc["cases"]
        need(type(rows) is list and 1<=len(rows)<=8 and (stopped or len(rows)==8)
             and all(s["R"]["stamp"](h) for h in (pin,evidence)) and pin!=evidence,"Panel identity")
        expect(doc,stage=s["STAGE"],plan_sha256=pin,evidence_sha256=evidence,
               order_pin=s["E"]["PIN"],order_evidence=s["E"]["EVIDENCE"],
               k32_pin=s["O"]["OLD"],k32_evidence=s["O"]["EVIDENCE"],
               complete=not stopped,pending=list(range(len(rows),8)),assisted=False,supplied_history=False,
               timing_eligible=False,release_qualified=False,eligible_for_unseen=False,
               original_gate_unchanged=True,documents_planned=2,questions_planned=4,policy="native_query_scale_only")
        failures,pairs = [],[]
        for i,r in enumerate(rows):
            name,mode = QUESTIONS[i//2],("stock","scaled")[i%2]
            a = anchors[name]
            bad = stopped and i==len(rows)-1
            expect(r,index=i,name=name,arm="k32",mode=mode)
            need(type(r["failures"]) is list and bool(r["failures"])==bad,"First failure boundary")
            if "token_ids" not in r:
                failed_attempt(s,r)
            else:
                stop = grade(s,r,a)
                state,holds = witness(s,r,stop)
                faults = []
                if mode=="stock":
                    need("comparison" not in r and "quality" not in r,"Control credit")
                    if r["token_ids"]!=a["ids"]:
                        holds.append("control_id_drift")
                    if a["state"] and state!=a["state"]:
                        holds.append("control_state_drift")
                else:
                    invalid,faults = check_pair(s,rows[i-1],r,a)
                    holds.extend(invalid)
                expect(r,failures=holds+faults)
                if bad:
                    expect(r,phase="resource_hold" if "memory" in holds else
                           "invalid" if holds else "scored_negative")
                else:
                    need("phase" not in r,"Unexpected phase")
            if bad:
                failures.append(dict(index=i,name=name,mode=mode,codes=r["failures"],
                                     phase=r.get("phase","interrupted")))
            if mode=="stock":
                pairs.append(dict(name=name,stock_index=i,scaled_index=None,stock_verified=not bad,
                                  accepted=False,first_difference=None,quality=None))
            else:
                pairs[-1].update(scaled_index=i,first_difference=r.get("first_difference"),
                                 quality=r.get("quality"),accepted=not bad)
        loss = failures[0] if failures else None
        status = ("screen_complete" if not loss else "scored_negative" if loss["phase"]=="scored_negative"
                  else "resource_hold" if RESOURCE.intersection(loss["codes"]) else "invalid")
        expect(doc,failures=failures,first_failure=loss,status=status,pairs=pairs)
        return dict(status=status,attempted=len(rows),planned=8,skipped=8-len(rows))
    except (TypeError,IndexError,KeyError,AttributeError,OverflowError) as e:
        raise ValueError("Malformed scale report") from e


def score(r):
    if r is None:
        return "Skipped"
    if "token_ids" not in r:
        return "No score"
    end = "cap" if r["stop"] is None else "stop "+str(r["visible_ids"])
    return str(r["correct_positions"])+"/8 · "+end+(" · exact" if r["stop"] and r["exact"] else "")


def view(kind,name,doc,link,table):
    need(type(name) is str and re.fullmatch("[a-z0-9][a-z0-9-]{0,62}",name),"Unsafe evidence link")
    info = validate(kind,doc,doc["plan_sha256"],doc["evidence_sha256"],not doc["complete"])
    rows = doc["cases"]
    anchors = controls()[1]
    lines = []
    for j,(key,title) in enumerate(zip(QUESTIONS,LABELS)):
        i = 2*j
        a = rows[i] if i<len(rows) else None
        b = rows[i+1] if i+1<len(rows) else None
        prev = anchors[key]["grade"]
        old = f'{prev["correct_positions"]}/8 · stop {prev["visible_ids"]}'
        last = b or a
        note = "Skipped" if not last else "Control only" if not b else "Matched requirement"
        if last and last["failures"]:
            note = ", ".join(code.replace("_"," ") for code in last["failures"])
        if b and "quality" in b:
            change = b["quality"]["changes"]["official"]
            if change["lost"]:
                note += " · lost "+", ".join(change["lost"])
            elif not b["failures"] and change["gained"]:
                note += " · recovered "+", ".join(change["gained"])
        first = "—"
        if b and "token_ids" in b and a and not a["failures"]:
            first = "Same 64 IDs" if b["first_difference"] is None else str(b["first_difference"])
            if b["first_difference"] is not None and b["first_difference_through_stop"] is None:
                first += " after stop"
        lines.append([escape(x) for x in (title,old,score(a),score(b),first,note)])
    text = {"screen_complete":"All four seen pairs met the screen",
            "invalid":"Verification failed","resource_hold":"Resource hold",
            "scored_negative":"Answer failed the recovery rule"}[info["status"]]
    return ('<h3>Attention scale during generation</h3><p><strong>'+text+'</strong> · '
            +f'{info["attempted"]} of 8 attempted · {info["skipped"]} skipped</p>'
            +table(["Question","Published K32","Stock rerun","Scaled","First ID change","Outcome"],lines,
                   "Three orders of one logbook and a second dictionary. Indices start at zero.")
            +'<p>Only the prefix before the first stop counts for quality. Each pair requires identical prompt cache '
             'and all 64 published control IDs. The separate numerical path earns no release or timing credit. '
            +link(name,"View the replay")+'</p>')
