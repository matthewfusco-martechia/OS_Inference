"""Independent answer readback after a full authenticated RecallTrial replay."""
from functools import lru_cache
from hashlib import sha256
from html import escape
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
READER = "883a04938619e69a803d49d52766ee506b48f6fcb3397f7fa895e9150794433c"
CASES = ("original","exchange","sham","dictionary")
TITLES = ("Original logbook","Cedar and Elm swapped","Cedar and Oak swapped","Second dictionary")
MODES = ("stock","shadow","split")
CUTS = {"original":48,"sham":42}
KEYS = {"fields":"official","raw":"raw_slot","anywhere":"anywhere"}
REPORT = set(("plan_sha256 evidence_sha256 stage binary parent_pin parent_evidence k32_pin k32_evidence "
              "status complete cases triplets first_failure failures pending orders_passed dictionary_passed "
              "documents_planned questions_planned assisted supplied_history original_gate_unchanged "
              "release_qualified eligible_for_unseen timing_eligible").split())
ROW = set(("index name arm predictions_sha256 visible_ids stop visible exact correct_positions shape format_ok "
           "numeric_runs malformed_runs slots first_field_sha256 mode case failures phase quality changes token_ids "
           "prompt_sha256 state anchor_positions first_difference_through_stop differences_vs_anchor first_difference "
           "callback_ns first_callback_ns last_callback_ns stop_callback_ns elapsed_s before resident_bytes "
           "phys_footprint_peak_bytes mlx_prefill_peak_bytes peak_bytes power swapouts samples exit_misses "
           "max_gap_ns ttft_s first_text_s key_group").split())


def need(ok,why):
    if not ok:
        raise ValueError(why)


def integer(x,low=1,high=2**63-1):
    return type(x) is int and low<=x<=high


path = HERE.parent/"ProjectRecallTrial/study.py"
need(path.resolve()==path and sha256(path.read_bytes()).hexdigest()==READER,"Reader identity")
S = runpy.run_path(str(path))
D,O,R,digest,encode,read,parse = (S[k] for k in ("D","O","R","digest","encode","read","parse"))
same,stamp = D["same"],D["stamp"]


def expect(item,**want):
    need(same({k:item[k] for k in want},want),"Changed record")


def decode(ids,gold):
    """Decode the seen decimal vocabulary only. Never borrow a later number for a raw slot."""
    need(type(ids) is list and len(ids)==64 and all(integer(t,0,151935) for t in ids),"Prediction count")
    end = next((j for j,t in enumerate(ids) if t in (151643,151645)),64)
    out = dict(predictions_sha256=digest(encode(ids)[:-1]),visible_ids=end,stop=ids[end] if end<64 else None)
    if any(t!=220 and not 15<=t<=24 for t in ids[:end]):
        return out
    fields = "".join(" " if t==220 else str(t-15) for t in ids[:end]).split()
    six = [x for x in fields if len(x)==6]
    shape = "plain" if 0<len(fields)<=8 else "unresolved"
    source = {v:k for k,v in gold.items()}
    slots = {}
    for j,(name,code) in enumerate(gold.items()):
        val = fields[j] if j<len(fields) else ""
        observed = ("unresolved" if shape=="unresolved" else "absent" if not val else
                    "correct" if val==code else "other_station" if val in source else
                    "malformed" if len(val)!=6 else "other_number")
        slots[name] = dict(official=six[j:j+1]==[code],raw_slot=val==code,anywhere=code in six,
                           slot=j+1,observed=observed,source=source.get(val))
    return dict(out,visible=bool(fields),exact=fields==list(gold.values()),slots=slots,
                shape=shape,format_ok=len(six)==len(fields)==8,numeric_runs=len(fields),
                malformed_runs=len(fields)-len(six),correct_positions=sum(s["official"] for s in slots.values()),
                first_field_sha256=digest(fields[0].encode()) if fields else None)


@lru_cache(maxsize=1)
def source():
    # Rebuild only the registration from externally frozen public inventories.
    # No call to the physical Study constructor or input generator.
    ctx = object.__new__(S["Study"])
    ctx.old = parse(read(O["BANK"]/"data/plan.json",O["OLD"]))
    ctx.order_plan = parse(read(S["V"]["ARCHIVE"]/"data/plan.json",S["E"]["PIN"]))
    ctx.refs = D["history"]()[0]
    ctx.orders = {}
    prior = {}
    for case,count in zip(CASES,(7,8,6,8)):
        anchor = ctx.refs[case]
        label = S["DICT"] if case=="dictionary" else case
        ctx.orders[label] = [O["prior"]["NAMES"].index(k) for k in anchor["gold"]]
        need(R["anchor"](label)==anchor["ids"] and anchor["prompt"]==R["PROMPTS"][label],
             "Question identity")
        prior[case] = decode(anchor["ids"],anchor["gold"])
        expect(prior[case],stop=151645,visible_ids=55 if count==8 else 48,
               correct_positions=count,exact=count==8)
    return ctx,prior


def metrics(row):
    return {key:{k:v[tag] for k,v in row["slots"].items()} for key,tag in KEYS.items()}


def quality(i,r,prior):
    case,mode = CASES[i//3],MODES[i%3]
    p,q = metrics(prior),metrics(r)
    change = {m:dict(gained=[k for k in p[m] if q[m][k] and not p[m][k]],
                     lost=[k for k in p[m] if p[m][k] and not q[m][k]]) for m in KEYS}
    expect(r,changes=change)
    holds = []
    strict = r["exact"] and r["stop"] is not None
    if mode=="split":
        if not (strict and r["format_ok"] and r["visible_ids"]==55):
            holds.append("incomplete_or_wrong")
        if r["stop"]!=151645:
            holds.append("stop_changed")
        if any(x["lost"] for x in change.values()):
            holds.append("loss")
        if (r["first_difference"]!=CUTS[case] if case in CUTS else r["first_difference_through_stop"] is not None):
            holds.append("wrong_first_difference")
    return dict(index=i,name=case,mode=mode,positions=sum(q["fields"].values()),**q,
                strict_stopped=strict,visible_ids=r["visible_ids"],first_difference=r["first_difference"],
                lost={k:v["lost"] for k,v in change.items()},holds=holds)


def witness(i,r,rows,anchor):
    mode = MODES[i%3]
    st = r["state"]
    need(set(st)=={"key_group","cache_bytes","prefill_sha256","final_sha256","prefix_verified",
                   "historical_state_match","canonical_match","operand_samples","prefill_order"},"State fields")
    roots = [st[k] for k in ("prefill_sha256","final_sha256")]
    need(all(stamp(h) for h in roots) and roots[0]!=roots[1],"Active roots")
    historic = roots==anchor["state"] if mode=="stock" and anchor["state"] else None
    need((type(st["canonical_match"]) is bool if mode=="shadow" else st["canonical_match"] is None)
         and st["prefill_order"] in ("one","split"),"Projection")
    expect(st,key_group=r["key_group"],cache_bytes=33792*(48640 if mode=="stock" else 53760),
           prefix_verified=True,historical_state_match=historic)
    ops = st["operand_samples"]
    need(set(ops)==set(D["PROOFS"]) and len(set(ops.values()))==3 and all(map(stamp,ops.values())),"Operands")
    ticks = r["callback_ns"]
    need(type(ticks) is list and len(ticks)==64 and all(integer(t,1,360*10**9) for t in ticks)
         and all(a<b for a,b in zip(ticks,ticks[1:])) and type(r["elapsed_s"]) in (float,int)
         and ticks[-1]<=round(r["elapsed_s"]*1e9)<=360*10**9
         and all(type(r[k]) in (float,int) for k in ("ttft_s","first_text_s"))
         and abs(r["ttft_s"]*1e9-ticks[0])<1 and 0<r["ttft_s"]<=r["first_text_s"]<=ticks[-1]/1e9
         and (not 15<=r["token_ids"][0]<=24 or r["first_text_s"]<=ticks[1]/1e9),"Clocks")
    expect(r,first_callback_ns=ticks[0],last_callback_ns=ticks[-1],power="AC Power",swapouts=0,
           stop_callback_ns=ticks[r["visible_ids"]] if r["stop"] is not None else None)
    S["L"]["idle"](r["before"])
    peaks = [r[k] for k in ("peak_bytes","phys_footprint_peak_bytes","resident_bytes","mlx_prefill_peak_bytes")]
    need(all(integer(x) for x in peaks) and integer(r["samples"],2) and integer(r["exit_misses"],0,1)
         and integer(r["max_gap_ns"],1,1500000000),"Invalid sampling")
    if max(peaks)>=12<<30:
        return "memory"
    first = rows[i-i%3]["state"]
    if st["prefill_order"]!=first["prefill_order"] or r["failures"]==["arithmetic_drift"] and mode!="stock":
        return "arithmetic_drift"  # Raw block counts only appear in the plane pass.
    if mode=="shadow":
        if not st["canonical_match"]:
            return "shadow_planes"
        if ops!=first["operand_samples"]:
            return "shadow_read"
    if historic is False:
        return "control_state"
    if mode!="split" and r["differences_vs_anchor"]:
        return "anchor_drift"
    if mode=="split":
        if r["failures"] in (["value_drift"],["no_contrast"]):
            return r["failures"][0]  # Primary plane details required.
        need(all(st[k]!=rows[i-1]["state"][k] for k in ("prefill_sha256","final_sha256")),"Unchanged K")
        if any(ops[k]==first["operand_samples"][k] for k in ops):
            return "no_operand_contrast"


def one(i,r,rows,anchor,prior):
    need(set(r)==ROW,"Row fields")
    ids = r["token_ids"]
    numeric = decode(ids,anchor["gold"])
    differences = [j for j,t in enumerate(ids) if t!=anchor["ids"][j]]
    first = differences[0] if differences else None
    end = min(prior["visible_ids"],numeric["visible_ids"])
    expect(r,**numeric,prompt_sha256=anchor["prompt"],anchor_positions=prior["correct_positions"],
           differences_vs_anchor=differences,first_difference=first,
           first_difference_through_stop=first if first is not None and first<=end else None)
    unsupported = "slots" not in numeric
    if unsupported:
        need(r["failures"] and set(r["slots"])==set(anchor["gold"]),"Unknown alphabet")
        for n,field in enumerate(anchor["gold"]):
            slot = r["slots"][field]
            expect(slot,slot=n+1)
            need(all(type(slot[t]) is bool for t in KEYS.values()),"Official audit")
        expect(r,correct_positions=sum(x["official"] for x in r["slots"].values()))
    hold = witness(i,r,rows,anchor)
    q = quality(i,r,prior)
    if not hold and (unsupported or not numeric["visible_ids"]):
        hold = "grammar_unverified"
    if hold:
        expect(r,phase="resource" if hold=="memory" else "verify",failures=[hold],quality=None)
    else:
        expect(r,quality=q,phase="scored" if q["holds"] else None,failures=q["holds"])
    tail = max(prior["visible_ids"],numeric["visible_ids"])
    return dict(index=i,official=r["correct_positions"],raw=None if unsupported else sum(q["raw"].values()),
                stopped=numeric["stop"] is not None,exact_stopped=None if unsupported else q["strict_stopped"],
                first_difference_through_stop=r["first_difference_through_stop"],
                through_stop_changes=sum(j<=end for j in differences),
                unequal_stop_region_changes=sum(end<j<=tail for j in differences),
                forced_tail_changes=sum(j>tail for j in differences))


def validate(plan,doc,pin,evidence,stopped):
    """Validate the authenticated report. Use planes() too for raw file linkage."""
    try:
        ctx,prior = source()
        need(type(doc) is dict and set(doc)==REPORT,"Report fields")
        need(type(stopped) is bool and stamp(pin) and stamp(evidence) and pin!=evidence,"Identity")
        need(digest(encode(plan))==pin and same(ctx.plan({"k32":doc["binary"]}),plan),"Registration")
        rows = doc["cases"]
        need(type(rows) is list and 1<=len(rows)<=12 and (stopped or len(rows)==12),"Attempt count")
        expect(doc,stage=S["STAGE"],plan_sha256=pin,evidence_sha256=evidence,complete=not stopped,
               parent_pin=S["E"]["PIN"],parent_evidence=S["E"]["EVIDENCE"],k32_pin=O["OLD"],
               k32_evidence=O["EVIDENCE"],pending=list(range(len(rows),12)),assisted=False,supplied_history=False,
               timing_eligible=False,release_qualified=False,eligible_for_unseen=False,
               original_gate_unchanged=True,documents_planned=2,questions_planned=4)
        details,triplets,failure = [],[],None
        for i,r in enumerate(rows):
            case,m = CASES[i//3],MODES[i%3]
            expect(r,index=i,name=S["DICT"] if i>=9 else case,case=case,arm=m,mode=m,key_group=32 if i%3==0 else 16)
            terminal = stopped and i==len(rows)-1
            need(type(r["failures"]) is list and bool(r["failures"])==terminal,"First failure boundary")
            if "token_ids" in r:
                details.append(one(i,r,rows,ctx.refs[case],prior[case]))
            else:
                keys = {"index","name","case","arm","mode","key_group","failures"}
                if "phase" in r:
                    phase = r["phase"]
                    need(set(r)==keys|{"phase"} and phase in ("identity","collect","verify") and
                         len(r["failures"])==1 and r["failures"][0] in {phase,*S["CODES"].values()},"Failure")
                else:
                    need(set(r)==keys and r["failures"]==["interrupted"],"Interrupted marker")
            if terminal:
                failure = dict(index=i,case=case,mode=m,phase=r.get("phase","interrupted"),codes=r["failures"])
            if i%3==0:
                triplets.append(dict(case=case,indices=[],controls_match=False,quality=None,accepted=False))
            part = triplets[-1]
            part["indices"].append(i)
            if i%3==1:
                part["controls_match"] = not terminal
            elif i%3==2:
                part.update(accepted=not terminal,quality=r.get("quality"))
        status = ("all_seen_checks" if not failure else "scored_negative" if failure["phase"]=="scored" else
                  "resource_hold" if S["RESOURCE"].intersection(failure["codes"]) else "hold")
        orders = len(rows)>=9 and (not failure or failure["index"]>=9)
        expect(doc,status=status,failures=[failure] if failure else [],first_failure=failure,
               triplets=triplets,orders_passed=orders,dictionary_passed=not stopped)
        return dict(status=status,attempted=len(rows),planned=12,skipped=12-len(rows),
                    orders_passed=orders,dictionary_passed=not stopped,readback=details)
    except (KeyError,IndexError,TypeError,AttributeError,OverflowError) as exc:
        raise ValueError("Malformed K16 summary") from exc


def _read_state(obj,width,prompt):
    """Recompute logical roots from the recorded hashes, without raw KV."""
    checkpoint = D["K"]["CHECKPOINT"]
    roots = []
    for mark,n in (("prefill",32704),("final",32767)):
        planes = obj[mark]["planes"]
        need(type(planes) is list and len(set(planes))==len(planes)==240 and all(map(stamp,planes)),"Plane count")
        header = f"oscilla-kv-v1|{checkpoint}|{prompt}|32704|{n}|40|8|4|{width}|64\nroot\n"
        roots.append(digest((header+"\n".join(planes)+"\n").encode()))
        expect(obj[mark],active_tokens=n,active_bytes=n*(48640 if width==32 else 53760),sha256=roots[-1])
    expect(obj,profile=f"k{width}",key=width,value=64,pitch=33792,checkpoint=checkpoint,
           prompt_sha256=prompt,prefix_after_decode=roots[0])
    return roots


def planes(data,plan,doc,pin,evidence,stopped):
    """Additional sealed-file checks. Primary tokenizer and process replay are still mandatory."""
    try:
        report = validate(plan,doc,pin,evidence,stopped)
        root = Path(data)
        need(root.is_dir() and not root.is_symlink(),"Missing records")
        files = {f.name:digest(read(f)) for f in root.iterdir()}
        need(digest(encode(files))==evidence and files["plan.json"]==pin,"Evidence manifest")
        used,previous,raw = {"plan.json"},pin,[]
        def load(filename):
            used.add(filename)
            return parse(read(root/filename,files[filename]))
        for i,r in enumerate(doc["cases"]):
            base = f"{i:02}."
            need(same(load(base+"attempt.json"),dict(index=i,plan=pin,previous=previous)),"Attempt")
            if "token_ids" not in r:
                if "phase" in r:
                    need(same(load(base+"failure.json"),dict(phase=r["phase"],code=r["failures"][0])),"Failure code")
                continue
            x,t = load(base+"result.json"),load(base+"trace.json")
            need(set(x)==S["g"]["STANDARD"]|S["EXTRA"]|{"kv_group_size"},"Result fields")
            expect(t,index=i,previous_sha256=previous,binary_sha256=doc["binary"],command=plan["jobs"][i]["command"],
                   elapsed_s=r["elapsed_s"],before=r["before"],sampled_peak_bytes=r["peak_bytes"],swapouts=0,
                   power_start="AC Power",power_end="AC Power",exit_poll=bool(r["exit_misses"]))
            need(len(t["samples"])==r["samples"] and len(t["missed"])==r["exit_misses"],"Sample count")
            times = [0]+[item["seconds"] for item in t["samples"]]+t["missed"]+[t["elapsed_s"]]
            gaps = [b-a for a,b in zip(times,times[1:])]
            need(min(gaps)>=0 and round(max(gaps)*1e9)==r["max_gap_ns"],"Poll times")
            previous = files[base+"trace.json"]
            expect(x,**{k:r[k] for k in ("token_ids","ttft_s","first_text_s","resident_bytes",
                                         "phys_footprint_peak_bytes","callback_ns")})
            st,p = r["state"],x["recall_probe"]
            roots = _read_state(x["active_kv"],r["key_group"],r["prompt_sha256"])
            expect(st,prefill_sha256=roots[0],final_sha256=roots[1])
            expect(p,**st["operand_samples"],prefill_order=st["prefill_order"],
                   mlx_prefill_peak_bytes=r["mlx_prefill_peak_bytes"])
            if r["mode"]=="shadow":
                a = p["canonical_k32"]
                _read_state(a,32,r["prompt_sha256"])
                expect(st,canonical_match=same(a,raw[-1]["result"]["active_kv"]))
            raw.append(dict(index=i,name=r["case"],mode=r["mode"],stage=doc["stage"],prompt_sha256=r["prompt_sha256"],
                binary=doc["binary"],assisted=False,supplied_history=False,foreign_markers=[],authenticated=True,
                failures=[],result=x,original_audit=S["audit"](r),elapsed_ns=round(r["elapsed_s"]*1e9),
                power=r["power"],swapouts=r["swapouts"],unconfirmed_misses=0,sampled_peak_bytes=r["peak_bytes"],
                max_gap_ns=r["max_gap_ns"],samples=r["samples"]))
            # The signed report drops the partition count, raw planes and the 63 feedback words.
            # Replay those checks from the exact raw receipt in addition to the numeric audit.
            try:
                result = D["verify"](raw[-1],source()[0].refs[r["case"]],i,raw)
            except ValueError as exc:
                code = "memory" if str(exc)=="resource hold" else S["HOLDS"].get(str(exc))
                need(code is not None and r["failures"]==[code] and r["quality"] is None,"Raw hold")
            else:
                expect(r,quality=result,failures=result["holds"])
        need(used==set(files),"Unregistered record")
        return report
    except (KeyError,IndexError,TypeError,AttributeError,OverflowError) as exc:
        raise ValueError("Malformed K16 receipt") from exc


def view(name,doc,link,table):
    need(type(name) is str and re.fullmatch("[a-z0-9][a-z0-9-]{0,62}",name),"Study label")
    ctx,prior = source()
    plan = ctx.plan({"k32":doc["binary"]})
    out = validate(plan,doc,doc["plan_sha256"],doc["evidence_sha256"],not doc["complete"])
    rows = doc["cases"]
    by_index = {d["index"]:d for d in out["readback"]}
    def summary(i):
        if i>=len(rows):
            return "Skipped"
        if i not in by_index:
            return "No score"
        d,r = by_index[i],rows[i]
        raw = str(d["raw"]) if d["raw"] is not None else "?"
        stop = "stop "+str(r["visible_ids"]) if d["stopped"] else "cap"
        return f'{d["official"]}/8 · {raw}/8 · {stop}'+(" · exact" if d["exact_stopped"] else "")
    lines = []
    for j,k in enumerate(CASES):
        i = 3*j
        group = rows[i:i+3]
        outcome = "Skipped" if not group else "All checks passed"
        if group and group[-1]["failures"]:
            outcome = ", ".join(x.replace("_"," ") for x in group[-1]["failures"])
        delta = "—"
        if i+2 in by_index:
            d = by_index[i+2]
            first = d["first_difference_through_stop"]
            delta = ("Same through stop" if first is None else f"First change at {first}")
            delta += f' · {d["forced_tail_changes"]} after both stops'
            lost = group[2]["changes"]["fields"]["lost"]
            if lost:
                outcome += " · lost "+", ".join(lost)
        old = prior[k]
        lines.append([escape(x) for x in (TITLES[j],f'{old["correct_positions"]}/8 · stop {old["visible_ids"]}',
                                        summary(i),summary(i+1),summary(i+2),delta,outcome)])
    heading = {"hold":"Verification stopped","scored_negative":"The answer failed the recovery rule",
               "resource_hold":"A resource guard stopped the run",
               "all_seen_checks":"All four previously scored questions passed"}[out["status"]]
    return ('<h3>Sixteen-channel key groups</h3><p><strong>'+heading+'</strong> · '
            +f'{out["attempted"]} of 12 attempts · {out["skipped"]} skipped</p>'
            +table(["Question","Published K32","Stock","Shadow","Split K16","Split vs stock","Outcome"],lines,
                   "Three orders of one logbook and a separate dictionary. Each trial shows official then literal slot scores.")
            +'<p>Indices start at zero. Only the answer before the first stop earns credit. The two controls require '
             'all 64 IDs. Historical cache roots exist for the logbook. The dictionary uses a fresh stock reference. '
             'This test cannot establish speed or deployment eligibility. '+link(name,"View replay")+'</p>')
