"""Read-only explanation and linked decision for the pinned K32-02 study.

Inputs are *already replayed* ProjectOutcomes bank entries. No prompt generator,
answer key file, runner, model, reserved data loader or device API is imported.
"""
from hashlib import sha256
import json
import math
import random
import re
from statistics import mean,median

PLAN = "da3677a94585ccdd188c5159dc19643c110428b5cbf3a977a5e3f9b270449d10"
EVIDENCE = "ed4ac870c7ed7b1753d124b7f8c05eb6dbac3fe9561593b44a933926e150421b"
REPORT = "dc6b05ce96b42ef14dead9a7ea8bcf234dc64442cfb2c2860052a71713058f6b"
TRACES = "49cd1b48a6a2d50b62bef06ade16db6ca9b4fc860967583b0727f2c291891c88"
INTERVALS = "4efaba1e05784dd77f4d608cc38d56485b3bfa8644053a51deeb699f9385e1ab"
BINARY = "4f8e9977a8daf747fc7d68056ddd5db63437bb22fa956e40957077dfeadabefb"
BASELINES = {8192:"05cc02989f4260066170adb39bb6a392f93e4ca114257f19cb8d2f5f3baddb77",
             32704:"7cc157613709007b0c0d91db98203bc9ae09d4c9abc50eebe0f3acfd5ec6ad00"}
ROLES = ("control","candidate")
METRICS = ("ttft_s","forced_completion_s")
GROUPS = {"key":32,"value":64}
CASES = ("baseline","baseline","agent_b","held_out_dictionary","held_out_logbook",
         "archive_dictionary","archive_logbook","agent_a","chat")
# These four seeds are from the older, already answered wording study.
SEEDS = {"archive_dictionary":523649717,"archive_logbook":523649910,
         "held_out_dictionary":731938404,"held_out_logbook":731938597}
STATIONS = ("Alder","Birch","Cedar","Elm","Hazel","Maple","Oak","Pine")


def require(ok,why):
    if not ok:
        raise ValueError(why)


def digest(obj):
    raw=json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
    return sha256((raw+"\n").encode()).hexdigest()


def pin(h):
    return type(h) is str and h!="0"*64 and bool(re.fullmatch(r"[0-9a-f]{64}",h))


def positive(x):
    return type(x) in (float,int) and math.isfinite(x) and x>0


def intervals(plan,traces):
    """Use the original 18 trace objects in chronological index order."""
    require(digest(plan)==PLAN and digest(traces)==TRACES,"expected pinned K32-02 plan and traces")
    origin=[]
    finish=[]
    for i,(job,t) in enumerate(zip(plan["jobs"],traces,strict=True)):
        require(t["index"]==i==job["index"] and t["command"]==job["command"] and
                t["binary_sha256"]==plan["registered_cli"][str(job["group"])],"trace identity")
        origin.append(t["spawn_ns"])
        require(not i or origin[-1]>finish[-1],"overlapping processes")
        finish.append(origin[-1]+round(1e9*t["wall_s"]))
    gaps=[(a-b)/1e9 for a,b in zip(origin[1::2],finish[::2],strict=True)]
    long=gaps[1:]
    return dict(pair_gaps_s=gaps,span_s=(finish[-1]-origin[0])/1e9,
                long=dict(min_s=min(long),median_s=median(long),max_s=max(long),
                          over_60s=sum(x>60 for x in long),span_s=(finish[-1]-origin[2])/1e9),
                poll_attempts=sum(x["attempted"] for x in traces),
                exit_misses=sum(x["exit_poll"] for x in traces))


def field_order(name):
    if name not in SEEDS:
        return ("early","middle","late","private")
    rng=random.Random(SEEDS[name])
    rng.sample(range(100000,1000000),8)
    return tuple(STATIONS[j] for j in rng.sample(range(8),8))


def decompose(name,row):
    """Retain the official alignment. Two additional views never grant credit."""
    order=field_order(name)
    target=row["expected"]
    require(set(order)==set(target) and len(set(target.values()))==len(order)
            and all(re.fullmatch("[0-9]{6}",x) for x in target.values()),"field identities")
    text=row["visible_text"].strip()
    all_runs=re.findall(r"\d+",text)
    extracted=re.findall(r"(?<!\d)\d{6}(?!\d)",text)
    ordered=[target[k] for k in order]
    known=set(extracted)
    slots=[]
    for i,k in enumerate(order):
        raw=all_runs[i] if i<len(all_runs) else ""
        slots.append(dict(slot=i+1,label=k,frozen=i<len(extracted) and extracted[i]==target[k],
                          raw_slot=raw==target[k],raw_width=len(raw),anywhere=target[k] in known,
                          raw_source_slot=ordered.index(raw)+1 if raw in ordered else None))
    frozen={v["label"]:v["frozen"] for v in slots}
    raw={v["label"]:v["raw_slot"] for v in slots}
    end,stop=row["visible_ids"],row["stop_id"]
    require(type(end) is int and 0<=end<=64 and
            (stop in (151643,151645) if end<64 else stop is None) and
            row["stopped"] is (end<64) and row["reached_limit"] is (end==64),"stop boundary")
    exact=text.split()==ordered
    shape=len(text.split())==len(order) and all(re.fullmatch("[0-9]{6}",x) for x in text.split())
    require(frozen==row["fields"] and raw==row["raw_slot_correct"] and all_runs==row["raw_runs"]
            and row["correct_positions"]==sum(frozen.values()) and row["exact"] is exact
            and row["format_ok"] is shape and row["visible"] is bool(text),"changed primary grade")
    return dict(fields=len(ordered),frozen=sum(frozen.values()),raw_slot=sum(raw.values()),
                anywhere=sum(v["anywhere"] for v in slots),exact=exact,well_formed=shape,
                visible_ids=end,stopped=end<64,stop_id=stop,stop_ordinal=end+1 if end<64 else None,
                malformed_runs=sum(len(x)!=6 for x in all_runs),slots=slots)


def clock(row,key):
    first,rate=row["ttft_s"],row["decode_tps"]
    require(positive(first) and positive(rate) and positive(row["forced_completion_s"]),"invalid clock")
    last=first+63/rate
    require(math.isclose(row["forced_completion_s"],last,rel_tol=1e-12,abs_tol=1e-9),"ID 64 clock drift")
    return first if key=="ttft_s" else last


def paired(observations):
    control,candidate=zip(*[(x,y) for _,_,x,y in observations],strict=True)
    differences=[y-x for x,y in zip(control,candidate,strict=True)]
    return dict(control_mean=mean(control),candidate_mean=mean(candidate),pairs=len(control),
                wins=sum(v<0 for v in differences),median_delta_s=median(differences),
                delta_pct=100*(mean(candidate)/mean(control)-1))


def timing(rows,key):
    obs=[(r["name"],r["first"],r["control"][key],r["candidate"][key]) for r in rows]
    total=paired(obs)
    orders={f"{arm}_first":paired([v for v in obs if v[1]==arm]) for arm in ROLES
            if any(v[1]==arm for v in obs)}
    leave={o[0]:paired(obs[:i]+obs[i+1:])["delta_pct"] for i,o in enumerate(obs)} if len(obs)>1 else {}
    return dict(total,by_order=orders,leave_one_out=leave,leave_one_min_pct=min(leave.values(),default=None),
                leave_one_max_pct=max(leave.values(),default=None))


def breakdown(screen,gaps=None):
    rows=[]
    for i,pair in enumerate(screen["pairs"]):
        n=8192 if not i else 32704
        name=CASES[i]
        require((n,name)==(pair["n"],pair["name"]) and pair["control"]["expected"]==pair["candidate"]["expected"],
                "case identity")
        result=dict(n=n,name=name,first="control" if i%4 in (0,1) else "candidate",
                    first_changed_index=pair["first_changed_index"],different_ids=pair["different_ids"],
                    gains=list(pair["gained"]),losses=list(pair["lost"]),
                    gap_s=gaps["pair_gaps_s"][i] if gaps else None)
        for k in ROLES:
            row=pair[k]
            result[k]=dict(decompose(name,row),**{m:clock(row,m) for m in METRICS})
        rows.append(result)
    require(len(rows)==9,"missing first-order pairs")
    def summarize(part):
        out={}
        for k in ROLES:
            out[k]=dict(prompts=len(part),**{metric:sum(r[k][metric] for r in part)
                        for metric in ("fields","frozen","raw_slot","anywhere","exact","stopped",
                                       "well_formed","malformed_runs")})
        out["different_ids"]=sum(r["different_ids"] for r in part)
        out["forced_ids"]=len(part)*64
        out.update({m:timing(part,m) for m in METRICS})
        return out
    return dict(short=summarize(rows[:1]),long=summarize(rows[1:]),cases=rows,intervals=gaps)


def matches(r,ref):
    return r["plan_sha256"]==ref["plan"] and r["evidence_sha256"]==ref["evidence"]


def complete(r,n):
    return (pin(r["plan_sha256"]) and pin(r["evidence_sha256"]) and
            r["complete"] is True and r.get("partial",False) is False and
            r["failures"]==[] and r["pending_indices"]==[] and r["processes"]==n)


def valid_row(row):
    for m in METRICS:
        require(positive(clock(row,m)),"bad measured interval")
    end=row["visible_ids"]
    return (pin(row["predictions_sha256"]) and type(end) is int and 0<=end<=64 and
            positive(row["sampled_peak_gib"]) and row["sampled_peak_gib"]<12 and
            type(row["samples"]) is int and row["samples"]>=2 and
            (row["foreign_markers"]==[] or row["foreign_markers"] is False) and
            all(type(row[k]) is bool for k in ("exact","format_ok","visible")) and
            row["stopped"] is (end<64) and row["reached_limit"] is (end==64) and
            (row["stop_id"] in (151643,151645) if row["stopped"] else row["stop_id"] is None))


def no_loss(pair):
    left,right=pair["control"],pair["candidate"]
    require(valid_row(left) and valid_row(right),"invalid observation")
    if not left["expected"] or left["expected"]!=right["expected"] or any(
            pair[k]!=[] for k in ("lost","raw_slot_losses","lost_checks")):
        return False
    for row in (left,right):
        if any(type(value) is not bool for k in ("fields","raw_slot_correct") for value in row[k].values()):
            return False
        if row["correct_positions"]!=sum(row["fields"].values()):
            return False
        if row["exact"] and not (all(row["fields"].values()) and row["format_ok"] and row["visible"]):
            return False
    for k in ("fields","raw_slot_correct"):
        if set(left[k])!=set(left["expected"]) or set(left[k])!=set(right[k]):
            return False
        if any(ok and not right[k][field] for field,ok in left[k].items()):
            return False
    return all(not left[k] or right[k] for k in ("exact","visible","format_ok","stopped"))


def seen(r):
    pairs=r["pairs"]
    return (complete(r,18) and r["group_sizes"]==GROUPS and r["eligible_for_unseen"] is True and
            r["archive_long_control_ids_verified"]==512 and len(pairs)==9 and
            all((p["n"],p["name"])==(8192 if i==0 else 32704,CASES[i]) and
                p["control"]["group"]==64 and p["candidate"]["group"]=="k32" and no_loss(p)
                for i,p in enumerate(pairs)) and
            any(p["candidate"]["correct_positions"]>p["control"]["correct_positions"] or
                (p["candidate"]["exact"] and not p["control"]["exact"]) for p in pairs[1:]))


def clocks_hold(pairs,metric):
    return bool(pairs) and mean(clock(x["candidate"],metric) for x in pairs)<=mean(
        clock(x["control"],metric) for x in pairs)


def repeat(initial,r):
    require(matches(initial,dict(plan=r["first_plan"],evidence=r["first_evidence"])) and
            seen(r) and r["forced_ids_checked_against_first"]==1152 and
            r["repeat_screen_passed"] is True and r["no_mean_loss_either_size_in_both_orders"] is True and
            r["no_mean_loss_either_size"] is True,"reverse registration or timing")
    for p,q in zip(initial["pairs"],r["pairs"],strict=True):
        for arm in ROLES:
            require(p[arm]["predictions_sha256"]==q[arm]["predictions_sha256"],"repeat predictions")
    return all(clocks_hold(r["pairs"][part],m) for part in (slice(0,1),slice(1,None)) for m in METRICS)


def active(initial,r):
    require(matches(initial,r["prior"]) and r["prior"]["executable"]==BINARY and
            r["prior"]["rows_bound"]==18 and r["prior"]["rows_replayed"]==[0,1,2,3] and
            pin(r["executable"]) and r["executable"]!=BINARY and
            r["groups"]==GROUPS and r["profile"]=="k32" and r["same_profile_repeatable"] is True and
            pin(r["plan_sha256"]) and pin(r["evidence_sha256"]) and r["failures"]==[] and
            r["partial"] is False and r["processes"]==len(r["rows"])==4,"cache registration")
    first={}
    for i,(n,row) in enumerate(zip((8192,32704,32704,8192),r["rows"],strict=True)):
        k=int(n==32704)
        ids=initial["pairs"][k]["candidate"]["predictions_sha256"]
        require(row["index"]==i and row["repeat"] is (n in first) and
                row["length"]==row["prompt_rows"]==n and row["final_rows"]==n+63 and
                row["active_bytes"]==(n+63)*48640 and row["prompt_sha256"]==BASELINES[n] and
                row["ids_sha256"]==ids==row["prior"]["ids"] and row["prior"]["index"]==1+2*k and
                row["first_changed_id"] is None and row["samples"]>=2 and
                positive(row["sampled_peak_gib"]) and row["sampled_peak_gib"]<12,"cache trial")
        hashes=row["prefill_sha256"],row["final_sha256"]
        require(all(pin(h) for h in hashes) and hashes[0]!=hashes[1] and first.setdefault(n,hashes)==hashes,
                "cache repeat mismatch")
    return True


def diagnostic(initial,r,controls):
    link=r["qualification"]
    require(set(link)=={"seen","diagnostic"} and matches(initial,link["seen"]) and
            link["seen"]["profile"]=="k32" and matches(controls,link["diagnostic"]) and
            pin(link["diagnostic"]["g64"]) and controls["qualification"]=={} and
            controls["phase"]==r["phase"]=="diagnostic" and complete(controls,16) and
            controls["pairs"]==[] and complete(r,32) and r["paired_quality_preserved"] is True,
            "diagnostic lineage")
    pairs=r["pairs"]
    old={v["name"]:v for v in controls["rows"]}
    fresh={(v["name"],v["group"]):v for v in r["rows"]}
    require(len(old)==len(controls["rows"])==len(pairs)==16 and len(fresh)==len(r["rows"])==32,
            "incomplete matched panel")
    cells={d:set() for d in range(4)}
    targets={}
    used=set()
    for pair in pairs:
        a,b=pair["control"],pair["candidate"]
        name=a["name"]
        require(name==pair["name"]==b["name"] and pair["n"]==32704 and name not in used and
                fresh[name,"g64"]==a and fresh[name,"k32"]==b and old[name]["group"]=="g64" and
                all(old[name][k]==a[k] for k in ("predictions_sha256","kind","document","position",
                    "expected","fields","exact","format_ok","raw_slot_correct","visible_ids","stop_id")) and
                valid_row(old[name]) and
                a["kind"]==b["kind"]=="single" and a["document"]==b["document"] and
                a["position"]==b["position"] and no_loss(pair),"diagnostic mismatch")
        used.add(name)
        label,=a["fields"]
        target=a["expected"][label]
        require(targets.setdefault(a["document"],target)==target,"changed question target")
        cells[a["document"]].add((a["position"],label))
    require(len(set(targets.values()))==4 and
            all(v=={(p,k) for p in (14050,18138) for k in ("Elm","Ash")} for v in cells.values()),
            "unbalanced diagnostic cells")
    return (sum(p["candidate"]["exact"] for p in pairs)>sum(p["control"]["exact"] for p in pairs)
            and all(clocks_hold(pairs,m) for m in METRICS))


def attempt(fn):
    try:
        return bool(fn())
    except (KeyError,ValueError,TypeError,IndexError,ArithmeticError,AttributeError):
        return False


def linked_decision(initial,entries):
    """Screen dependencies only. A favorable result never launches an evaluation."""
    checks={}
    blockers=[]
    linked={}
    def gate(key,fn,why):
        checks[key]=attempt(fn)
        if not checks[key]:
            blockers.append(why)
    def one(kind,key,selector):
        found=[(name,r) for name,(k,_,r) in entries.items() if k==kind and selector(r)]
        require(len(found)==1,"missing or ambiguous prerequisite")
        name,r=found[0]
        linked[key]=dict(study=name,plan=r["plan_sha256"],evidence=r["evidence_sha256"])
        return r
    def same_parent(ref):
        return ref.get("plan")==initial["plan_sha256"] or ref.get("evidence")==initial["evidence_sha256"]
    def get_repeat():
        r=one("repeat","reverse",lambda x:same_parent(dict(plan=x.get("first_plan"),
                                                           evidence=x.get("first_evidence"))))
        return repeat(initial,r)
    def get_cache():
        return active(initial,one("active-kv","active",lambda x:same_parent(x.get("prior",{}))))
    def get_diagnostic():
        r=one("panel","diagnostic",lambda x:x["phase"]=="diagnostic" and
              same_parent(x.get("qualification",{}).get("seen",{})))
        control=one("panel","controls",lambda y:y["phase"]=="diagnostic" and
                    matches(y,r["qualification"]["diagnostic"]))
        return diagnostic(initial,r,control)
    gate("seen_quality",lambda:seen(initial),"The complete seen quality screen has not passed.")
    for size,label,part in [("8k","8K",slice(0,1)),("32k","32K",slice(1,None))]:
        for m,text in zip(METRICS,("first-ID time","64-ID completion time")):
            gate("initial_"+size+"_"+m,lambda:clocks_hold(initial["pairs"][part],m),
                 f"Initial {label} mean {text} exceeds the control or is unavailable.")
    gate("reverse",get_repeat,"A matching reverse-order repeat must reproduce the IDs and pass both timing checks at both sizes.")
    gate("active",get_cache,"Matching fresh K32 cache audits must pass at both sizes.")
    gate("diagnostic",get_diagnostic,"The linked 16-pair diagnostic must improve strict answers without a loss and pass both timing checks.")
    gate("unused",lambda:all(k!="panel" or r["phase"]=="diagnostic" for k,_,r in entries.values()),
         "A confirmation study is present or the panel phase is unknown.")
    return dict(checks=checks,linked=linked,blockers=blockers,confirmation_ready=not blockers,release_qualified=False)


def review(bank):
    """Pass the trusted post-replay bank mapping name to (kind, summary, report)."""
    matches_seen=[(key,summary,r) for key,(kind,summary,r) in bank.items()
                  if kind=="selective" and r.get("plan_sha256")==PLAN]
    if not matches_seen:
        return dict(observed=False,decision=dict(checks={},linked={},blockers=["K32-02 is absent."],
                                                confirmation_ready=False,release_qualified=False))
    require(len(matches_seen)==1,"ambiguous K32-02 study")
    name,summary,initial=matches_seen[0]
    require(digest(initial)==REPORT and initial["evidence_sha256"]==EVIDENCE,"changed K32-02 report")
    gaps=summary.get("recovery_intervals")
    if gaps is not None:
        require(digest(gaps)==INTERVALS,"changed interval observations")
    return dict(observed=True,study=name,plan=PLAN,evidence=EVIDENCE,
                **breakdown(initial,gaps),decision=linked_decision(initial,bank))
