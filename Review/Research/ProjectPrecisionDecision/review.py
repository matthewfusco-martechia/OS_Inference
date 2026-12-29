"""Read-only decision ledger over already authenticated, already replayed reports."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy
from statistics import mean

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]/"docs/prefill/project-cycle2/evidence"
HELPER = HERE.parent/"ProjectRecoveryReview/review.py"
if HELPER.resolve()!=HELPER or sha256(HELPER.read_bytes()).hexdigest()!="0b296aab760cce155f09cdebbf7afbbcd03dcb06948ecced2a0ce7c0dde8b6f5":
    raise ValueError("changed recovery helper")
H = runpy.run_path(str(HELPER))
check,pin,digest = (H[k] for k in ("require","pin","digest"))
# Closed public snapshot. Deliberately never glob the evidence tree or read any panel manifest.
PUBLIC = {
    "k32-02":("selective",H["REPORT"]),
    "panel-01":("panel","877c41305b6bf0fc8a958fd6a3ee80a52f8c14cf46b546f88084d019a917d175"),
    "order-01":("list-order","435204c687c9fe3b87193452433836ea941a341de5072dbee9ba53e831eedd04"),
    "fast-k32-01":("fast-k32","478bd0e6a602a6e79ab4bad30a2450a7d7eaf764715408d53e297eace006fda4"),
    "audit-k32-01":("active-kv","bd2fdbf6d51d8785fd8619c00e30e8514a8fcb0849effb52f4752e5a6ade4b5f"),
}
G64 = "93cb6c4c7654ff2a2481c9c7279c6effca8653dec80f1ddaacc279c51f003122"
CELL = "E0 A0 A1 E1 A0 E1 E0 A1 E1 A1 A0 E0 A1 E0 E1 A0".split()
STATIONS = H["STATIONS"]
STARTS = {"dictionary":[1000,5242,9809,14050,18616,22858,27424,31665],
          "logbook":[1001,5243,9809,14050,18617,22858,27424,31665]}
METRICS = ("ttft_s","forced_completion_s")
CONDITIONS = ("exact","format_ok","visible","stopped")
ARMS = ("g64","k32")


def public_bank():
    bank = {}
    for name,(kind,expected) in PUBLIC.items():
        p = BASE/name/"verified.json"
        check(p.resolve()==p and p.is_file() and p.stat().st_size<2**21,"missing published report")
        r = json.loads(p.read_bytes())
        check(digest(r)==expected,"changed published report")
        bank[name]=(kind,{},r)
    return bank


def identity(r):
    p,e = r["plan_sha256"],r["evidence_sha256"]
    check(pin(p) and pin(e) and p!=e and r["release_qualified"] is False,"plan or evidence")
    return dict(plan=p,evidence=e)


def delta(left,right):
    return ("gained" if right else "lost") if left!=right else ("retained" if left else "still_wrong")


def transition(before,after):
    slots = []
    for a,b in zip(before,after,strict=True):
        check(a["slot"]==b["slot"] and a["label"]==b["label"],"different request")
        slots.append(dict(field=a["label"],slot=a["slot"],
                          **{k:delta(a[k],b[k]) for k in ("frozen","raw_slot","anywhere")}))
    return slots


def seen(screen):
    check(digest(screen)==H["REPORT"] and H["seen"](screen),"K32-02 anchor")
    out = []
    for i,p in enumerate(screen["pairs"]):
        name = p["name"]
        category = name.split("_")[-1] if name in H["SEEDS"] else "project"
        a,b = [H["decompose"](name,p[k]) for k in H["ROLES"]]
        slots = transition(a["slots"],b["slots"])
        for x in slots:
            x["position"] = STARTS[category][STATIONS.index(x["field"])] if category in STARTS else None
        out.append(dict(name=name,n=p["n"],kind=category,first=ARMS[int(i%4>=2)],
                        positions=slots,strict=delta(a["exact"],b["exact"]),
                        fields=[a["frozen"],b["frozen"]],stop_indices=[x["visible_ids"] if x["stopped"] else None
                                                                    for x in (a,b)],
                        first_changed_index=p["first_changed_index"],different_ids=p["different_ids"],
                        through_stop_same=p["different_before_either_stop"]==0 and
                           a["visible_ids"]==b["visible_ids"] and a["stop_id"]==b["stop_id"]))
    classes = {}
    for label in ("project","dictionary","logbook"):
        part = [r for r in out[1:] if r["kind"]==label]
        classes[label] = dict(requests=len(part),requested_fields=sum(len(r["positions"]) for r in part),
            **{k:{d:sum(x[k]==d for r in part for x in r["positions"])
                  for d in ("gained","lost","still_wrong","retained")} for k in ("frozen","raw_slot","anywhere")})
    return dict(rows=out,long_classes=classes,
                through_stop_same=sum(r["through_stop_same"] for r in out),
                forced_equal=sum(r["different_ids"]==0 for r in out),
                by_size={str(n):dict(clock_delta_pct={key:100*(mean(p["candidate"][key] for p in part)/
                         mean(p["control"][key] for p in part)-1) for key in METRICS},
                         fields=[sum(p[arm]["correct_positions"] for p in part) for arm in H["ROLES"]],
                         exact=[sum(p[arm]["exact"] for p in part) for arm in H["ROLES"]])
                         for n,part in ((8192,screen["pairs"][:1]),(32704,screen["pairs"][1:]))})


def orders(doc,screen):
    check(digest(doc)==PUBLIC["order-01"][1],"changed order control")
    rows = []
    for i in (0,2,4):
        pair = doc["cases"][i:i+2]
        a,b = sorted(pair,key=lambda x:x["arm"])
        if not i:
            for r,role in zip((a,b),H["ROLES"],strict=True):
                check(r["predictions_sha256"]==screen["pairs"][6][role]["predictions_sha256"],"order anchor")
        items = []
        for key in sorted(a["slots"],key=lambda k:a["slots"][k]["slot"]):
            x,y = (r["slots"][key] for r in (a,b))
            items.append(dict(field=key,slot=x["slot"],position=STARTS["logbook"][STATIONS.index(key)],
                              frozen=delta(x["official"],y["official"]),raw_slot=delta(x["raw_slot"],y["raw_slot"]),
                              anywhere=delta(x["anywhere"],y["anywhere"]),k32_observed=y["observed"],
                              k32_source=y["source"]))
        rows.append(dict(name=a["name"],first=pair[0]["arm"],positions=items,already_counted_in_screen=i==0,
                         strict=[a["exact"],b["exact"]],correct=[a["correct_positions"],b["correct_positions"]],
                         stop_indices=[r["visible_ids"] if r["stop"] is not None else None for r in (a,b)]))
    return rows


def panel_score(row,original,label):
    # Same singleton scorer as the registered panel, using the retained pre-stop text.
    text = row["visible_text"]
    expected = original["expected"][label]
    runs = re.findall(r"\d+",text)
    codes = re.findall(r"(?<!\d)\d{6}(?!\d)",text)
    exact = text.split()==[expected]
    end = row["visible_ids"]
    score = dict(visible=bool(text.strip()),raw_runs=runs,exact=exact,stopped=end<64,
                 reached_limit=end==64,correct_positions=int(codes[:1]==[expected]),
                 format_ok=bool(re.fullmatch("[0-9]{6}",text.strip())),fields={label:codes[:1]==[expected]},
                 raw_slot_correct={label:runs[:1]==[expected]})
    check(type(end) is int and 0<=end<=64 and pin(row["predictions_sha256"]) and
          (row["stop_id"] in (151643,151645) if end<64 else row["stop_id"] is None) and
          all(row[k]==original[k] for k in ("document","name","kind","expected","position")) and
          digest(score)==digest({k:row[k] for k in score}),"singleton score or identity")
    check(row["details"]["station"]==label and row["details"]["visible_ids"]==end and
          row["details"]["position"]==row["position"] and row["details"]["exact"] is exact,"cell metadata")
    for k in METRICS:
        H["clock"](row,k)
    check(type(row["foreign_markers"]) is bool and H["positive"](row["sampled_peak_gib"]) and
          row["samples"]>=2,"missing safety observation")


def panel(control,doc=None):
    """Reprice every measured pair in dispatch order, even if the last one ends the panel."""
    check(digest(control)==PUBLIC["panel-01"][1],"standalone G64 control")
    if doc is not None:
        check(doc["phase"]=="diagnostic","diagnostics only")
    rows = doc["rows"] if doc else []
    if doc is not None:
        identity(doc)
        check(doc["phase"]=="diagnostic" and doc["qualification"]==dict(
              seen=dict(plan=H["PLAN"],evidence=H["EVIDENCE"],profile="k32"),
              diagnostic=dict(identity(control),g64=G64)) and 0<len(rows)<=32 and
              len(rows)==doc["processes"] and doc["pending_indices"]==list(range(len(rows),32)) and
              len(doc["pairs"])==len(rows)//2,"diagnostic linkage or coverage")
    cells,issues,valid = [],[],[]
    for i,(anchor,code) in enumerate(zip(control["rows"],CELL,strict=True)):
        label = "Elm" if code[0]=="E" else "Ash"
        pos = (14050,18138)[int(code[1])]
        group = ARMS if i%4 in (0,3) else ARMS[::-1]
        entry = dict(i=i,document=i//4,label=label,position=pos,first=group[0],
                     original_g64_exact=anchor["exact"],original_error=anchor["details"]["kind"],
                     attempted=[],unattempted=list(group),status="unattempted")
        cells.append(entry)
        sample = rows[2*i:2*i+2]
        unsafe = False
        for j,r in enumerate(sample):
            check(r["group"]==group[j],"wrong panel order")
            panel_score(r,anchor,label)
            if r["group"]=="g64":
                check(all(r[k]==anchor[k] for k in ("predictions_sha256","visible_text","visible_ids","stop_id",
                          "details","exact","raw_slot_correct","fields")),"G64 failed to reproduce 64 IDs or score")
            entry["attempted"].append(r["group"])
            entry["unattempted"].remove(r["group"])
            entry["status"]="unpaired"
            if r["sampled_peak_gib"]>=12 or r["foreign_markers"]:
                unsafe=True
                check(2*i+j==len(rows)-1,"continued after resource or privacy failure")
                issues.append(dict(name=r["name"],group=r["group"],memory=r["sampled_peak_gib"]>=12,
                                   privacy=r["foreign_markers"]))
                entry["status"]="unsafe"
        if len(sample)!=2:
            continue
        pair = doc["pairs"][i]
        a,b = sorted(sample,key=lambda r:r["group"])
        check(pair["name"]==a["name"] and pair["n"]==32704 and
              digest(pair["control"])==digest(a) and digest(pair["candidate"])==digest(b),"unpaired result")
        checks = [k for k in CONDITIONS if a[k] and not b[k]]
        gain = [label] if not a["fields"][label] and b["fields"][label] else []
        loss = [label] if a["fields"][label] and not b["fields"][label] else []
        raw_loss = [label] if a["raw_slot_correct"][label] and not b["raw_slot_correct"][label] else []
        veto = bool(loss or raw_loss or checks)
        same = a["predictions_sha256"]==b["predictions_sha256"]
        first = pair["first_changed_index"]
        changes = pair["different_ids"]
        check(type(changes) is int and (first is None and changes==0 if same else
              type(first) is int and 0<=first<64 and 1<=changes<=64-first),"impossible panel difference")
        if same or first>min(a["visible_ids"],b["visible_ids"]):
            check(all(a[k]==b[k] for k in ("visible_text","visible_ids","stop_id")),
                  "visible drift after identical prefix")
        check(pair["lost"]==loss and pair["gained"]==gain and pair["raw_slot_losses"]==raw_loss and
              pair["lost_checks"]==checks and pair["strict_loss"] is ("exact" in checks) and
              pair["strict_gain"] is (not a["exact"] and b["exact"]) and pair["same_forced_ids"] is same and
              (pair["different_ids"]==0) is same and (pair["first_changed_index"] is None) is same,
              "panel change accounting")
        if veto:
            check(2*i+2==len(rows),"continued after quality veto")
            issues.append(dict(name=a["name"],quality_loss=True))
        if unsafe:
            continue
        valid.append(pair)
        entry.update(status="compared",k32_exact=b["exact"],strict=delta(a["exact"],b["exact"]),
                     correct_stop=[r["exact"] and r["stopped"] for r in (a,b)],
                     raw_slot=delta(a["raw_slot_correct"][label],b["raw_slot_correct"][label]),
                     field=delta(a["fields"][label],b["fields"][label]),lost_checks=checks,raw_loss=bool(raw_loss),
                     k32_error=b["details"]["kind"],forced_equal=same,first_changed_index=pair["first_changed_index"],
                     stop_indices=[r["visible_ids"] if r["stopped"] else None for r in (a,b)],veto=veto)
    passed = len(valid)==16 and not issues
    if doc is not None:
        check(doc["complete"] is passed and doc["paired_quality_preserved"] is passed and
              doc["failures"]==issues and bool(issues)!=passed,"invalid terminal state")
    def tally(part):
        paired = [r for r in part if r["status"]=="compared"]
        return dict(planned=len(part),prior_correct=sum(r["original_g64_exact"] for r in part),
                    compared=len(paired),g64_correct=sum(r["original_g64_exact"] for r in paired),
                    k32_correct=sum(r["k32_exact"] for r in paired),
                    gains=[r["i"] for r in paired if r["strict"]=="gained"],
                    losses=[r["i"] for r in paired if r["strict"]=="lost"],
                    vetoes=[r["i"] for r in paired if r["veto"]])
    total = tally(cells)
    clocks = {key:H["clocks_hold"](valid,key) for key in METRICS} if passed else None
    return dict(status="absent" if doc is None else "complete" if passed else "terminal",
                rows_attempted=len(rows),pending_indices=list(range(len(rows),32)),cells=cells,
                total=total,by_document=[tally(cells[i:i+4]) for i in range(0,16,4)],
                by_cell={k:tally([r for r,c in zip(cells,CELL) if c==k]) for k in sorted(set(CELL))},
                by_label={k:tally([r for r in cells if r["label"]==k]) for k in ("Elm","Ash")},
                by_position={str(k):tally([r for r in cells if r["position"]==k]) for k in (14050,18138)},
                by_first={k:tally([r for r in cells if r["first"]==k]) for k in ARMS},
                complete_documents=sum(all(x["status"]=="compared" for x in cells[i:i+4]) for i in range(0,16,4)),
                failures=issues,clocks_hold=clocks,paired_preserved=passed,
                qualifies_diagnostic=passed and bool(total["gains"]) and all(clocks.values()))


BLOCKS = ("ABDC","BCAD","CDBA","DACB")
CELLS = {"A":("g64","reference"),"B":("g64","packed"),"C":("k32","reference"),"D":("k32","packed")}


def clocks(pairs,key,aggregate=mean):
    """Each pair has base time, alternative time, and whether base ran first."""
    def change(items):
        return 100*(aggregate(y for x,y,f in items)/aggregate(x for x,y,f in items)-1)
    overall = change(pairs)
    by_order = [change([v for v in pairs if v[2] is b]) for b in (True,False)]
    omit = [change(pairs[:i]+pairs[i+1:]) for i in range(len(pairs))]
    return dict(key=key,mean_pct=overall,base_first_pct=by_order[0],alternative_first_pct=by_order[1],
                omissions_pct=omit,worst_pct=max(overall,*by_order,*omit))


def eight(doc,screen,repeat_root=None):
    """Independent cell, active root and order tests. Preserve an unfinished last block."""
    identity(doc)
    check((doc["parent_pin"],doc["parent_evidence"])==(H["PLAN"],H["EVIDENCE"])
          and doc["timing_eligible"] is doc["eligible_for_unseen"] is False and
          doc["original_gate_unchanged"] is True and doc["documents"]==1 and
          (doc["original_first_changed_id"],doc["original_changed_ids"])==(32,32),"8K parent")
    prior = dict(zip(ARMS,(screen["pairs"][0][k] for k in H["ROLES"])))
    for arm,v in prior.items():
        old = doc["original"][arm]
        check(old["score"]["predictions_sha256"]==v["predictions_sha256"] and
              old["ttft_s"]==v["ttft_s"] and old["forced_s"]==v["forced_completion_s"],"old clock or stream")
    schedule = "ABDC"+"".join(BLOCKS)
    rows = doc["cases"]
    check(0<len(rows)<=20 and doc["pending"]==list(range(len(rows),20)),"8K coverage")
    receipts,roots,issues = [],{},[]
    for i,r in enumerate(rows):
        cell = schedule[i]
        arm,mode = CELLS[cell]
        check((r["index"],r["cell"],r["arm"],r["mode"],r["block"],r["name"])==
              (i,cell,arm,mode,i//4,"baseline") and r["audit"] is (i<4),"8K order")
        record = dict(index=i,cell=cell,arm=arm,mode=mode,audit=i<4,failures=r["failures"])
        receipts.append(record)
        if r["failures"]:
            check(i+1==len(rows),"continued after 8K failure")
            issues.append(dict(index=i,codes=r["failures"]))
        if "score" not in r:
            check(r["failures"],"unreported launch")
            record.update(checked=False)
            continue
        v,score = prior[arm],r["score"]
        match = score["predictions_sha256"]==v["predictions_sha256"]
        diff = r["first_changed_id"]
        check(pin(score["predictions_sha256"]) and
              (diff is None if match else type(diff) is int and 0<=diff<64),"changed 8K IDs")
        if match:
            check(all(score[k]==v[k] for k in ("exact","visible_ids","stop_id","fields","correct_positions")),
                  "same IDs but changed score")
        check(r["power"]=="AC Power" and r["swapouts"]==0 and 0<r["peak_bytes"] and
              r["allocated_bytes"]==v["allocated_bytes"] and H["positive"](r["ttft_s"])
              and r["forced_s"]>r["ttft_s"],"8K resources")
        expected = []
        if not match:
            expected.append("anchor_drift")
        if not score["exact"] or not score["diagnostics"]["visible"]:
            expected.append("answer")
        if r["peak_bytes"]>=12<<30:
            expected.append("memory")
        hashes = [r[k+"_sha256"] for k in ("prefill","final","active")]
        if i<4:
            check(all(map(pin,hashes)) and len(set(hashes))==3,"8K audit")
            left = roots.setdefault(arm,hashes)
            for j,k in enumerate(("prefill","final")):
                if left[j]!=hashes[j]:
                    expected.append(k+"_drift")
            if left[:2]==hashes[:2]:
                check(left[2]==hashes[2],"inconsistent complete cache receipt")
        else:
            check(hashes==[None]*3,"audit on timing path")
        check(expected==r["failures"],"8K veto omitted")
        record.update(checked=True,forced_equal=match,exact=score["exact"],stopped=score["stop_id"] is not None,
                      first_changed_index=diff,stop_index=score["visible_ids"] if score["stop_id"] else None)
    complete = len(rows)==20 and not issues
    check(doc["failures"]==issues and doc["complete"] is complete and complete!=bool(issues) and
          (doc["timing_diagnostic"] is None) is (not complete),"nonterminal 8K study")
    root_match = None if "k32" not in roots or repeat_root is None else roots["k32"][:2]==repeat_root
    out = dict(status="complete" if complete else "terminal",observations=receipts,failures=issues,
               unattempted=[dict(index=j,cell=schedule[j]) for j in doc["pending"]],
               timing_blocks_completed=max(0,(len(rows)-len(issues))//4-1),
               k32_matches_independent_8k_cache=root_match,comparisons={},metric_holds=[],
               registered_followup=False,followup_supported=False)
    if not complete:
        return out
    blocks = [{r["cell"]:r for r in rows[i:i+4]} for i in range(4,20,4)]
    for code in ("AB","AC","CD","BD","AD"):
        out["comparisons"][code]={}
        for key in ("ttft_s","forced_s"):
            a,b = code
            trials = [(d[a][key],d[b][key],d[a]["index"]<d[b]["index"]) for d in blocks]
            result = clocks(trials,key,sum)
            worst = result["worst_pct"]
            check(math.isclose(worst,doc["timing_diagnostic"]["comparisons"][code]["clocks"][key]
                               ["worst_mean_delta_pct"],abs_tol=1e-9),"8K sensitivity drift")
            if (code=="CD" and worst>=0) or (code in ("BD","AD") and worst>0):
                out["metric_holds"].append([code,key])
            out["comparisons"][code][key]=result
    warranted = not out["metric_holds"]
    check(doc["timing_diagnostic"]["warrants_follow_up_8k_only"] is warranted,"wrong 8K decision")
    return dict(out,registered_followup=warranted,followup_supported=warranted and root_match is not False)


FAST = ("agent_a","agent_b","archive_logbook","archive_dictionary")


def transfer(doc,screen,fast):
    """Keep every registration distinct, including a launch spent with no verifiable row."""
    identity(doc)
    check(doc["prior"]["plan"]==H["PLAN"] and doc["prior"]["evidence"]==H["EVIDENCE"],"transfer linkage")
    order = ([(name,arm,audit) for audit in (True,False) for j,name in enumerate(FAST)
              for arm in (("reference","native") if bool(j%2)!=audit else ("native","reference"))]
             if fast else [(name,arm,False) for i,name in enumerate(H["CASES"][1:])
                           for arm in (ARMS[::-1] if i%4 in (0,3) else ARMS)])
    rows,spent = doc["rows"],doc["attempts"]
    check(1<=spent<=16 and doc["processes"]==len(rows) in (spent,spent-1)
          and len(doc["pairs"])==len(rows)//2,"transfer coverage")
    complete = len(rows)==16 and not doc["failures"]
    check(doc["complete"] is complete and doc["partial"] is (not complete) and complete!=bool(doc["failures"]) and
          all(f["index"]==spent-1 for f in doc["failures"]),"nonterminal transfer")
    ledger,active_matches = [],0
    for i,(name,arm,audit) in enumerate(order):
        item = dict(index=i,name=name,arm=arm,audit=audit)
        ledger.append(item)
        if i>=len(rows):
            item["status"] = "unattempted" if i>=spent else "spent_without_result"
            continue
        row = rows[i]
        j = H["CASES"].index(name,1)
        profile = "k32" if fast else arm
        k = int(profile=="k32")
        old = screen["pairs"][j][H["ROLES"][k]]
        check((row["case"],row["index"],row["arm"],row["prior_index"])==
              (name,i,arm,2*j+(k^int(j%4>=2))) and row.get("audit",False) is audit,"transfer join")
        match = row["ids_sha256"]==old["predictions_sha256"]
        check(pin(row["ids_sha256"]) and type(row["matching_ids"]) is int and 0<=row["matching_ids"]<=64
              and (match or type(row["first_changed_index"]) is int and
                   0<=row["first_changed_index"]<=row["matching_ids"]),"impossible ID count")
        check(row["matched_anchor"] is match and (row["matching_ids"]==64) is match and
              (row["first_changed_index"] is None) is match and row["allocation_bytes"]==old["allocated_bytes"],
              "64-ID transfer drift")
        if match:
            check(row["matched_through_stop"] is True and row["strict"] is old["exact"] and
                  row["fields"]==old["fields"] and row["raw_slots"]==old["raw_slot_correct"]
                  and row["correct"]==old["correct_positions"] and row["stop_id"]==old["stop_id"]
                  and row["visible_ids"]==old["visible_ids"],"matched wrong answer rescored")
        check(not row["failures"] or (i==spent-1 and row["failures"]==doc["failures"][0]["reasons"]),
              "transfer after failure")
        if not audit:
            H["clock"](row,"forced_completion_s")
        check(row["failures"] or (match and not row["foreign_marker"] and 0<row["sampled_peak_gib"]<12),
              "transfer loss suppressed")
        item.update(status="observed",forced_equal=match,through_stop_equal=row["matched_through_stop"],
                    strict=row["strict"],stopped=row["stop_id"] is not None,
                    correct_fields=row["correct"],failures=row["failures"])
        if fast:
            check((row["cache"] is not None) is audit,"transfer audit separation")
            if i%2 and audit:
                a,b = rows[i-1]["cache"],row["cache"]
                ok = all(pin(a[z]) and a[z]==b[z] for z in ("prefill_sha256","final_sha256"))
                check(ok or row["failures"],"transfer cache change")
                active_matches+=int(ok)
    matched = sum(r["matching_ids"] for r in rows)
    check(matched==doc["matched_ids"] and doc["compared_ids"]==64*len(rows),"transfer denominator")
    result = dict(status="complete" if complete else "terminal",plan=doc["plan_sha256"],
                  evidence=doc["evidence_sha256"],attempts=spent,compared_ids=64*len(rows),
                  matched_ids=matched,strict=sum(r["strict"] for r in rows),observations=ledger,
                  matching_but_wrong=sorted({r["case"] for r in rows if r["matched_anchor"] and not r["strict"]}),
                  failures=doc["failures"],timing_screen=False)
    if fast:
        check(active_matches==doc["matched_active_pairs"] and
              doc["audit_pairs"]==min(4,len(rows)//2) and doc["timed_pairs"]==max(0,len(rows)//2-4)
              and doc["checked_processes"]==sum(not r["failures"] for r in rows),"fast denominators")
        result.update(matched_active_pairs=active_matches,checked_processes=doc["checked_processes"])
        if complete:
            check(doc["matched_active_pairs"]==4 and doc["matched_through_stop_pairs"]==8,"transfer audit count")
            pairs = [(rows[i:i+2] if rows[i]["arm"]=="reference" else rows[i:i+2][::-1]) for i in range(8,16,2)]
            result["timing_screen"] = (all(a["ttft_s"]>b["ttft_s"] for a,b in pairs) and
               sum(a["forced_completion_s"] for a,b in pairs)>=sum(b["forced_completion_s"] for a,b in pairs))
        check(result["timing_screen"] is doc["faster_screen"],"fast timing drift")
    else:
        if complete:
            pairs = [sorted(rows[i:i+2],key=lambda r:r["arm"]) for i in range(0,16,2)]
            result["timing_screen"] = all(clocks([(a[key],b[key],a["index"]<b["index"]) for a,b in pairs],key)
                                           ["worst_pct"]<=0 for key in METRICS)
        check(result["timing_screen"] is doc["no_mean_loss"],"native timing drift")
    return result


SERVICE = {"shared-k32":14,"receiver":5,"shared-packed":10}
PACKED = [(0,"stock"),(0,"packed"),(1,"packed"),(1,"stock"),(2,"stock"),(2,"packed"),
          (3,"stock"),(3,"packed"),(4,"packed"),(4,"stock")]


def service(bank,fast):
    """Link natural service evidence without giving it additional precision or panel votes."""
    out = {}
    def resolve(role,link):
        keys = [k for k,r in out.items() if r["kind"]==role and
                (r["pin"],r["stamp"])==(link["pin"],link["stamp"])]
        check(len(keys)==1 and out[keys[0]]["complete"],"missing successful service parent")
        return keys[0]
    for role,n in SERVICE.items():
        for name,(k,_,r) in bank.items():
            if k!=role:
                continue
            rows,bad = r["runs"],r["failures"]
            m = len(rows)
            spent = m+int(any(x["index"]==m for x in bad))
            full = m==n and not bad
            check(0<spent<=n and r["pending"]==list(range(spent,n)) and bool(bad)!=full and
                  all(x["index"]==spent-1 for x in bad) and pin(r["pin"]) and pin(r["stamp"]) and
                  r["timing_eligible"] is r["release_qualified"] is False and r["n"]==32704 and
                  r["complete"] is r["contract_verified"] is full and m==r["verified"],"service coverage")
            links = {}
            if k=="receiver":
                links["shared"]=resolve("shared-k32",r["parent"])
            if k=="shared-packed":
                p = r["parent"]
                links.update(shared=resolve("shared-k32",p["shared"]),receiver=resolve("receiver",p))
                check(links["shared"]==out[links["receiver"]]["parents"]["shared"],"different receiver parent")
                matches = [s for s,d in fast.items() if (d["plan"],d["evidence"])==
                           (p["fast"]["pin"],p["fast"]["stamp"])]
                check(len(matches)==1 and fast[matches[0]]["status"]=="complete" and
                      p["fast"]["screen"]==bank[matches[0]][2]["prior"],"needs full fast parent")
                links["fast"]=matches[0]
                check([(x["case_index"],x["arm"]) for x in rows]==PACKED[:m],"wrong packed order")
            counts = {"forced":0,"natural":0}
            for i,x in enumerate(rows):
                tasks = x["tasks"]
                check(x["index"]==i and x["count"]==len(tasks)==x["exact"]>0 and x["all_visible"] and
                      (not x["failures"] or (bad and i==spent-1)),"incorrect service outcome")
                forced = k=="shared-k32" and i in (0,1,2,6,7)
                if k=="shared-k32":
                    check(x["forced"] is forced,"wrong service stop policy")
                case = i%3 if k=="shared-k32" and i<6 else x["case_index"] if k=="shared-packed" else i
                names = ["agent_a","agent_b","chat_short"]
                check(set(tasks)==set(names[case:case+1] if case<3 else names),"wrong role set")
                for task,t in tasks.items():
                    check(t["score"]["exact"] and t["score"]["stopped"] and
                          t["emitted"]==(64 if forced else 7 if task=="chat_short" else 28),"service stop")
                    counts["forced" if forced else "natural"]+=1
            item = dict(kind=k,parents=links,complete=full,pin=r["pin"],stamp=r["stamp"],
                        pending=r["pending"],failed=[x["index"] for x in bad],completed_tasks=counts,
                        cancelled_ids=r["cancelled_prefix_ids"])
            if full:
                check(item["cancelled_ids"]=={"shared-k32":4,"receiver":8,"shared-packed":16}[k],
                      "lost cancellation")
            if k=="shared-packed":
                c = r["comparison"]
                check(c["evaluated"] is full and c["followup_warranted"] is (full and not c["misses"]),
                      "premature packed decision")
                item.update(followup=c["followup_warranted"],holds=c["misses"])
            out[name]=item
    return out


STEPS = ("early-keys","tail-values","question-precision","generated-history")


def chain(bank):
    """A clean negative permits studying one *different* mechanism on the same seen sham."""
    parent = bank.get("order-01",(None,None,None))[2]
    out = {}
    if not parent:
        check(not any(k in STEPS for k,_,_ in bank.values()),"missing order reference")
        return dict(studies=out,next_for_review=None)
    base = {r["name"]:r for r in parent["cases"] if r["arm"]=="k32"}
    next_kind = STEPS[0]
    for j,kind in enumerate(STEPS):
        studies = [(s,v) for s,(k,_,v) in bank.items() if k==kind]
        if not studies:
            continue
        check(len(studies)==1 and next_kind==kind,"nonsequential or duplicate intervention")
        name,r = studies[0]
        identity(r)
        rows=r["cases"]
        n=len(rows)
        check(H["matches"](parent,dict(plan=r["parent_pin"],evidence=r["parent_evidence"])) and
              r["timing_eligible"] is r["eligible_for_unseen"] is False and
              1<=n<=9 and r["pending"]==list(range(n,9)) and
              r["complete"] is (n==9 and not r["failures"]) and bool(r["failures"])!=r["complete"] and
              r["failures"]==[dict(index=i,codes=t["failures"]) for i,t in enumerate(rows) if t["failures"]],
              "unlinked or unfinished retrieval change")
        if kind=="generated-history":
            check(r["assisted"] is r["supplied_history"] is r["independently_qualified"] is False,
                  "wrong history policy")
        comparisons=[]
        for i,t in enumerate(rows):
            order=("sham","original","exchange")[i//3]
            a=base[order]
            check((t["index"],t["name"],t["mode"])==(i,order,("reference","shadow","bf16")[i%3]) and
                  (not t["failures"] or i==n-1),"continued after intervention veto")
            if i%3<2 and not t["failures"]:
                check(t["predictions_sha256"]==a["predictions_sha256"],"changed control")
            if i%3!=2 or not t.get("quality"):
                continue
            changes={}
            for key in ("official","raw_slot","anywhere"):
                win=lambda row:{field for field,v in row["slots"].items() if v[key]}
                left,right=win(a),win(t)
                changes[key]=dict(gained=sorted(right-left),lost=sorted(left-right))
            check(changes==t["quality"]["changes"],"changed intervention credit")
            comparisons.append(dict(order=order,changes=changes,strict=delta(a["exact"],t["exact"]),
                               accepted=not t["failures"]))
        # Exactly the first triplet with a quality failure, never a missing observation,
        # bad shadow, resource fault or safety rejection, can support the next mechanism.
        last=rows[-1]
        holds=last.get("quality",{}).get("quality_holds",[])
        comp=last.get("comparison") or {}
        clean=(n==3 and "birch_not_recovered" in holds and
               last["failures"]==holds+(["incomplete_answer"] if j==2 else []) and
               comp.get("controls_match") is True and comp.get("candidate_checked") is True and j<3 and
               (j!=2 or bool(comp.get("changed_attention_layers"))))
        out[name]=dict(kind=kind,clean_negative=clean,failures=r["failures"],comparisons=comparisons,
                       pending=r["pending"],credited=False)
        parent=r
        next_kind=STEPS[j+1] if clean and j+1<len(STEPS) else None
    return dict(studies=out,next_for_review=next_kind)


def review(bank):
    """Trusted ProjectOutcomes bank only. No filesystem search, unsealing or launch."""
    for key,(kind,_,r) in bank.items():
        check(kind!="panel" or r["phase"]=="diagnostic","only seen diagnostics allowed")
        if key in PUBLIC:
            check((kind,digest(r))==PUBLIC[key],"published anchor drift")
    check("k32-02" in bank,"K32-02 required")
    screen = bank["k32-02"][2]
    first = seen(screen)
    old = bank.get("panel-01",(None,None,None))[2]
    panel_control = panel(old) if old else None
    crossed,small,fast,native,separate = {},{},{},{},{}
    rules = H["linked_decision"](screen,bank)
    root = None
    if rules["checks"]["active"]:
        row = bank[rules["linked"]["active"]["study"]][2]["rows"][0]
        root = [row["prefill_sha256"],row["final_sha256"]]
    for name,(kind,_,r) in bank.items():
        if kind=="panel" and name!="panel-01":
            check(old is not None,"missing independent panel control")
            crossed[name]=panel(old,r)
        elif kind=="control8k":
            small[name]=eight(r,screen,root)
        elif kind in ("fast-k32","native-width"):
            target = fast if kind=="fast-k32" else native
            target[name]=transfer(r,screen,kind=="fast-k32")
        elif kind in ("schema","matched-history","cross-history","query","intervention","positions",
                      "early-keys","tail-values","question-precision","generated-history") or (
                      kind=="selective" and name!="k32-02"):
            separate[name]=dict(kind=kind,credited=False)
    services = service(bank,fast)
    veto = {name:r["failures"] for name,r in crossed.items() if r["failures"]}
    rules.update(panel_vetoes=veto,review_diagnostic_only=panel_control is not None and not crossed
                 and rules["checks"]["seen_quality"],rerun_same_diagnostic=False,
                 packed_8k_followup=[k for k,r in small.items() if r["followup_supported"]],
                 packed_32k_screen_pass=[k for k,r in fast.items() if r["timing_screen"]],
                 packed_service_followup=[k for k,r in services.items() if r.get("followup")])
    if veto:
        rules["blockers"].append("A terminal matched diagnostic blocks this profile even with aggregate gains.")
    if len(crossed)>1:
        rules["blockers"].append("Multiple paired registrations cannot be selected retrospectively.")
    rules["confirmation_ready"] = (rules["confirmation_ready"] and not rules["blockers"] and
                                   len(crossed)==1 and next(iter(crossed.values()))["qualifies_diagnostic"])
    return dict(screen=first,orders=orders(bank["order-01"][2],screen) if "order-01" in bank else [],
                ordered_interventions=chain(bank),
                panel_control=panel_control,panel=crossed,control8k=small,fast=fast,native_width=native,
                service=services,excluded=separate,decision=rules)


if __name__=="__main__":
    print(json.dumps(review(public_bank()),sort_keys=True,allow_nan=False,separators=(",",":")))
