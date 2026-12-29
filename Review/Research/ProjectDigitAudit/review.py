"""Audit a single shared-prefix digit and the distinct later stop. Offline only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
path = HERE.parent/"ProjectDigitChoice/study.py"
if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=(
        "e5ccc4a34e29e14e9b2c886583d925c62a100cad56030979362bc0f6d923bb89"):
    raise ValueError("digit study changed")
S = runpy.run_path(str(path))
D, R, O, check, read, parse, digest, encode = (S[k] for k in
    ("D", "R", "O", "check", "read", "parse", "digest", "encode"))
A = O["trusted"](HERE.parent/"ProjectOrderAttribution/review.py",
                 "7e73acc81286d9d0a57a6c13996d4818db4a48c76a15a627d49eae18e72a2c35")
F, eq, fields = D["F"], A["eq"], A["fields"]
PROFILES = ("k32","g32")
JOBS = [(p,m) for p in PROFILES for m in ("off","on")]
check(S["SCHEDULE"]==JOBS and D["PROMPT"]==A["PROMPTS"]["original"],"profile or prompt drift")


def margin(record,ids,index,target):
    """Hold every other score fixed. Use the entire vocabulary for a winner-only change."""
    check(index in (43,48) and not set(ids[:index]) & set(R["STOPS"]),"post-stop decision")
    table,runner = (D if index==43 else R)["ranks"](record,ids,index)
    w = ids[index]
    check(w!=target and target in table,"alternative")
    win,alt = table[w],table[target]
    x,y = [R["ordinal"](r["bf16"]) for r in (win,alt)]
    gap = x-y
    check(gap>=0 and (gap or w<target),"tie policy")
    # At equality the lower ID wins. A different high-scoring ID may also
    # keep the target from winning even if the actual winner is suppressed.
    higher = alt["rank"]-1-int(gap>0)
    lower_tied = any(t<target and t!=w and r["score"]==alt["score"] for t,r in table.items())
    outside_tied = (R["score"](record["outside_max"])==alt["score"] and
                    record["outside_first"]<=R["CHOICES"].index(target))
    blocked = bool(higher or lower_tied or outside_tied)
    strict = int(w<target)
    return dict(emitted=w, alternative=target, raw_gap=win["score"]-alt["score"],
                bf16_steps=gap, winner_ties_including_self=win["tied"], alternative_rank=alt["rank"],
                alternative_ties_including_self=alt["tied"],
                runner_gap_steps=x-R["ordinal"](runner), target_tie_broken_by_id=gap==0,
                raise_alternative_steps=gap+strict if x+strict<=0x7f7f else None,
                lower_winner_steps=gap+strict if not blocked and y-strict>=-0x7f7f else None,
                other_id_precedes_alternative=blocked)


def score(ids):
    v = A["score"](ids,"original")
    grade = F["score"](ids,D["GOLD"])
    fields(grade,fields=A["grades"](v),raw={s["requested"]:s["raw_slot"] for s in v["slots"]},
           present={s["requested"]:s["anywhere"] for s in v["slots"]},exact=v["strict"],
           stop_index=v["stop_index"],stop=v["stop_id"])
    return v


def compact(v):
    out = {k:v[k] for k in ("predictions_sha256","correct_slots","strict","format_ok","stop_index","stop_id")}
    return dict(out,last_two_sources=[q["emitted_source"] for q in v["slots"][-2:]])


def _bf16(bank,k,g,assisted):
    """An observed free space with all 48 preceding IDs intact. No cross-profile cache comparison."""
    plan,report,get = F["package"](F["ROOT"],"precision")
    fields(plan,length=32704,forced_predictions=64,checkpoint=bank["old"]["checkpoint"],
           inputs=bank["old"]["inputs"])
    fields(plan["jobs"][2],index=2,name="archive_logbook",bits=16,prompt_file_sha256=D["PROMPT"])
    fields(report,registration=bank["old"]["precision_plan"])
    raw = get("02.result.json")
    fields(raw,kv_bits=16,kv_allocated_bytes=33792*163840,reused_tokens=0,
           engine="oscilla-cpp-metal",prefill="mlx",prefill_step=2048)
    ids = raw["token_ids"]
    v = score(ids)
    fields(v,strict=True,correct_slots=8,stop_index=55,stop_id=151645)
    fields(report["pairs"][1],name="archive_logbook")
    fields(report["pairs"][1]["cache16"],allocated_bytes=raw["kv_allocated_bytes"],
           predictions_sha256=v["predictions_sha256"],fields=A["grades"](v),
           reached_limit=False,exact=True,correct_positions=8,visible_ids=55)
    check(ids[:48]==k[:48] and ids[48]==220,"free stop control")
    def changed(other):
        return [i for i in range(64) if ids[i]!=other[i]]
    eq(changed(assisted),[60,61,62,63],"separate free and assisted streams")
    eq(changed(g),[43,44,45,46,60,61,62,63],"different G32 trajectory")
    return dict(study="precision",index=2,kv_bytes=raw["kv_allocated_bytes"],result=compact(v),
                common_k32_prefix=48,emitted_at_48=ids[48],margin_48=None,
                differing_g32_before_stop=changed(g)[:4],matches_assisted_through_stop=True,
                differing_assisted_post_stop=changed(assisted),same_profile=False)


def _published(bank):
    k,g = [bank["anchors"][p] for p in PROFILES]
    split = D["split"](bank["anchors"])
    packs = A["load"](A["BANK"])
    joined = A["analyze"](packs)["by_arm"]["k32"]["cases"]["original"]
    eq(joined["predictions_sha256"],A["stamp"](k),"order anchor")
    shadow,assisted = [A["stream"](packs["schema-01"],i,"original","k32") for i in (4,5)]
    eq(shadow,k,"schema shadow")
    diff = [i for i in range(48) if k[i]!=g[i]]
    eq(diff,[43,44,45,46],"different incoming histories")
    s = score(assisted)
    fields(s,strict=True,correct_slots=8,stop_index=55,stop_id=151645)
    check(assisted[:48]==k[:48] and assisted[48]==220 and assisted[49:56]==g[49:56],
          "conditional continuation")
    fields(joined["schema"],on_sha256=s["predictions_sha256"],intervened=True,recovered=True)
    root = A["BANK"]/"choice-01"
    ix = F["read"](root/"index.json",D["INDEX_PINS"]["choice-01"])
    row = F["read"](root/"data/03.result.json",ix["files"]["03.result.json"])
    pair = F["read"](root/"verified.json",ix["report_sha256"])["pairs"][1]
    fields(pair,name="original",indices=[2,3],exact=False,correct_positions=7,stop_index=48)
    expected = [220 if t==" " else 15+int(t) for t in " ".join(D["GOLD"].values())]
    record = row["choice"]["records"][1]
    eq(R["decision"](record,k,48,expected),pair["decisions"][1],"stop margin mismatch")
    return dict(schema=1,documents=1,questions=1,prompt_sha256=D["PROMPT"],
        anchors={p:compact(score(bank["anchors"][p])) for p in PROFILES},
        free=dict(first_difference=43,shared_ids=43,prefix_sha256=split["common_prefix_sha256"],
                  profiles={"k32":"K32/V64","g32":"K32/V32"},proposals=split["proposals"],
                  exact_answers=0,matched_elm_after_preserved_birch=False),
        stop_48=dict(k32=margin(record,k,48,220),g32_emitted=g[48],g32_margin=None,
                     preceding_differences=diff,last_consumed_id_equal=k[47]==g[47],
                     same_history=False,g32_after_correct_birch_observed=False),
        separate_free_bf16=_bf16(bank,k,g,assisted),
        assisted_only=dict(study="schema-01",indices=[4,5],raw_id=k[48],supplied_id=assisted[48],
                           matched_g32_slice_inclusive=[49,55],result=compact(s)),
        digit_status="no_replay_supplied",margin_43=None,
        release_qualified=False,eligible_for_unseen=False,timing_eligible=False)


def published():
    return _published(D["evidence"]())


def _contrast(bank,rows,report):
    check(len(rows)==len(report["cases"])==4,"four observations required")
    anchors,states,margins = bank["anchors"],{},{}
    for i,(p,m) in enumerate(JOBS):
        v,r = rows[i],report["cases"][i]
        ids = v["token_ids"]
        eq(ids,anchors[p],"64-ID identity")
        fields(v,prompt_ids=None,text=None)
        state = D["receipt"](p,v,m)
        fields(r,power="AC Power",swapouts=0,resident_bytes=v["resident_bytes"],
               phys_footprint_peak_bytes=v["phys_footprint_peak_bytes"])
        check(all(type(val) is int and 0<val<(12<<30) for val in (
            r["peak_bytes"],r["phys_footprint_peak_bytes"],r["resident_bytes"],state["mlx_prefill_peak_bytes"])),
            "resource hold")
        fields(r,token_ids=ids,mode=m,visible=True,state=state,earlier_active_match=True if p=="k32" else None)
        A["check_order_grade"](r,i,p,"original",score(ids))
        if p=="k32":
            D["KV"]["compare"](bank["earlier"],v["active_kv"])
        if m=="off":
            check("decision" not in r and "off_index" not in r,"observation in off arm")
            states[p] = v["active_kv"]
        else:
            D["KV"]["compare"](states[p],v["active_kv"])
            rec, = v["choice"]["records"]
            fields(r,off_index=i-1,matched_planes_per_snapshot=240,decision=D["decision"](rec,ids))
            margins[p] = margin(rec,ids,43,19 if p=="k32" else 23)
    c = D["contrast"](report["cases"])
    eq(c,report["contrast"],"registered contrast")
    near = [p for p in PROFILES if margins[p]["bf16_steps"]<=1]
    fields(c,near_tie_profiles=near,both_near_tie=len(near)==2,common_history_at_48=False)
    return dict(profiles=margins,comparison="g32_target_tie" if margins["g32"]["target_tie_broken_by_id"]
                else "strict_margin_reversal",within_one_step=near,
                proximity=("neither","mixed","both")[len(near)],
                both_close_hypothesis_rejected=len(near)<2,neither_close=len(near)==0,
                matched_snapshots_per_profile=2,planes_per_snapshot=240,
                previous_snapshot_matches={"k32":True,"g32":None},cross_width_states_compared=False)


def audit(folder,pin,evidence,report):
    """Supplement a freshly verified primary replay. The caller supplies both external pins."""
    folder = Path(folder).absolute()
    check(folder.resolve()==folder and folder.is_dir(),"sealed directory required")
    names = {x.name for x in folder.iterdir()}
    return _audit(D["evidence"](),pin,evidence,report,names,lambda key:read(folder/key))


def _audit(bank,pin,evidence,report,names,load):
    fields(report,plan_sha256=pin,evidence_sha256=evidence,parents=bank["parents"],documents=1,
           units="pre_argmax_bf16_logits",assisted=False,original_gate_unchanged=True,
           timing_eligible=False,release_qualified=False,eligible_for_unseen=False)
    raw = load("plan.json")
    check(digest(raw)==pin and R["stamp"](evidence),"external pins required")
    plan = parse(raw)
    obj = SimpleNamespace(**bank,orders={"original":list(D["ORIGINAL"])})
    check(raw==encode(S["Study"].plan(obj,plan["registered_cli"])),"unregistered plan")
    rows,files,previous = [],{"plan.json":pin},pin
    cases = report["cases"]
    check(1<=len(cases)<=4,"attempt count")
    def take(name):
        blob = load(name)
        files[name] = digest(blob)
        return parse(blob)
    for i,case in enumerate(cases):
        p,m = JOBS[i]
        fields(case,index=i,name="original",arm=p,mode=m)
        k = f"{i:02}"
        eq(take(k+".attempt.json"),dict(index=i,previous=previous,plan=pin),"attempt link")
        if k+".failure.json" in names:
            failure = take(k+".failure.json")
            fields(case,phase=failure["phase"],failures=[failure["code"]])
        elif k+".result.json" not in names:
            fields(case,failures=["interrupted"])
        else:
            rows.append(take(k+".result.json"))
            trace = take(k+".trace.json")
            fields(trace,index=i,previous_sha256=previous,checkpoint_sha256=plan["checkpoint"],
                   command=plan["jobs"][i]["command"],binary_sha256=plan["registered_cli"][p])
            fields(case,peak_bytes=trace["sampled_peak_bytes"],power=trace["power_start"],
                   swapouts=trace["swapouts"],before=trace["before"],samples=len(trace["samples"]))
            previous = files[k+".trace.json"]
        check(i==len(cases)-1 or not case["failures"],"continued after a failure")
    check(set(files)==names and digest(encode(files))==evidence,"seal mismatch")
    failures = [dict(index=i,codes=r["failures"]) for i,r in enumerate(cases) if r["failures"]]
    complete = len(cases)==4 and not failures
    fields(report,complete=complete,failures=failures,pending=list(range(len(cases),4)))
    out = dict(_published(bank),digit_plan=pin,digit_evidence=evidence,failures=failures,pending=report["pending"])
    if not complete:
        fields(report,contrast=None)
        return dict(out,digit_status="failed" if failures else "incomplete")
    return dict(out,digit_status="observed",margin_43=_contrast(bank,rows,report))


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--digit",nargs=4,metavar=("SEALED","PIN","EVIDENCE","VERIFIED_REPORT"))
    args = parser.parse_args()
    if args.digit:
        folder,pin,evidence,path = args.digit
        result = audit(folder,pin,evidence,parse(read(Path(path))))
    else:
        result = published()
    print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))
