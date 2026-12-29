"""Independent evidence join and first-negative decision rule. No launch function."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
F = runpy.run_path(str(HERE/"fit.py"))
check = F["require"]
C = F["pinned"]("ProjectPrecisionCrossover/review.py",
                "6c0a3a8743610dfb3e70313a81ee43f6340e69d11aebd92684bd683ab5fc8689")
J = F["pinned"]("ProjectPrecisionJoin/review.py",
                "d4904501f2648499f8df83cf9d446ae7185cb5c6b1cb7be64c2a13a55f380690")
INDEX = {
    "order-01":"e0c4ebd07bb8ded88097359e6430660466ff230ea436911601c9b43b7e3a0c6c",
    "choice-01":"d6eeb95f8ec23882cb9644e435bee8bcc05e802b78a4a162b0ddd4a97a0f4a94",
    "early-02":"2f23f534e24469eb08e74d2f1c540d29dd69acbec2c4df2b7835e503b907d5dc",
}
N, PITCH, BPR = 32704,33792,48640
GROUPS = (N-1)*40*8*4
CASES = ("sham","dictionary","original","exchange")
MODES = ("off","shadow","fit")
ROUTE = dict(engine="oscilla-cpp-metal",prefill="mlx",prefill_step=2048,
             dense_prefill=False,split_prefill=False,grouped_prefill=False,
             split_projections=0,overlapped_attention=0,kv_bits=4,
             kv_group_size={"key":32,"value":64},kv_allocated_bytes=PITCH*BPR,reused_tokens=0)


def digest(value):
    return sha256(C["encode"](value)).hexdigest()


def score(ids, gold):
    """Narrow ASCII audit of the eight-number answers. Never decode past EOS."""
    base = C["grade"](ids,gold)
    prefix = ids[:base["visible_ids"]]
    check(all(t == 220 or 15 <= t <= 24 for t in prefix), "non-numeric answer needs original scorer")
    text = "".join(" " if t == 220 else str(t-15) for t in prefix)
    runs = re.findall(r"\d+",text)
    found = [s for s in runs if len(s)==6]
    base["raw"] = {name:runs[i:i+1]==[x] for i,(name,x) in enumerate(gold.items())}
    base["anywhere"] = {name:x in found for name,x in gold.items()}
    base["format"] = len(runs)==8 and runs==found
    return base


def history():
    """Read only fixed completed publications and the terminal early-02 negative."""
    root = C["ROOT"]
    prior = C["review"](root)
    kp,kr,kget = C["package"](root,"k32-02")
    def published(name):
        base = root/"project-cycle2/evidence"/name
        index = C["read"](base/"index.json",INDEX[name])
        def get(key):
            return C["read"](base/"data"/key,index["files"][key])
        r = C["read"](base/"verified.json",index["report_sha256"])
        C["expect"](index["study"],pin=index["files"]["plan.json"],evidence=r["evidence_sha256"],
                    stopped=name=="early-02")
        C["expect"](r,plan_sha256=index["study"]["pin"],complete=name!="early-02")
        return r,get
    order,get = published("order-01")
    choice,_ = published("choice-01")
    early,_ = published("early-02")
    C["expect"](order,parent_pin=kr["plan_sha256"],parent_evidence=kr["evidence_sha256"])
    join = J["review"]({"order-01":(J["ORDER"],{},order), "choice-01":(J["CHOICE"],{},choice),
                      "early-02":("early-keys",{},early)})
    check(join["observer_pairs"]==3 and join["matched"]==1 and not join["unexplained"],"control state drift")
    C["expect"](early["cases"][2]["comparison"],controls_match=True,candidate_checked=True,
                differing_indices=[],first_difference=None)
    check(J["negative"](early,"early-keys"),"early negative")
    check(choice["units"]=="pre_argmax_bf16_logits","choice scale")
    cases = {}
    def register(name, job, raw, gold, state=None):
        C["expect"](job,n=N,group="k32")
        C["expect"](raw,**ROUTE)
        ids=raw["token_ids"]
        cases[name]=dict(prompt=job["prompt_file_sha256"],ids=ids,gold=gold,state=state,
                         grade=score(ids,gold))
    for i in (5,1,2):
        job=get("plan.json")["jobs"][i]
        r=order["cases"][i]
        name=r["name"]
        ref, = [q for q in join["studies"][J["CHOICE"]]["pairs"] if q["question"]==name]
        C["expect"](job,index=i,name=name,prompt_file_sha256=ref["prompt_sha256"])
        common=C["target"]("archive_logbook",{})
        gold={C["STATIONS"][j]:common[C["STATIONS"][j]] for j in job["order"]}
        register(name,job,get(f"{i:02}.result.json"),gold,[ref[k] for k in J["ROOTS"]])
        seq=cases[name]
        sc=seq["grade"]
        C["expect"](r,predictions_sha256=digest(seq["ids"]),stop=sc["stop_id"],
                    correct_positions=sc["correct_positions"],exact=sc["exact"],format_ok=sc["format"])
        for label in gold:
            C["expect"](r["slots"][label],official=sc["fields"][label],
                        raw_slot=sc["raw"][label],anywhere=sc["anywhere"][label])
    check(kp["jobs"][12]["prompt_file_sha256"]==cases["original"]["prompt"] and
          kget("12.result.json")["token_ids"]==cases["original"]["ids"],"order linkage")
    name="held_out_dictionary"  # historical name of already published scored pair 06/07
    C["expect"](kp["jobs"][6],name=name)
    register("dictionary",kp["jobs"][6],kget("06.result.json"),C["target"](name,{}))
    check(cases["dictionary"]["grade"]["correct_stopped"],"dictionary control")
    check(len({x["prompt"] for x in cases.values()})==4,"duplicate question")
    clocks = {}
    for n in ("8192","32704"):
        clocks[n] = {key:{k:kr["latency"][n][key][k] for k in
                     ("pairs","wins","candidate_mean","control_mean")}
                     for key in ("ttft_s","forced_completion_s")}
    evidence = dict(index_sha256={**prior["published_sha256"],**INDEX},
                    eight_32k=prior["profiles"],fresh_natural=prior["fresh_natural"],
                    bf16_dictionary_losses=next(q["bf16_lost"] for q in prior["questions"] if q["name"]==name),
                    historical_k32_vs_g64=clocks,early_keys_sham_changed_ids=0,
                    pre_argmax_bf16_logits={p["name"]:{str(d["index"]):dict(
                        prior=d["prefix"],expected_minus_alternative=d["expected_minus_alternative"]["raw"])
                        for d in p["decisions"]} for p in choice["pairs"]},
                    controls={k:dict(prompt_sha256=v["prompt"],forced_sha256=digest(v["ids"]),
                        observed_roots=v["state"],positions=v["grade"]["correct_positions"],
                        wrong=[s for s,ok in v["grade"]["fields"].items() if not ok],
                        stop_index=v["grade"]["visible_ids"]) for k,v in cases.items()})
    return cases,evidence


def budget():
    return dict(multirow_groups=GROUPS,extra_dispatches_separate=40*16,
                extra_logical_transfer_bytes=GROUPS*(64+16+4+4),
                one_chunk_coefficient_bytes=2044*8*4*4,all_coefficient_bytes=GROUPS*4,
                all_source_bytes=GROUPS*64,cache_bytes=PITCH*BPR,
                with_chat_reserve=(PITCH+2560)*BPR,extra_persistent_bytes=0,
                sampled_ceiling_exclusive=12<<30,actual_peak=None)


def validate(row,anchor,name,mode,off,shadow):
    """Additional decision gate over already authenticated and independently replayed jobs."""
    C["expect"](row,name=name,mode=mode,prompt_sha256=anchor["prompt"],route=ROUTE,
                metadata=F["META"],checkpoint_sha256=C["CHECKPOINT"],assisted=False,
                supplied_history=False,foreign_markers=[],power="AC Power",swapouts=0,
                unconfirmed_misses=0,active_bytes=(N+63)*BPR,prefill_bytes=N*BPR,
                changed_codes_same_input=0,changed_v_same_input=0,changed_out_of_scope=0,
                guard_violations=0,examined_groups=0 if mode=="off" else GROUPS,
                prefill_layer_writes=680,prompt_planes=240,final_planes=240,verified_feedback_ids=63,
                original_scorer_replayed=True,controls_verified=True)
    check(all(type(row[k]) in (int,float) and math.isfinite(row[k]) and row[k]>0 for k in
              ("ttft_s","first_text_s","forced_completion_s","elapsed_s","decode_tps")) and
          row["ttft_s"]<=row["first_text_s"]<=row["forced_completion_s"]<=row["elapsed_s"] and
          abs(row["forced_completion_s"]-row["ttft_s"]-63/row["decode_tps"])<1e-6,"clocks")
    if mode!="off":
        check(row["prefill_order"] in F["PATHS"][1:] and row["affine_probe_passed"] is True,
              "unverified prefill arithmetic")
    check(all(type(row[key]) is int and 0<row[key]<(12<<30) for key in
              ("sampled_peak","footprint_peak","mlx_peak","resident")),"peak")
    check(type(row["samples"]) is int and row["samples"]>=2 and
          type(row["max_gap_ns"]) is int and 0<row["max_gap_ns"]<=1_500_000_000,"samples")
    roots = [row[k] for k in J["ROOTS"]]
    check(all(J["stamp"](s) for s in [row["binary"],*roots]) and roots[0]!=roots[1],"state")
    ids = row["token_ids"]
    got = score(ids,anchor["gold"])
    check(digest(got)==digest(row["original_audit"]),"scorer disagreement")
    if mode!="fit":
        check(ids==anchor["ids"],"64-ID control")
        if anchor["state"] is not None:
            check(roots==anchor["state"],"published state")
        if mode=="shadow":
            check(roots==[off[k] for k in J["ROOTS"]],"shadow state")
        C["expect"](row,changed_groups=0)
    else:
        check(all(row[k]!=off[k] for k in J["ROOTS"]),"no active fit")
        check(type(row["changed_groups"]) is int and 0<row["changed_groups"]<=GROUPS,"changed groups")
        check(all(type(row[k]) is int and row[k]>0 for k in
                  ("prefill_changed_operand_samples","decode_changed_operand_samples")),"unwitnessed fit")
        check(row["prefill_order"]==shadow["prefill_order"],
              "ambiguous prefill arithmetic")
        lost=[field for field in ("fields","raw","anywhere")
              for label,ok in anchor["grade"][field].items() if ok and not got[field][label]]
        check(not lost,"lost field")
        check(got["correct_stopped"] and got["format"] and got["visible_ids"]==55 and
              got["stop_id"]==anchor["grade"]["stop_id"],"not exactly eight with the original stop")
        cut = {"sham":42,"original":48}.get(name)
        if cut is None:
            check(ids[:56]==anchor["ids"][:56],"retention")
        else:
            check(ids[:cut]==anchor["ids"][:cut] and ids[cut]!=anchor["ids"][cut],"wrong first repair")
    return got


def _gate(rows, anchors):
    check(type(rows) is list and len(rows)<=12,"scope")
    outcomes=[]
    failed=None
    for i,row in enumerate(rows):
        case,mode=CASES[i//3],MODES[i%3]
        try:
            check(row["index"]==i and type(row["index"]) is int and
                  row["binary"]==rows[0]["binary"],"command order or executable")
            if row.get("failures")!=[]:
                raise ValueError("prior replay failed")
            j=i-i%3
            s=validate(row,anchors[case],case,mode,rows[j],rows[j+1] if mode=="fit" else None)
            outcomes.append(dict(index=i,name=case,mode=mode,fields=s["correct_positions"],
                                 exact_stop=s["correct_stopped"],stop_index=s["visible_ids"]))
        except (KeyError,TypeError,IndexError,ValueError) as error:
            check(i==len(rows)-1,"continued after failure")
            failed=dict(index=i,name=case,mode=mode,reason=str(error) if type(error) is ValueError else "malformed")
    return dict(status="failed" if failed else "complete" if len(rows)==12 else "pending",
                verified=outcomes,first_failure=failed,pending=list(range(len(rows),12)),
                timing_eligible=False,eligible_for_unseen=False,release_qualified=False)


def gate(rows):
    return _gate(rows,history()[0])


def review():
    return dict(controls=history()[1],synthetic=F["falsify"](),budget=budget(),
                planned_order=CASES,modes=MODES,physical_records=0,
                release_qualified=False,eligible_for_unseen=False,timing_eligible=False)


if __name__=="__main__":
    print(json.dumps(review(),sort_keys=True,indent=2,allow_nan=False))
