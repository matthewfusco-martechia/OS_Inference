"""Evidence and scoring for one already observed K32 logbook order."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
BASE = "97314b5d7c1a9eb8561290bb7efae00e9cca9c1f2b6462e98246d28af1cdb7d2"
source = HERE.parent/"ProjectHistorySplit/study.py"
if source.resolve()!=source or sha256(source.read_bytes()).hexdigest()!=BASE:
    raise ValueError("split verifier changed")
S = runpy.run_path(str(source))
H,R,O,V,D,N,bind,check,encode,digest,parse,read = (S[k] for k in
    ("H","R","O","V","D","N","bind","check","encode","digest","parse","read"))
CHOICE_LOADER = "882e627eaadd25345bec179a6c5d2834231a1211b4b8d79166fb044d8ce59f1d"
K = O["trusted"](HERE.parent/"ProjectOlderKeys/review.py",CHOICE_LOADER)
PIN = "e41e34dfe2bc6681521f5e77831eeb7a7644a864cf359db480c662247df17a23"
EVIDENCE = "00cbe00f3309af49c094f8172f1b32be53af967825ada84d3b21294dbe116db4"
MODES = ("reference","rounded","value")
SCHEDULE = [("sham",m) for m in MODES]
PROMPT = R["PROMPTS"]["sham"]
marker = bind(V["marker"],D="sham")
verify = bind(R["verify"],marker=marker,SCHEDULE=SCHEDULE)


def retention(doc):
    """Only after full raw parent replay. Post-stop drift also vetoes this experiment."""
    check(doc["side"]=="value" and (doc["plan_sha256"],doc["evidence_sha256"])==(PIN,EVIDENCE)
          and (doc["parent_pin"],doc["parent_evidence"])==(V["PIN"],V["EVIDENCE"])
          and doc["complete"] is True and doc["failures"]==doc["pending"]==[]
          and doc["decision"]["status"]=="exact_retention"
          and [r["mode"] for r in doc["cases"]]==list(MODES),"dictionary parent")
    original = R["anchor"](D)
    for r in doc["cases"]:
        check(r["name"]==D and r["token_ids"]==original and r["failures"]==[]
              and r["exact"] is True and r["format_ok"] is True and r["correct_positions"]==8
              and r["stop"]==151645 and r["visible_ids"]==55,"dictionary retention")
    row = doc["cases"][-1]
    check(row["state"]["changed_key_words"]==0 and row["state"]["changed_value_words"]==9520457348
          and row["comparison"]["first_seam_contrast"] is True
          and all(row["comparison"][k]["different_planes"]==234 for k in ("prefill","final")),
          "dictionary operand contrast")


def parent(tokenizer,triple):
    root,pin,evidence = triple
    check((pin,evidence)==(PIN,EVIDENCE),"sealed V-only predecessor required")
    joint = O["BANK"].parent/"lh-01/data",V["PIN"],V["EVIDENCE"]
    p = S["Study"](tokenizer,joint,"value")
    root = Path(root)
    retention(p.replay(root,pin,evidence))
    plan,_,files,_,end = p.collect(root,pin)
    check(digest(encode(files))==evidence and plan["stage"]==S["STAGE"],"parent changed")
    return p,end,{plan["registered_cli"]["k32"],p.authority["binary"]}


def anchors():
    # Reuse only the choice-01 lookup. These states contain no older-key sidecar.
    ids,state = K["anchors"]()
    check(ids==R["anchor"]("sham") and state["prompt_sha256"]==PROMPT,"sham anchor")
    return ids,state


def expected(codes,order):
    # Independent post-generation check. Never part of the CLI, prompt or decoder.
    labels = [O["prior"]["NAMES"][j] for j in order]
    check(labels=="Hazel Oak Maple Pine Cedar Alder Birch Elm".split(),"wrong question order")
    body = " ".join(codes[j] for j in order)
    out = [220 if c==" " else 15+int(c) for c in body]+[151645]
    prior = R["anchor"]("sham")
    check(len(out)==56 and out[:42]==prior[:42] and out[42]!=prior[42]
          and prior[42:48]==out[49:55] and prior[48]==151645,"wrong sham miss")
    return out


def decision(out,target):
    """Keep grade failures distinct from unverifiable controls or operand changes."""
    ids,comp,quality = out["token_ids"],out["comparison"],out["quality"]
    base = R["anchor"]("sham")
    holds = out["failures"].copy()
    if not comp["prefix_contrast_retained"]:
        holds.append("missing_final_contrast")
    prefix = ids[:42]==base[:42]
    birch = out["visible_ids"]>=49 and ids[42:49]==target[42:49]
    elm = ids[49:56]==target[49:56] and out["visible_ids"]==55
    scored = quality["quality_holds"]
    if not (prefix and birch and elm and ids[:56]==target and out["exact"] and out["format_ok"]
            and out["correct_positions"]==8 and out["stop"]==151645
            and out["state"]["first_difference"]==42 and all(
            slot["official"] and slot["raw_slot"] for slot in out["slots"].values())):
        scored.append("required_two_fields_and_stop")
    out["failures"] = holds+scored
    first = out["state"]["first_difference"]
    out["decision"] = dict(status="unverified" if holds else "scored_failure" if scored else "recovered_both",
        integrity_holds=holds,quality_holds=list(scored),prefix_42=prefix,birch_with_space=birch,
        elm_with_stop=elm,first_difference=first,
        first_difference_through_stop=first if first is not None and first<=min(48,out["visible_ids"]) else None,
        first_stop_index=out["state"]["stop_index"],first_stop=out["stop"])
    return out
