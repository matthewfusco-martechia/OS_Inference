"""Read only the pinned, scored public responses. No prompt generation or model."""
from hashlib import sha256
from pathlib import Path
import json
import runpy

HERE = Path(__file__).resolve().parent


def helper(name,pin):
    p = HERE.parent/name/"review.py"
    if p.resolve()!=p or sha256(p.read_bytes()).hexdigest()!=pin:
        raise ValueError("Changed audit dependency")
    return runpy.run_path(str(p))


S = helper("ProjectStrictAttribution","eea1703d105014e8263a5d1b36d50071d323432d374020d365df3c0fd06176ba")
J = helper("ProjectDigitAudit","808267097a3d30bba39ddfc0a08c535f6fbc27b5410cd49c814b7961e6dcd145")
A,R = J["A"],J["R"]
check,fields,stamp = A["check"],A["fields"],A["stamp"]
same,sha,compact,read,BANK,STOPS = (S[k] for k in ("same","sha","compact","read","BANK","STOPS"))
INDEX = {
    "choice-01":"d6eeb95f8ec23882cb9644e435bee8bcc05e802b78a4a162b0ddd4a97a0f4a94",
    "digit-01":"7ac94b7444a8d37ea1e2fba70c9a7d0937c4353bfb3d0066ecc77b29a5ccae2c",
    "early-02":"2f23f534e24469eb08e74d2f1c540d29dd69acbec2c4df2b7835e503b907d5dc",
    "tailv-01":"72c0dc6ba90444d17e42e97552376f5e9a04ad1ef40da0f33ce8ec6986a3992a",
    "lh-01":"80b9ab4f9040421c4ab0fd1b1dcf9171f52ee9997367d603995decf3712d6232",
    "hsk-01":"5c7865d6233e83967e84b3bd3b3393ebf3ecc7390445a01c7f1b191578831044",
}


def sealed(name):
    p = BANK/name
    idx = read(p/"index.json",INDEX[name])
    files,m = idx["files"],idx["study"]
    finished = name in ("choice-01","digit-01")
    fields(m,pin=files["plan.json"],evidence=sha(compact(files)+b"\n"),stopped=not finished)
    report = read(p/"verified.json",idx["report_sha256"])
    fields(report,plan_sha256=m["pin"],evidence_sha256=m["evidence"],complete=finished,release_qualified=False)
    get = lambda k:read(p/"data"/k,files[k])
    plan = get("plan.json")
    same(plan["checkpoint"],S["MODEL"])
    return plan,report,lambda i:get(f"{i:02}.result.json")


def through(ids):
    n = next((j for j,x in enumerate(ids) if x in STOPS),None)
    return ids if n is None else ids[:n+1]


def differences(a,b):
    check(len(a)==len(b),"different budgets")
    return [i for i,(x,y) in enumerate(zip(a,b)) if x!=y]


def answer(gold):
    # Diagnostic comparison only. No generated answer is changed or rescored.
    return [220 if c==" " else 15+int(c) for c in " ".join(gold.values())]


def literal_miss(ids,gold):
    """Find the first wrong numeric decision even if an earlier label broke format."""
    runs = []
    for j,t in enumerate(through(ids)):
        if 15<=t<=24:
            if not j or not 15<=ids[j-1]<=24:
                runs.append((j,[]))
            runs[-1][1].append(t)
    for i,(field,code) in enumerate(gold.items()):
        if i>=len(runs):
            return dict(slot=i+1,requested=field,source="absent",index=None)
        start,found = runs[i]
        target = [15+int(v) for v in code]
        if found!=target:
            j = next((j for j,(x,y) in enumerate(zip(found,target)) if x!=y),min(len(found),6))
            word = "".join(str(t-15) for t in found)
            origin = next((k for k,v in gold.items() if word==v),
                          "different_literal" if len(found)==6 else "malformed")
            return dict(slot=i+1,requested=field,source=origin,index=start+j if start+j<64 else None)


def repair_bound(ids,gold):
    """Could changing only the first stop and regenerating its suffix suffice?

    Keep every earlier ID. Permit whitespace between complete numbers, including
    repeated spaces. A miss may still have an incomplete final numeric run.
    """
    z = S["classify"](ids,gold)
    end = z["stop_index"]
    runs = z["runs"]
    expected = list(gold.values())
    deletions = [k for j,k in enumerate(gold) if expected[:j]+expected[j+1:]==runs]
    numeric = not z["labels"]
    match = False
    if numeric and end is not None and not z["strict"]:
        text = "".join(" " if x==220 else str(x-15) for x in ids[:end])
        done = len(runs)-(1 if text and text[-1]!=" " else 0)
        if expected[:done]==runs[:done] and done<len(expected):
            draft = runs[done] if len(runs)>done else ""
            need = len(" ".join(expected[done:]))-len(draft)+1  # include stop
            match = expected[done].startswith(draft) and 64-end>=need
    tail = [] if end is None else ids[end+1:]
    return dict(status=z["status"],strict_stopped=z["strict"] and z["stopped"],literal=literal_miss(ids,gold),
                positions=sum(z["fields"].values()),literal_slots=sum(z["raw"].values()),
                first_plain_difference=z["first_canonical_difference"],stop=end,last_source=z["final"],
                single_field_deleted=deletions[0] if deletions else None,
                stop_only_prefix_viable=match,forced=len(tail),forced_digits=sum(15<=v<=24 for v in tail),
                stop_newline_end=None if end is None else ids[end:end+3]==[151645,198,151643])


def controls():
    d = S["gather"](BANK)
    same(sha(compact({p:[x["name"],list(x["gold"].items())] for p,x in d.cases.items()})),S["RUBRICS"])
    same(sum(d.sources.values()),98)
    return {v["name"]:dict(v,prompt=p) for p,v in d.cases.items()}


def decisions(cases):
    p,r,get = sealed("choice-01")
    out = {}
    for i,k in enumerate(("sham","original","exchange")):
        c = cases["archive_logbook" if k=="original" else k]
        pair = []
        for pos,mode in ((2*i,"off"),(2*i+1,"on")):
            fields(p["jobs"][pos],name=k,mode=mode,index=pos,prompt_file_sha256=c["prompt"])
            row = get(pos)
            fields(row,token_ids=c["arms"]["k32"][0],prompt_ids=None,text=None)
            pair.append(row)
        choices = R["compare"](k,*pair,answer(c["gold"]))
        fields(r["pairs"][i],name=k,decisions=choices)
        out[k] = [dict(index=d["index"],prefix=d["prefix"],first_error=d["first_error_here"],
                       target_rank=next(v["rank"] for v in d["selected"] if v["id"]==d["expected"]),
                       target_minus_alternative=d["expected_minus_alternative"]["raw"]) for d in choices]
    return out


def negative(name,c):
    p,r,get = sealed(name)
    check(len(r["cases"])==3 and r["failures"][0]["index"]==2,"negative boundary")
    ids = c["arms"]["k32"][0]
    states = []
    for i,entry in enumerate(r["cases"]):
        fields(p["jobs"][i],index=i,name=c["name"],prompt_file_sha256=c["prompt"],mode=entry["mode"])
        x = get(i)
        fields(x,token_ids=entry["token_ids"],kv_group_size={"key":32,"value":64},reused_tokens=0,
               prompt_ids=None,text=None)
        z = S["classify"](x["token_ids"],c["gold"])
        fields(entry,predictions_sha256=stamp(x["token_ids"]),correct_positions=sum(z["fields"].values()),
               stop=z["stop_id"],visible_ids=z["stop_index"],exact=z["strict"])
        R["kv"]["verify"](x["active_kv"],"k32",c["prompt"],32704)
        states.append(x["active_kv"])
        if i<2:
            same(x["token_ids"],ids)
            same(entry["failures"],[])
    same(states[0],states[1])
    return x["token_ids"],dict(differing_indices=differences(x["token_ids"],ids),positions=sum(z["fields"].values()),
            losses=[k for k in c["gold"] if c["arms"]["k32"][1]["raw"][k] and not z["raw"][k]],
            absent=[k for k,v in z["present"].items() if not v],stop=z["stop_index"])


def contrast(cases):
    packs = A["load"](BANK)
    orders = A["analyze"](packs)["by_arm"]["k32"]["cases"]
    original,sham = (cases[k]["arms"]["k32"][0] for k in ("archive_logbook","sham"))
    same([stamp(original),stamp(sham)],[orders[k]["predictions_sha256"] for k in ("original","sham")])
    assisted = A["stream"](packs["schema-01"],5,"original","k32")
    same(assisted[:48],original[:48])
    same(assisted[48],220)
    check(orders["original"]["schema"]["recovered"] and orders["sham"]["schema"] is None,"schema scope")
    # Equality describes the suffix. The mechanism that produced it is unobserved.
    same(sham[42:49],assisted[49:56])
    same(sham[42:49],(answer(cases["sham"]["gold"])+[151645])[49:56])
    same(differences(original[42:48],sham[42:48]),list(range(6)))
    _,record,_ = sealed("digit-01")
    digit = J["audit"](BANK/"digit-01/data",record["plan_sha256"],record["evidence_sha256"],record)
    same(digit["digit_status"],"observed")
    same(digit["free"]["first_difference"],43)
    bf = digit["separate_free_bf16"]
    fields(bf,common_k32_prefix=48,emitted_at_48=220,matches_assisted_through_stop=True)
    return dict(stop_48_after_correct_seven=True,assisted_original_strict=bool(digit["assisted_only"]["result"]["strict"]),
                assisted_sham_observed=False,free_bf16_original_strict=bf["result"]["strict"],
                assisted_original_first_change=differences(original,assisted)[0],sham_equals_expected_last_including_stop=True,
                first_difference_g32=43,g32_other_history_positions=digit["stop_48"]["preceding_differences"],
                shared_forced_tail_ids=sum(a==b for a,b in zip(original[49:],sham[49:])),
                forced_tail_length=15)


def review():
    cases = controls()
    rows = [dict(case=k,arm=arm,**repair_bound(ids,c["gold"]))
            for k,c in cases.items() for arm,(ids,_,_) in c["arms"].items()]
    bad = [r for r in rows if not r["strict_stopped"]]
    same([len(rows),len(bad),sum(r["stop"] is not None for r in rows)],[22,10,19])
    same([(r["case"],r["arm"]) for r in bad if r["stop_only_prefix_viable"]],[("archive_logbook","k32")])
    check(all(r["stop_newline_end"] is not False for r in rows),"post-stop delimiter")
    check(not any(r["forced_digits"] for r in bad),"new post-stop digit")
    negatives = {}
    for study in ("early-02","tailv-01","lh-01","hsk-01"):
        case = "sham" if study in ("early-02","tailv-01") else "held_out_dictionary"
        negatives[study] = negative(study,cases[case])
    joint,key = [negatives[k][0] for k in ("lh-01","hsk-01")]
    same(differences(joint,key),[42,43,44,45,47,49,50,51,52,53,54])
    return dict(unique_demands=len(cases),profile_demands=len(rows),strict_failures=len(bad),
                stopped_failures=sum(x["stop"] is not None for x in bad),cap_failures=sum(x["stop"] is None for x in bad),
                stopped_all=sum(x["stop"] is not None for x in rows),forced_digits_in_failed_tails=sum(x["forced_digits"] for x in bad),
                failed_tail_ids=sum(x["forced"] for x in bad),failures=bad,
                free_margins=decisions(cases),history=contrast(cases),
                separate_negatives={k:v[1] for k,v in negatives.items()},common_dictionary_ids=42,
                unassisted_scores_changed=False,release_qualified=False,eligible_for_unseen=False)


if __name__=="__main__":
    print(json.dumps(review(),sort_keys=True,indent=2,allow_nan=False))
