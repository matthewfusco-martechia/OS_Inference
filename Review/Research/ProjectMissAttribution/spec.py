"""Fixed future contrast. This module reads public controls, never a device."""
from hashlib import sha256
from pathlib import Path
import json
import runpy

SOURCE = Path(__file__).resolve().with_name("review.py")
if SOURCE.resolve()!=SOURCE or sha256(SOURCE.read_bytes()).hexdigest()!="fb15a9404b99246bf6b26d4f4e4220a05f816ad30bbfec479e3ef039583fbb7b":
    raise ValueError("Changed evidence reader")
M = runpy.run_path(str(SOURCE))
check,same,fields,compact,sha,stamp = (M[k] for k in ("check","same","fields","compact","sha","stamp"))
KV = M["R"]["kv"]
DONOR = {2:"0c694b0ee703353d814d6334ba7bd4f87e3a9efb180f5d6a9d44da3198201911",
         6:"2c0fc790477db1828ed82c23a844f710a532e073bdc10e2f9a341dd27e41853d"}
START = 42


def anchors():
    cases = M["controls"]()
    p,r,get = M["sealed"]("choice-01")
    order,_,control = M["S"]["archive"](M["BANK"],"order-01")
    free,refs = {},{}
    for case,i,k in (("original",2,"archive_logbook"),("sham",0,"sham")):
        row,c = get(i),cases[k]
        fields(p["jobs"][i],index=i,mode="off",name=case,prompt_file_sha256=c["prompt"])
        ids = row["token_ids"]
        same(ids,c["arms"]["k32"][0])
        same(ids[:42],M["answer"](c["gold"])[:42])
        state = KV["verify"](row["active_kv"],"k32",c["prompt"],32704)
        fields(r["cases"][i]["state"],anchor_match=True,stop_index=48,prompt_sha256=c["prompt"],**state)
        j = 1 if i else 5
        fields(order["jobs"][j],index=j,group="k32",name=case,prompt_file_sha256=c["prompt"])
        same(control(f"{j:02}.result.json")["token_ids"],ids)
        refs[case] = dict(prompt_sha256=c["prompt"],choice_index=i,order_index=j,
                          ids_sha256=stamp(ids),prefill=state["prefill_sha256"],final=state["final_sha256"])
        free[case] = ids
    o,s = free["original"],free["sham"]
    gold = cases["sham"]["gold"]
    same([o[48],s[48]],[151645,151645])
    same(o[42:48],M["answer"](gold)[42:48])
    same(s[42:48],M["answer"](gold)[49:55])
    same(M["differences"](o[42:48],s[42:48]),list(range(6)))
    for word,mate in (("Birch","Cedar"),("Elm","Alder")):
        matches = lambda n: sorted(k for k,v in gold.items() if v[:n]==gold[word][:n])
        same(matches(1),sorted([word,mate]))
        same(matches(2),[word])
    for w,digest in DONOR.items():
        same(sha(compact(o[START:START+w])+b"\n"),digest)
    return refs,free


def design(refs):
    jobs = []
    for i,(name,w) in enumerate((("original",0),("sham",0),("sham",2),("sham",6))):
        jobs.append(dict(index=i,question=name,prompt_sha256=refs[name]["prompt_sha256"],
                         donor="original" if w else None,start=START if w else None,
                         width=w,donor_sha256=DONOR.get(w)))
    return dict(schema=1,order_index_sha256=M["S"]["INDEX"]["order-01"],choice_index_sha256=M["INDEX"]["choice-01"],
                checkpoint=M["S"]["MODEL"],profile="k32",length=32704,reused=0,proposals=64,
                refs=refs,jobs=jobs,assisted_only=True,may_launch=False)


def checkrow(row,job,plan,free):
    check(type(row) is dict and set(row)=={"job_sha256","index","proposals","consumed","cursors","active_kv"},
          "observation schema")
    i,name,w = job["index"],job["question"],job["width"]
    fields(row,index=i,job_sha256=stamp(job),cursors=list(range(32705,32768)))
    p = row["proposals"]
    check(type(p) is list and len(p)==64 and all(type(v) is int and 0<=v<151936 for v in p),"invalid proposals")
    expected = p[:63]
    expected[START:START+w] = free["original"][START:START+w]
    same(row["consumed"],expected)
    refs = plan["refs"][name]
    state = KV["verify"](row["active_kv"],"k32",job["prompt_sha256"],32704)
    same(state["prefill_sha256"],refs["prefill"])
    if not w:
        same(p,free[name])
        same(state["final_sha256"],refs["final"])


def match(a,b):
    # Only compare identical prompts. Input j can first change proposal j+1.
    common = next((i for i in range(63) if a["consumed"][i]!=b["consumed"][i]),63)
    same(a["proposals"][:common+1],b["proposals"][:common+1])
    equal = a["active_kv"]["final"]["sha256"]==b["active_kv"]["final"]["sha256"]
    check(equal==(common==63),"unexpected terminal state relation")


def classify(row,w,free):
    p,c = row["proposals"],row["consumed"]
    s,o = free["sham"],free["original"]
    stop = next((i for i,t in enumerate(p) if t in M["STOPS"]),None)
    reached = stop is None or stop>=48
    right_history = c[:48]==s[:42]+o[42:48]
    observed = None if not reached else ("stop" if stop==48 else "space" if p[48]==220 else "other")
    # ID 48 is never borrowed. A raw stop proposal before it censors that endpoint,
    # even when the supplied digit suppressed the stop in the input stream.
    return dict(width=w,first_stop_proposal=stop,substitutions=sum(x!=y for x,y in zip(c,p[:63])),
                first_changed_proposal=next((i for i,t in enumerate(p) if t!=s[i]),None),
                free_remaining_birch_digits=(p[44:48]==o[44:48]) if w==2 and reached else None,
                at_48=observed,after_intended_history=reached and right_history,
                free_elm_and_stop=(p[48:56]==[220]+s[42:49]) if reached and right_history else None)


def assess(rows,pin):
    """Check only normalized synthetic or independently authenticated future observations."""
    refs,free = anchors()
    plan = design(refs)
    same(pin,sha(compact(plan)+b"\n"))
    check(type(rows) is list and len(rows)==4,"need both controls and both interventions")
    try:
        for j,row in enumerate(rows):
            checkrow(row,plan["jobs"][j],plan,free)
        for a,b in ((1,2),(1,3),(2,3)):
            match(rows[a],rows[b])
    except (TypeError,KeyError,IndexError) as exc:
        raise ValueError("malformed receipt") from exc
    return dict(design_sha256=pin,conditional=[classify(rows[i],w,free) for i,w in ((2,2),(3,6))],
                identical_consumed_histories=rows[2]["consumed"]==rows[3]["consumed"],
                quality_credit=False,release_qualified=False)


if __name__=="__main__":
    plan = design(anchors()[0])
    print(json.dumps(dict(design=plan,design_sha256=sha(compact(plan)+b"\n")),sort_keys=True,indent=2))
