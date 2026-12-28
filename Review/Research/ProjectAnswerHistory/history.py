"""Read only published K32-02. Explain score gains at equal vs differing output prefixes."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import re

INDEX="94a76b8a8bdac96859684776123919b6c6cae624873c6fbfca2f17c38f1f606b"
PLAN="da3677a94585ccdd188c5159dc19643c110428b5cbf3a977a5e3f9b270449d10"
EVIDENCE="ed4ac870c7ed7b1753d124b7f8c05eb6dbac3fe9561593b44a933926e150421b"
SEEDS={"archive_dictionary":523649717,"archive_logbook":523649910,
       "held_out_dictionary":731938404,"held_out_logbook":731938597}
STATIONS=("Alder","Birch","Cedar","Elm","Hazel","Maple","Oak","Pine")
STOPS=(151643,151645)


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def read(path,stamp):
    require(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<1<<20,"file")
    data=path.read_bytes()
    require(sha256(data).hexdigest()==stamp,"published file changed")
    return json.loads(data)


def order(name):
    # Replay the frozen station shuffle, without deriving order from either answer.
    if name not in SEEDS:
        require(name in ("baseline","agent_a","agent_b","chat"),"unknown case")
        return ("early","middle","late","private")
    rng=random.Random(SEEDS[name])
    rng.sample(range(100000,1000000),8)
    return tuple(STATIONS[i] for i in rng.sample(range(8),8))


def numeric(ids):
    """Qwen digits use 15..24. Treat any other ID as a run boundary."""
    return "".join(str(i-15) if 15<=i<=24 else " " for i in ids)


def visible(ids,record,labels):
    require(len(ids)==64 and all(type(i) is int and 0<=i<151936 for i in ids),"forced stream")
    h=sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()
    end=next((j for j,i in enumerate(ids) if i in STOPS),64)
    require(record["predictions_sha256"]==h and record["visible_ids"]==end and
            record["stop_id"]==(ids[end] if end<64 else None),"identity or stop")
    runs=numeric(ids[:end]).split()
    require(runs==re.findall("[0-9]+",record["visible_text"])==record["raw_runs"],"digit boundaries")
    valid=[t for t in runs if len(t)==6]
    fields={key:j<len(valid) and valid[j]==record["expected"][key] for j,key in enumerate(labels)}
    require(fields==record["fields"] and sum(fields.values())==record["correct_positions"],"frozen score")
    return ids[:end],set(valid).intersection(record["expected"].values())


def boundary(first,slot,left,right):
    """slot starts at zero. K32's verified digit and space stream gives its actual start."""
    start=slot*7
    if first<start:
        return "after_divergence"
    require(first<start+6 and first<len(left) and first<len(right),"expected a change within the gain")
    require(15<=right[first]<=24,"candidate digit")
    if 15<=left[first]<=24:
        return "digit_vs_digit"
    require(first==0,"unexpected non-digit branch")
    return "non_digit_vs_digit"


def examine(pair,streams):
    name=pair["name"]
    labels=order(name)
    a,b=pair["control"],pair["candidate"]
    expected=b["expected"]
    require(a["expected"]==expected and set(expected)==set(labels),"answer identities")
    left,g64=visible(streams[64],a,labels)
    right,k32=visible(streams["k32"],b,labels)
    # This specific K32 bank always emits a complete ordered prefix before EOS.
    # Refuse a different layout rather than assigning fields to guessed token spans.
    require(right and all(i==220 or 15<=i<=24 for i in right),"candidate token alphabet")
    count=len(right)//7+1
    words=" ".join(expected[k] for k in labels[:count])
    require(numeric(right)==words==b["visible_text"] and len(right)==7*count-1,"candidate alignment")
    first=next((i for i,(x,y) in enumerate(zip(streams[64],streams["k32"],strict=True)) if x!=y),None)
    require(pair["first_changed_index"]==first,"primary first difference")
    gained=[k for k in labels if b["fields"][k] and not a["fields"][k]]
    require(gained==pair["gained"] and all(not a["fields"][k] or b["fields"][k] for k in labels),
            "primary gain or loss")
    detail=dict(name=name,first_changed_index=first,gains=[])
    if gained:
        require(first is not None and first<min(len(left),len(right)),"no pre-stop divergence")
        for k in gained:
            pos=labels.index(k)
            kind=boundary(first,pos,left,right)
            if kind=="non_digit_vs_digit":
                require(a["visible_text"][0].isalpha(),"expected a leading word")
            detail["gains"].append(dict(field=k,slot=pos+1,history=kind))
    else:
        require(left==right,"unclassified pre-stop difference")
    return detail,expected,g64,k32


def review(root):
    """No model, tokenizer, other studies, earlier inputs or live folders required."""
    root=Path(root)
    meta=read(root/"index.json",INDEX)
    require(meta["study"]==dict(kind="selective",pin=PLAN,evidence=EVIDENCE,stopped=False),"registration")
    report=read(root/"verified.json",meta["report_sha256"])
    plan=read(root/"data"/"plan.json",PLAN)
    require(report["plan_sha256"]==PLAN and report["evidence_sha256"]==EVIDENCE and
            report["complete"] and not report["failures"],"incomplete replay")
    results=[]
    for n,pair in enumerate(report["pairs"][1:],1):
        require(pair["n"]==32704,"long pairs only")
        jobs=plan["jobs"][2*n:2*n+2]
        require(jobs[0]["prompt_file_sha256"]==jobs[1]["prompt_file_sha256"],"unmatched prompt")
        streams={}
        for i,job in enumerate(jobs,2*n):
            require(job["index"]==i and job["name"]==pair["name"] and job["n"]==32704,"case mapping")
            name=f"{i:02}.result.json"
            raw=read(root/"data"/name,meta["files"][name])
            streams[job["group"]]=raw["token_ids"]
        require(set(streams)=={64,"k32"},"both profiles required")
        results.append(examine(pair,streams))
    require(len({row["name"] for row,_,_,_ in results})==len(results)==8,"coverage")
    targets=set().union(*(set(expected.values()) for _,expected,_,_ in results))
    pooled_g=set().union(*(g for _,_,g,_ in results))
    pooled_k=set().union(*(k for _,_,_,k in results))
    history=Counter()
    appearances=Counter()
    joint=Counter()
    for row,expected,g64,k32 in results:
        for gain in row["gains"]:
            value=expected[gain["field"]]
            require(value in k32,"candidate target")
            where="same_reply" if value in g64 else "another_reply" if value in pooled_g else "absent"
            gain["g64_target_seen"]=where
            history[gain["history"]]+=1
            appearances[where]+=1
            joint[gain["history"],where]+=1
    return dict(plan=PLAN,evidence=EVIDENCE,pairs=len(results),fields=sum(len(x[1]) for x in results),
                replies_with_gains=sum(bool(x[0]["gains"]) for x in results),gains=sum(history.values()),
                history=dict(history),g64_target_seen=dict(appearances),
                cross_counts={h:{w:joint[h,w] for w in appearances} for h in history},
                distinct_targets=dict(requested=len(targets),g64=len(pooled_g),k32=len(pooled_k),
                                      new=len(pooled_k-pooled_g),lost=len(pooled_g-pooled_k)),
                cases=[x[0] for x in results])


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path,help="catalog's published k32-02 directory")
    print(json.dumps(review(parser.parse_args().archive),indent=2,allow_nan=False))
