"""No-dependency first-divergence replay. Reads only the two original station documents
and saved predictions for the seen station, baseline and agent B cases.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]/"docs/prefill/project-cycle/evidence"
SOURCES = {"groups-comparison":[2,3,4,5,10,11,14,15],
           "precision":[0,1,2,3,8,9,12,13],"recall":[0,1]}
PINS = "4a4a0381e27c6d6f424f97f28e905eb0a693e361007cf1e7108b6d54a1248ce3"
PREFIX = "35fe9be181b0c708d14b331970e9bf7f7bb70c5c31876d8d22afb127504b1533"
STOPS = {151643,151645}
ROLES = ("Elm","Maple","Oak")
DOCS = ("dictionary","logbook")


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def compact(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def frozen():
    names = [key+"/records/"+n for key,ids in SOURCES.items()
             for n in ["plan.json"]+[f"{i:02}.result.json" for i in ids]]
    # Original wording controls only. Never call the panel, recall or wording generators.
    names.extend(["wording/00.ids.json","wording/03.ids.json"])
    raw = {k:(BASE/k).read_bytes() for k in names}
    require(digest(compact({k:digest(v) for k,v in raw.items()}))==PINS,"historical inputs changed")
    return {k:json.loads(v) for k,v in raw.items()}


def visible(ids):
    require(type(ids) is list and len(ids)==64 and all(type(x) is int and 0<=x<151936 for x in ids),
            "64 valid prediction IDs required")
    end = next((i for i,v in enumerate(ids) if v in STOPS),64)
    return ids[:end]


def digits(ids):
    return "".join(str(v-15) if 15<=v<=24 else " " for v in ids)


def difference(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y),None)


def extract(records,d):
    job = records["recall/records/plan.json"]["jobs"][d]
    base = records[f'wording/{job["original"]:02}.ids.json']
    rows = records[f"recall/records/{d:02}.result.json"]["rows"]
    turns = job["turns"]
    require(job["document"]==DOCS[d] and job["split"]=="archive" and len(base)==32704 and
            digest(compact(base))==turns[0]["prompt_sha256"],"wrong reference")
    require(rows[0]["token_ids"]==rows[-1]["token_ids"] and
            [r["reused_tokens"] for r in rows]==[0]+[30660]*9,"list or reuse disagreement")
    named={t["name"]:r["token_ids"] for t,r in zip(turns,rows,strict=True)}
    codes={}
    for name,pos in job["positions"].items():
        start = pos+(9 if name=="Alder" else 8)
        val = digits(base[start:start+6])
        require(val.isdigit() and base[start+6]==198,"ambiguous code")
        codes[name]=val
    require(len(set(codes.values()))==8 and job["positions"]["Elm"]==14050 and
            job["positions"]["Maple"]==22858 and job["positions"]["Oak"]==27424,"geometry")
    return job,base,codes,named


def history(prefix=None):
    records = frozen()
    singles = {}
    for d,name in enumerate(DOCS):
        job,_,codes,answers = extract(records,d)
        a,b = answers["Elm"],answers["Maple"]
        require(visible(a)==visible(b) and digits(visible(a))==codes["Maple"] and
                digits(visible(answers["Oak"]))==codes["Oak"] and codes["Elm"][0]!=codes["Maple"][0],
                "not a registered first-ID substitution")
        singles[name] = dict(placed=job["positions"],elm_code=codes["Elm"],maple_code=codes["Maple"],
                             expected_first=int(codes["Elm"][0])+15,actual_first=a[0],
                             first_incorrect_id=0,first_elm_vs_maple_difference=difference(a,b),
                             stop_index=len(visible(a)),correct_elm=False,correct_maple=True)
    streams={}
    for study in ("precision","groups-comparison"):
        jobs = records[study+"/records/plan.json"]["jobs"]
        for i in SOURCES[study]:
            row = records[f"{study}/records/{i:02}.result.json"]
            job = jobs[i]
            name = job["name"]
            require(name in ("archive_dictionary","archive_logbook","baseline","agent_b"),"outside seen cases")
            arm = ("bf16" if job.get("bits")==16 else "g32" if job.get("group")==32 else "g64")
            data = streams.setdefault(name,{"prompt":job["prompt_file_sha256"]})
            require(data["prompt"]==job["prompt_file_sha256"] and row["reused_tokens"]==0,
                    "mismatched prompts or state")
            ids = row["token_ids"]
            require(data.get(arm,ids)==ids,"G64 comparison disagreement")
            data[arm]=ids
    comparisons={}
    for name,data in streams.items():
        reference = data["g64"]
        per_arm = {}
        for arm in ("g64","g32","bf16"):
            ids = data[arm]
            shown = visible(ids)
            runs = digits(shown).split()
            per_arm[arm] = dict(first_id=ids[0],first_difference_vs_g64=difference(reference,ids),
                stop_index=len(shown) if len(shown)<64 else None,first_runs=runs[:8],
                begins_with_digit=15<=ids[0]<=24,forced_ids_sha256=digest(compact(ids)))
        if name in ("baseline","agent_b"):
            prior = per_arm["g64"]["first_runs"]
            require(len(prior)==4 and all(len(v)==6 for v in prior) and
                    per_arm["g32"]["first_runs"][:4]==prior,"unexpected historical project outcome")
            per_arm["g32"]["control_fields_present_in_order"] = True
        comparisons[name]=per_arm
    if prefix:
        raw = prefix.read_bytes()
        require(digest(raw)==PREFIX,"unexpected completed prefix")
        replay=json.loads(raw)
        require(replay["processes"]==6 and not replay["failures"] and replay["partial"],"invalid prefix")
        for pair in replay["pairs"][1:]:
            key = pair["name"]
            control = comparisons[key]["g64"]
            require(pair["control"]["predictions_sha256"]==control["forced_ids_sha256"] and
                    pair["candidate"]["exact"] and pair["first_changed_index"]>control["stop_index"],
                    "unexpected K32 prefix result")
            comparisons[key]["k32_report_only"]=dict(first_difference_vs_g64=pair["first_changed_index"],
                                                      stop_index=pair["candidate"]["visible_ids"])
    return dict(input_set=PINS,optional_k32_report=PREFIX if prefix else None,
                archive_singles=singles,seen_comparisons=comparisons,
                scope="Digit runs are descriptive. Original scores stand. A first-ID change precedes "
                      "native generation. Later divergence does not rule out a changed prompt cache.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--k32-prefix",type=Path)
    print(json.dumps(history(p.parse_args().k32_prefix),indent=2,allow_nan=False))
