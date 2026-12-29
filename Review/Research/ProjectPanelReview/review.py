"""Offline contrasts over diagnostic archives and externally pinned panel_check replays."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

RUNNER = "c59c81cb8d01dd1a84c0574511849efec3a1696e4f9f8e41eeebacfd04bd5fa8"
HELPER = "52cf60dee55951698418f6a7946263df3e6026da0ad485f5cb29bbdaba2ebeca"
PANEL = "3063e6144e8d59468ca5bbd0259b25cbf3a9c892a46a5e991529d917f878accc"
STAGES = {
    "g64":"1459ae9f3e1c82b0681cc20bdede0b979b78c9739d0451d878e5ed0042e0e559",
    "k32":"45595e6d40f2deadba4925bc5a0b25e4b9c7fd788e127a8279852dd87d0ee52c",
    "v32":"4d8083a2365d6a10f44771cd6d47c1ee6f5d5452df19fa605ff04d797cd12914",
    "native":"3cb5ff1d85ad281e809b88eb13831381f0b8968b13d4f2d70fa219bbaebc46b0"}
WIDTHS = {"k32":{"key":32,"value":64},"v32":{"key":64,"value":32}}
DEFAULT = "19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754"
NATIVE = "59f87f1f65d961c198cf7c93dee17b50d89be24c9d153157d16b15adaf19bea1"
ORDER = "E0 A0 A1 E1 A0 E1 E0 A1 E1 A1 A0 E0 A1 E0 E1 A0".split()
EDGES = {"name_early":("E0","A0"),"name_late":("E1","A1"),
         "position_elm":("E0","E1"),"position_ash":("A0","A1")}
STOPS = (151643,151645)


def check(ok,why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def compact(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def unique(rows):
    check(len(rows)==len(dict(rows)),"duplicate field")
    return dict(rows)


def read(path,pin=None):
    check(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<4<<20,"unsafe input")
    raw = path.read_bytes()
    stamp = digest(raw)
    check(pin is None or stamp==pin,"file receipt mismatch")
    return json.loads(raw,object_pairs_hook=unique),stamp


def valid_sha(x):
    return type(x) is str and re.fullmatch("[0-9a-f]{64}",x) and x!="0"*64


def registration(p,prior):
    check(p["phase"]=="diagnostic" and p["schema"]==1 and p["panel"]==PANEL and
          p["runner"]==RUNNER and p["helper"]==HELPER,"only the frozen diagnostic is supported")
    cli,q = p["registered_cli"],p["qualification"]
    groups = ["g64"]
    if prior:
        check(prior["complete"] and q["diagnostic"]==prior["identity"],"wrong G64 registration")
        check(set(q)=={"seen","diagnostic"} and valid_sha(q["seen"]["plan"]) and
              valid_sha(q["seen"]["evidence"]),"missing screening reference")
        groups.append(q["seen"]["profile"])
        check(groups[1] in STAGES and groups[1]!="g64" and
              cli["g64"]==prior["identity"]["g64"] and p["objects"]==prior["objects"] and
              p["profile_inputs"]["g64"]==prior["assets"],"different control")
    else:
        check(q=={},"control phase required")
    check(set(cli)==set(groups) and all(valid_sha(x) for x in cli.values()) and
          len(set(cli.values()))==len(groups) and p["stage"]=={k:STAGES[k] for k in groups},
          "unregistered diagnostic stage")
    jobs = p["jobs"]
    check(len(jobs)==16*len(groups),"wrong schedule size")
    order = [(i,k) for i in range(16) for k in (groups if i%4 in (0,3) else groups[::-1])]
    prompts = {}
    for idx,(job,(i,key)) in enumerate(zip(jobs,order,strict=True)):
        check((job["index"],job["panel_index"],job["group"],job["n"],job["name"])==
              (idx,i,key,32704,f"reserved_{i:02}"),"unregistered case or order")
        check(job["checkpoint"]==(NATIVE if key=="native" else DEFAULT) and
              job["allocated"]==33792*(48640 if key in WIDTHS else 46080),
              "wrong profile or cache allocation")
        sha = job["prompt_file_sha256"]
        check(valid_sha(sha) and prompts.setdefault(i,sha)==sha,"unmatched pair")
        if prior and key=="g64":
            old = prior["jobs"][i]
            check(dict(job,index=i)==old,"control job drift")
    check(len(set(prompts.values()))==16,"duplicate prompt")
    return groups


def classify(row,ids,label):
    """Preserve the panel score. Digit-only diagnoses never turn a miss into a hit."""
    target = row["expected"][label]
    check(set(row["expected"])=={label} and re.fullmatch("[0-9]{6}",target),"reference format")
    text = row["visible_text"]
    runs = re.findall(r"\d+",text)
    fields = re.findall(r"(?<!\d)\d{6}(?!\d)",text)
    end = next((i for i,t in enumerate(ids) if t in STOPS),64)
    exact = text.split()==[target]
    bare = bool(re.fullmatch("[0-9]{6}",text.strip()))
    expected = dict(visible_ids=end,visible=bool(text.strip()),stopped=end<64,
                    stop_id=ids[end] if end<64 else None,raw_runs=runs,exact=exact,format_ok=bare,
                    fields={label:bool(fields) and fields[0]==target},
                    raw_slot_correct={label:bool(runs) and runs[0]==target})
    check(compact({k:row[k] for k in expected})==compact(expected),"score or stop disagreement")
    if all(15<=i<=24 for i in ids[:end]):
        check(text=="".join(str(i-15) for i in ids[:end]),"digit stream disagreement")
    digits = "".join(runs)
    if exact:
        kind = "correct"
    elif not text.strip():
        kind = "empty"
    elif digits==target:
        kind = "right_digits_wrong_format"
    elif digits.startswith(target):
        kind = "trailing_digits"
    elif digits and target.startswith(digits):
        kind = "short_prefix"
    elif row["details"]["other_station"]:
        kind = "other_record"
    elif bare:
        kind = "wrong_six_digits"
    else:
        kind = "other_malformed"
    first = next((i for i in range(max(len(digits),6)) if digits[i:i+1]!=target[i:i+1]),None)
    return dict(exact=exact,kind=kind,first_digit_error=first,format_ok=bare,visible_ids=end,
                unpadded_six=bare and text==text.strip(),
                stopped=end<64,stop_id=expected["stop_id"])


def difference(x,y):
    a,b = x["ids"],y["ids"]
    different = [i for i in range(64) if a[i]!=b[i]]
    first = different[0] if different else None
    stop = min(x["score"]["visible_ids"],y["score"]["visible_ids"])
    phase = ("same_64" if first is None else "after_stop" if first>stop else
             "at_stop" if first==stop else "first_id" if first==0 else "before_stop")
    return dict(delta=int(y["score"]["exact"])-int(x["score"]["exact"]),
                first_difference=first,phase=phase,different_ids=len(different))


def load(args,prior=None,partial=False):
    folder,pin,evidence,report,report_pin = args
    root = Path(folder)
    check(not root.is_symlink() and all(valid_sha(s) for s in (pin,evidence,report_pin)),"invalid pin")
    plan,_ = read(root/"plan.json",pin)
    groups = registration(plan,prior)  # Reject confirmation before opening any replay or row.
    review,_ = read(Path(report),report_pin)
    check(review["phase"]=="diagnostic" and review["plan_sha256"]==pin and
          review["evidence_sha256"]==evidence and review["qualification"]==plan["qualification"],
          "replay binding")
    jobs,count = plan["jobs"],len(review["rows"])
    check(0<count<=len(jobs) and review["processes"]==count and
          review["pending_indices"]==list(range(count,len(jobs))) and
          ((review["complete"] is True and count==len(jobs)) or (partial and review["complete"] is False)),
          "missing or partial replay")
    check(all(x==dict(name=x["name"],quality_loss=True) for x in review["failures"]),
          "failed resource or privacy check")
    if review["failures"]:
        check(prior is not None and count%2==0 and len(review["failures"])==1 and
              review["failures"][0]["name"]==jobs[count-1]["name"],
              "quality failure must end the diagnostic on the failed pair")
    previous,files,cells = pin,{"plan.json":pin},{}
    targets = {}
    for idx,row in enumerate(review["rows"]):
        j = jobs[idx]
        i,k = j["panel_index"],j["group"]
        name,code = j["name"],ORDER[i]
        label = "Elm" if code[0]=="E" else "Ash"
        pos = (14050,18138)[int(code[1])]
        check((row["document"],row["name"],row["group"],row["kind"],row["position"])==
              (i//4,name,k,"single",pos) and row["foreign_markers"] is False and
              0<row["sampled_peak_gib"]<12,"case metadata")
        records = []
        for key in ("attempt","result","trace"):
            path = f"{idx:02}.{key}.json"
            obj,files[path] = read(root/path)
            records.append(obj)
        attempt,result,trace = records
        check(attempt==dict(index=idx,plan=pin,previous=previous) and trace["previous_sha256"]==previous and
              trace["command"]==j["command"] and trace["index"]==idx and
              trace["binary_sha256"]==plan["registered_cli"][k] and
              trace["checkpoint_sha256"]==j["checkpoint"],"broken trial chain")
        previous = files[f"{idx:02}.trace.json"]
        ids = result["token_ids"]
        check(result["prompt_ids"] is result["text"] is None and result["reused_tokens"]==0 and
              result["kv_bits"]==4 and result["kv_allocated_bytes"]==j["allocated"] and
              result["kv_group_size"]==WIDTHS.get(k,64) and len(ids)==64 and
              all(type(t) is int and 0<=t<151936 for t in ids) and
              digest(compact(ids))==row["predictions_sha256"],"prediction identity")
        if prior and k=="g64":
            check(ids==prior["cells"][i,"g64"]["ids"],"different 64-ID control")
        score = classify(row,ids,label)
        target = row["expected"][label]
        check(targets.setdefault(i//4,target)==target and
              (not prior or prior["targets"][i//4]==target),"inconsistent within-document answer")
        cells[i,k] = dict(ids=ids,score=score)
    check(set(files)=={p.name for p in root.iterdir()} and digest(compact(files)+b"\n")==evidence,
          "extra files or changed evidence")
    contrasts = {}
    if prior:
        check(len(review["pairs"])==count//2,"missing matched pair")
        for i,pair in enumerate(review["pairs"]):
            contrast = difference(cells[i,"g64"],cells[i,groups[1]])
            check(pair["name"]==jobs[2*i]["name"] and pair["first_changed_index"]==contrast["first_difference"]
                  and pair["different_ids"]==contrast["different_ids"],"paired comparison disagreement")
            contrasts[i] = contrast
    return dict(identity=dict(plan=pin,evidence=evidence,g64=plan["registered_cli"]["g64"]),
                jobs=jobs,objects=plan["objects"],assets=plan["profile_inputs"]["g64"],targets=targets,
                arm=groups[-1],cells=cells,changes=contrasts,report=report_pin,complete=review["complete"])


def document(study,d):
    key = study["arm"]
    cells = {ORDER[i]:v for (i,k),v in study["cells"].items()
             if k==key and i//4==d and (k=="g64" or i in study["changes"])}
    edges = {e:difference(cells[a],cells[b]) for e,(a,b) in EDGES.items() if a in cells and b in cells}
    def reversal(axis):
        signs = [x["delta"] for e,x in edges.items() if e.startswith(axis)]
        return set(signs)=={-1,1} if len(signs)==2 else None
    scores = {k:v["score"] for k,v in cells.items()}
    return dict(scored=len(scores),planned=4,correct=sum(v["exact"] for v in scores.values()),
                contrasts_measured=len(edges),contrasts_planned=len(EDGES),
                errors=dict(Counter(v["kind"] for v in scores.values() if not v["exact"])),
                malformed=sum(not v["format_ok"] for v in scores.values()),
                no_stop=sum(not v["stopped"] for v in scores.values()),cells=scores,
                contrasts=edges,name_reversal=reversal("name"),position_reversal=reversal("position"))


def analyze(control,paired=None,partial=False):
    base = load(control,partial=partial)
    other = load(paired,base,partial) if paired else None
    docs = []
    for d in range(4):
        left = document(base,d)
        item = dict(document=d,g64=left)
        if other:
            right = document(other,d)
            item[other["arm"]] = right
            item["matched"] = {ORDER[i]:v for i,v in other["changes"].items() if i//4==d}
            item["direction_flips"] = [e for e,v in right["contrasts"].items()
                                      if v["delta"]*left["contrasts"][e]["delta"]<0]
        docs.append(item)
    receipts = {x["arm"]:dict(x["identity"],replay=x["report"],complete=x["complete"])
                for x in (base,other) if x}
    return dict(receipts=receipts,documents=docs,planned_documents=4,
                scope="Descriptive only. Four dependent cells per document. Each signed change is "
                      "Ash minus Elm or late minus early. A reversal requires opposite nonzero changes.")


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for arg in ("--control","--paired"):
        p.add_argument(arg,nargs=5,required=arg=="--control",
                       metavar=("DIR","PLAN_SHA","EVIDENCE_SHA","REPORT","REPORT_SHA"))
    p.add_argument("--partial",action="store_true",help="show verified prefixes without filling missing cells")
    print(json.dumps(analyze(**vars(p.parse_args())),indent=2,allow_nan=False))
