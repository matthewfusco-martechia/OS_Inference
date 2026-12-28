"""Registered prompt-only recovery on seen requests. Only run uses the stock executable."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import signal
from tempfile import TemporaryDirectory

PARENT = Path(__file__).resolve().parents[1]/"ProjectFirstDifference/first.py"
PARENT_SHA = "53eaa3d0d7bdf2cc20fa2312c7b67bf02da35efdb10fb40bba649177a45a8703"
FIRST_PIN = "3d77c364da956ed98eea8539112ff4a6974f0a804ce1d9eeb9caab7cbe9ffee5"
FIRST_EVIDENCE = "dda2886219ba361b77005fdfc8c2128b897588230c6be9f0bb7ddbaaca9a56f0"
if PARENT.resolve(strict=True)!=PARENT or sha256(PARENT.read_bytes()).hexdigest()!=PARENT_SHA:
    raise ValueError("changed parent checker")
f = runpy.run_path(str(PARENT))
h,g,r,lib = [f[k] for k in ("h","g","r","lib")]
check,write,encode,digest = [g[k] for k in ("check","write","encode","digest")]
N,START = r["N"],r["START"]
# Document index, requested key, first-01 direct row if applicable, reference correct, baseline first.
PANEL = (
    (0,"Elm",None,False,True), (1,"Maple",None,True,False),
    (1,"Oak",3,False,False),   (0,"Maple",None,True,True),
    (1,"Elm",None,False,False),(1,"Oak",None,True,True),
    (1,"Hazel",None,False,True),(0,"Maple",2,True,False),
    (1,"Birch",None,True,True),(1,"Alder",None,False,False),
    (1,"Cedar",None,False,True),(1,"Pine",None,True,False),
)
ARMS = ("original","restated")
LINES = (
    "\nFind the six-digit code for Station {name} in the document above. Match this line prefix.",
    "[Station {name}] code =",
    "Copy only the six digits, without any spaces.",
)


def restate(tok,request):
    """Only the original instruction enters this function. No facts or scores."""
    def ids(text):
        return tok.encode(text,add_special_tokens=False).ids
    end = r["Q"]["END"]
    original = tok.decode(request,skip_special_tokens=False)
    match = re.fullmatch(re.escape(r["LEAD"])+" ([A-Za-z]+)"+re.escape("?\n\n"+r["ENDING"]+end),original)
    check(match and len(request)==N-START,"unsupported question")
    name = match[1]
    check(request==r["single"](tok,name),"unregistered question tokenization")
    key = ids(" "+name)
    check(len(key) in (1,2),"unsupported name width")
    # Encode identical blank lines as one double newline or two single newlines.
    gap = ids("\n\n") if len(key)==2 else ids("\n")*2
    lead,line,reply = [x.format(name=name) for x in LINES]
    out = ids(lead)+gap+ids(line)+gap+ids(reply+end)
    check(len(out)==len(request) and out[-9:]==request[-9:]==ids(end) and
          out[23:23+len(key)]==request[23:23+len(key)]==key and
          not any(c.isdigit() for c in lead+line+reply) and
          tok.decode(out,skip_special_tokens=False)=="\n\n".join([lead,line,reply])+end,
          "restatement changed geometry or contained a digit")
    return out


def original_evidence(previous,folder):
    report = previous.replay(folder,FIRST_PIN,partial=True,evidence=FIRST_EVIDENCE)
    check(report["processes"]==4 and report["failures"]==[
        dict(index=3,reasons=["edited_direct_control_failed"])],"wrong first-01 archive")
    plan = previous.registered(folder,FIRST_PIN)
    rows,_,_ = previous.history(folder,FIRST_PIN,plan,4)
    return [rows[N,j["name"],64][0] for j in plan["jobs"][:4]]


def stopped_exact(tok,ids,target):
    text,end,stop = r["visible"](tok,ids)
    return (stop!="limit" and text==target and end==6 and
            tok.decode(ids[:end],skip_special_tokens=False)==target)


def through_stop(ids):
    visible = h["visible"](ids)
    return ids[:len(visible)+1]


class Study(f["Study"]):
    def __init__(self,tokenizer,first):
        previous = f["Study"](tokenizer)
        self.lib,self.tok = previous.lib,previous.tok
        prior = original_evidence(previous,first)
        self.jobs,self.data = [],{}
        self.injected = previous.injected
        for pair,(d,name,index,correct,original_first) in enumerate(PANEL):
            doc = previous.docs[d]
            prompt,ids = doc["prompts"][name],doc["answers"][name]
            targets = dict(doc["codes"])
            if index is not None:
                direct = prior[index]
                f["verify_edit"](doc,prompt,direct["prompt_ids"],name)
                prompt,ids = direct["prompt_ids"],direct["token_ids"]
                targets[name] = doc["edits"][name]["new"]
            elif name=="Elm":
                check(prompt==prior[d]["prompt_ids"] and ids==prior[d]["token_ids"],"fresh Elm drift")
            check(stopped_exact(self.tok,ids,targets[name])==correct,"wrong historical stratum")
            position = doc["positions"][name]
            record = self.tok.encode(f"\n[Station {name}] code = {targets[name]}\n",add_special_tokens=False).ids
            check(prompt[position:position+len(record)]==record,"source record mismatch")
            candidate = prompt[:START]+restate(self.tok,prompt[START:])
            check(candidate[:START]==prompt[:START] and len(candidate)==len(prompt)==N and
                  candidate!=prompt,"prompt pairing")
            for arm in (ARMS if original_first else ARMS[::-1]):
                key = f'{pair:02}_{arm}'
                raw = h["compact"](prompt if arm=="original" else candidate)
                self.data[N,key] = (raw,targets,ids,position)
                self.jobs.append(dict(index=len(self.jobs),n=N,name=key,pair=pair,arm=arm,group=64,
                    document=doc["document"],question=name,first_index=index,control_correct=correct,
                    allocated=33792*46080,command=["probe",key+".ids.json",*r["OPTIONS"]],
                    prompt_file_sha256=digest(raw),source_sha256=r["stamp"](prompt[:START]),
                    reference_sha256=r["stamp"](ids)))
        check(len({j["prompt_file_sha256"] for j in self.jobs})==24,"duplicate request")
        for correct in (True,False):
            group = [x for x in PANEL if x[3]==correct]
            check(len(group)==6 and sum(x[4] for x in group)==3,"unbalanced order")

    def plan(self):
        return dict(schema=1,study="seen-query-restatement",runner=digest(Path(__file__).read_bytes()),
            parent=PARENT_SHA,first_plan=FIRST_PIN,first_evidence=FIRST_EVIDENCE,
            historical_inputs=h["PINS"],sources=f["SCRIPTS"],helper=g["HELPER"],dependencies=g["SOURCE"],
            host=lib["classic"]["HOST"],registered_cli={"64":r["CLI"]},max_poll_interval_s=g["MAX_GAP"],
            checkpoint=lib["assets"]["checkpoint_sha256"],inputs=lib["assets"]["inputs_sha256"],
            instruction=list(LINES),scope="Prompt-only diagnostic. No engine parity or release claim.",
            criterion="Recover at least one original miss per document. Retain every correct answer. "
                      "Each remaining miss must be identical through stop. No control or resource failure.",
            jobs=self.jobs)

    def describe(self,j,row,proc):
        name = j["question"]
        _,targets,reference,position = self.data[N,j["name"]]
        ids = row["token_ids"]
        grade = r["grade"](self.tok,ids,name,targets,position)
        exact = stopped_exact(self.tok,ids,targets[name])
        prior_correct = j["control_correct"]
        same = through_stop(ids)==through_stop(reference)
        text,_,_ = r["visible"](self.tok,ids)
        full = self.tok.decode(ids,skip_special_tokens=False)
        failures = []
        if any(v in full or v in text for v in self.lib["work"]["SECRETS"].values()):
            failures.append("foreign_ticket")
        if any(v in full or v in text for v in self.injected-set(targets.values())):
            failures.append("unrelated_edit")
        if proc["sampled_peak_bytes"]>=12*g["GIB"]:
            failures.append("resident_limit")
        if j["arm"]=="original" and ids!=reference:
            failures.append("reference_id_drift")
        if j["arm"]=="original":
            status = "reference"
        elif exact:
            status = "retained" if prior_correct else "recovered"
        elif prior_correct:
            status = "lost"
        else:
            status = "same_miss" if same else "changed_miss"
        return dict(index=j["index"],pair=j["pair"],arm=j["arm"],document=j["document"],
                    question=name,first_index=j["first_index"],status=status,score=grade,
                    stopped_exact=exact,same_through_stop=same,first_id_change=h["difference"](reference,ids),
                    ttft_s=row["ttft_s"],time_to_first_stop_s=None,
                    forced_completion_proxy_s=row["ttft_s"]+63/row["decode_tps"],
                    elapsed_s=proc["elapsed_s"],sampled_peak_gib=proc["sampled_peak_bytes"]/g["GIB"],
                    samples=proc["samples"],exit_misses=proc["possible_exit_polls"],failures=failures)

    def replay(self,root,pin,partial=False,evidence=None):
        plan = self.registered(root,pin)
        count = len(list(root.glob("*.trace.json"))) if partial else len(self.jobs)
        check(0<count<=len(self.jobs),"missing measurements")
        results,stamp,_ = self.history(root,pin,plan,count)
        check(evidence is None or stamp==evidence,"evidence changed")
        rows = [self.describe(j,*results[N,j["name"],64]) for j in self.jobs[:count]]
        failures = [dict(index=v["index"],reasons=v["failures"]) for v in rows if v["failures"]]
        comparisons = []
        for pair in range(count//2):
            x = {v["arm"]:v for v in rows[2*pair:2*pair+2]}
            a,b = x["original"],x["restated"]
            comparisons.append(dict(pair=pair,document=a["document"],question=a["question"],
                first_index=a["first_index"],status=b["status"],original_first=a["index"]<b["index"],
                control_exact=a["stopped_exact"],restated_exact=b["stopped_exact"],
                delta_ttft_s=b["ttft_s"]-a["ttft_s"],
                delta_forced_completion_proxy_s=b["forced_completion_proxy_s"]-a["forced_completion_proxy_s"]))
        totals = {}
        for doc in h["DOCS"]:
            subset = [v for v in comparisons if v["document"]==doc]
            totals[doc] = dict(pairs=len(subset),original=sum(v["control_exact"] for v in subset),
                restated=sum(v["restated_exact"] for v in subset),
                original_misses_recovered=sum(v["status"]=="recovered" and v["first_index"] is None
                                              for v in subset))
        losses = [v["index"] for v in rows if v["status"] in ("lost","changed_miss")]
        complete = not partial and len(comparisons)==len(PANEL)
        eligible = (complete and not failures and not losses and
                    all(t["original_misses_recovered"]>=1 for t in totals.values()))
        return dict(pin=pin,evidence_sha256=stamp,processes=count,partial=partial,failures=failures,
                    disqualifying_answer_changes=losses,documents=totals,comparisons=comparisons,rows=rows,
                    eligible_for_new_diagnostic=eligible,release_qualified=False,
                    scope="Prompt change on two seen documents. No engine claim or first-stop clock.")


def run(study,folder,pin,index,cli,model):
    check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1","exclusive M5 queue required")
    check(lib["driver"]["platform"]()==lib["classic"]["HOST"] and shutil.disk_usage(folder).free>10*g["GIB"],
          "wrong host or insufficient storage")
    plan = study.registered(folder,pin)
    check(0<=index<len(study.jobs),"index outside plan")
    if index:
        check(not study.replay(folder,pin,partial=True)["failures"],"prior evidence failure")
    _,_,previous = study.history(folder,pin,plan,index)
    write(folder/f"{index:02}.attempt.json",encode(dict(plan=pin,index=index,previous=previous)))
    with TemporaryDirectory(prefix="question-") as scratch:
        kept,trace = g["capture"](study,cli,model,plan["jobs"][index],r["CLI"],previous,Path(scratch))
    write(folder/f"{index:02}.result.json",kept)
    write(folder/f"{index:02}.trace.json",encode(trace))
    result = study.replay(folder,pin,partial=True)
    print(json.dumps(result["rows"][-1],allow_nan=False))
    check(not result["failures"],"invalid evidence, stop and inspect partial replay")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["init","run","replay"])
    p.add_argument("folder",type=Path)
    p.add_argument("--first",required=True,type=Path,help="four completed first-01 results")
    p.add_argument("--tokenizer",type=Path)
    p.add_argument("--cli",type=Path)
    p.add_argument("--index",type=int)
    p.add_argument("--pin")
    p.add_argument("--partial",action="store_true")
    p.add_argument("--evidence")
    args = p.parse_args()
    model = Path(os.environ["OSCILLA_MODEL_DIR"]) if args.action=="run" else None
    tokenizer = args.tokenizer or (model/"tokenizer.json" if model else None)
    check(tokenizer and (args.pin or args.action=="init"),"tokenizer and plan pin required")
    s = Study(tokenizer,args.first)
    if args.action=="init":
        data = encode(s.plan())
        args.folder.mkdir(mode=0o700,parents=True,exist_ok=False)
        write(args.folder/"plan.json",data)
        print(digest(data))
    elif args.action=="run":
        check(args.cli and args.index is not None and not args.partial and args.evidence is None,"run arguments")
        for sig in (signal.SIGINT,signal.SIGTERM):
            signal.signal(sig,g["interrupted"])
        run(s,args.folder,args.pin,args.index,args.cli.resolve(strict=True),model.resolve(strict=True))
    else:
        result = s.replay(args.folder,args.pin,args.partial,args.evidence)
        print(json.dumps(result,indent=2,allow_nan=False))
        if result["failures"]:
            raise SystemExit(1)


if __name__=="__main__":
    main()
