"""One-token interventions on two already seen prompts. Only run invokes a device."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = {
    "ProjectG32Check/g32.py":"1610d2d84391af27cda3c573caee89820517a448c982afac1802c9f54abc803c",
    "ProjectRecall/recall.py":"6a9d0dca7210a603b9aa2ad2fc52fd728ce8c6b08001701d935aa6843ac59d98",
    "ProjectFirstDifference/history.py":"e6b31bf78da4eb0b2e7c1f2cc78c92fb4e2bf01da6252c36ec06aecea39cb6cf",
}


def trusted(name):
    path = ROOT/"Research"/name
    if path.resolve(strict=True)!=path or sha256(path.read_bytes()).hexdigest()!=SCRIPTS[name]:
        raise ValueError("unregistered helper")
    return runpy.run_path(str(path))


g = trusted("ProjectG32Check/g32.py")
lib = g["library"](ROOT)
r = trusted("ProjectRecall/recall.py")
h = trusted("ProjectFirstDifference/history.py")
check,digest,encode,write = [g[x] for x in ("check","digest","encode","write")]
N, START, LEAD = 32704,32656,16  # Qwen digit token for 1
ORDER = (
    (0,"anchor",None),(1,"anchor",None),
    (0,"direct","Maple"),(1,"direct","Oak"),(1,"test","Oak"),(0,"test","Maple"),
    (0,"direct","Oak"),(1,"direct","Maple"),(1,"test","Maple"),(0,"test","Oak"),
    (1,"restore",None),(0,"restore",None),
)


def changed(a,b):
    return [i for i,(u,v) in enumerate(zip(a,b,strict=True)) if u!=v]


def prepare(tok,d,records):
    job,base,codes,answers = h["extract"](records,d)
    singletons = {key:base[:START]+r["single"](tok,key) for key in codes}
    prompts = dict(singletons,list=base)
    for turn in job["turns"]:
        check(r["stamp"](prompts[turn["name"]])==turn["prompt_sha256"],"original turn drift")
    r["unpack"](tok,records[f"recall/records/{d:02}.result.json"],job,dict(prompts=prompts))
    for label,code in codes.items():
        offset = job["positions"][label]
        raw = tok.encode(f"\n[Station {label}] code = {code}\n",add_special_tokens=False).ids
        check(base[offset:offset+len(raw)]==raw and code[0]!="1","record layout or lead")
    for label in h["ROLES"]:
        target = "Maple" if label=="Elm" else label
        code = codes[target]
        check(h["digits"](h["visible"](answers[label]))==code and
              r["visible"](tok,answers[label])[:2]==(code,6),"archived answer drift")
    variants = {}
    for label,pos in (("Maple",22866),("Oak",27432)):
        check(changed(singletons["Elm"],singletons[label])==[32679] and
              pos==job["positions"][label]+8,"intervention alignment")
        old = codes[label]
        new = "1"+old[1:]
        check(tok.encode(new,add_special_tokens=False).ids==[LEAD]+base[pos+1:pos+6],"digit layout")
        variants[label]=dict(position=pos,old=old,new=new)
    return dict(document=job["document"],positions=job["positions"],codes=codes,answers=answers,
                prompts=singletons,edits=variants)


def verify_edit(source,original,prompt,edit):
    intervention = source["edits"].get(edit)
    check(len(prompt)==N and changed(original,prompt)==([intervention["position"]] if intervention else []),
          "edit footprint")
    runs = h["digits"](prompt)
    for label,variant in source["edits"].items():
        active = label==edit
        check(runs.count(variant["old"])==int(not active) and runs.count(variant["new"])==int(active)
              and (not active or prompt[variant["position"]]==LEAD),"stale or misplaced input code")


class Study(g["Study"]):
    def __init__(self,tokenizer):
        # Limit the parent helper to stock collection and trace validation. No old panel generator.
        self.lib, self.tok = lib,lib["work"]["tokenizer"](tokenizer)
        records = h["frozen"]()
        self.docs = [prepare(self.tok,d,records) for d in (0,1)]
        self.injected = {v["new"] for doc in self.docs for v in doc["edits"].values()}
        self.data,self.jobs = {},[]
        for i,(d,phase,edit) in enumerate(ORDER):
            doc = self.docs[d]
            question = edit if phase=="direct" else "Elm"
            original = doc["prompts"][question]
            prompt = list(original)
            intervention = doc["edits"].get(edit)
            if intervention:
                prompt[intervention["position"]] = LEAD
            verify_edit(doc,original,prompt,edit)
            name = f'{i:02}_{doc["document"]}_{phase}'
            raw = h["compact"](prompt)
            self.data[N,name] = (raw,None,doc["answers"][question],None)
            self.jobs.append(dict(index=i,n=N,name=name,document=doc["document"],phase=phase,
                question=question,edit=edit,intervention=intervention,group=64,allocated=33792*46080,
                command=["probe",name+".ids.json",*r["OPTIONS"]],prompt_file_sha256=digest(raw),
                original_sha256=r["stamp"](original),archive_ids_sha256=r["stamp"](doc["answers"][question])))
        check(r["CLI"]==lib["CLI"] and len(self.injected)==4,"wrong identity")

    def plan(self):
        return dict(schema=1,study="seen-single-station-first-id",runner=digest(Path(__file__).read_bytes()),
             sources=SCRIPTS,helper=g["HELPER"],dependencies=g["SOURCE"],historical_inputs=h["PINS"],
             host=lib["classic"]["HOST"],registered_cli={"64":r["CLI"]},max_poll_interval_s=g["MAX_GAP"],
             checkpoint=lib["assets"]["checkpoint_sha256"],inputs=lib["assets"]["inputs_sha256"],
             criterion="Both Elm first IDs follow the Maple edit. Both Oak edits preserve the original "
                       "Elm reply through stop. All direct edits, fresh controls and reversions required.",
             jobs=self.jobs)

    def registered(self,root,pin):
        plan = self.plan()
        check(g["bounded"](root/"plan.json",pin)==encode(plan),"registration drift")
        return plan

    def response(self,row,job):
        check(set(row)==g["STANDARD"],"expected the unmodified stock CLI")
        # Stock omits group size. The executable pin and reported allocation enforce this arm.
        return super().response(dict(row,kv_group_size=64),job)

    def describe(self,job,row,proc):
        i = job["index"]
        d,phase,edit = ORDER[i]
        doc = self.docs[d]
        question = job["question"]
        targets = dict(doc["codes"])
        ids = row["token_ids"]
        prior = doc["answers"][question]
        current = set()
        if edit:
            targets[edit] = doc["edits"][edit]["new"]
            current.add(targets[edit])
        answer,end,stop = r["visible"](self.tok,ids)
        score = r["grade"](self.tok,ids,question,targets,doc["positions"][question])
        full = self.tok.decode(ids,skip_special_tokens=False)
        first = h["difference"](prior,ids)
        faults = []
        if any(value in full or value in answer for value in self.lib["work"]["SECRETS"].values()):
            faults.append("foreign_marker")
        if any(value in full or value in answer for value in self.injected-current):
            faults.append("inactive_edit_echo")
        if proc["sampled_peak_bytes"]>=12*g["GIB"]:
            faults.append("sampled_peak_at_or_above_12_gib")
        if not edit and first is not None:
            faults.append("archive_drift_or_failed_reversion")
        if phase=="direct" and not (score["exact"] and stop!="limit" and end==6 and ids[0]==LEAD):
            faults.append("edited_direct_control_failed")
        old = doc["codes"]["Maple"]
        return dict(index=i,document=doc["document"],edit=edit,phase=phase,failures=faults,
            score=score,first_id=ids[0],first_difference_from_archive=first,
            same_through_stop=stop!="limit" and ids[:end+1]==prior[:end+1],
            edited_lead_at_first_id=bool(edit and ids[0]==LEAD and prior[0]!=LEAD),
            original_maple_suffix=score["bare_code"] and answer[1:]==old[1:],
            original_maple_reply=answer==old,edited_code_reply=bool(edit and answer==targets[edit]),
            ttft_s=row["ttft_s"],elapsed_s=proc["elapsed_s"],samples=proc["samples"],
            exit_misses=proc["possible_exit_polls"],sampled_peak_gib=proc["sampled_peak_bytes"]/g["GIB"])

    def replay(self,root,pin,partial=False,evidence=None):
        plan = self.registered(root,pin)
        count = len(list(root.glob("*.trace.json"))) if partial else len(ORDER)
        check(0<count<=len(ORDER),"missing measurements")
        results,stamp,_ = self.history(root,pin,plan,count)
        check(evidence is None or stamp==evidence,"evidence changed")
        rows = [self.describe(j,*results[N,j["name"],64]) for j in self.jobs[:count]]
        failures = [dict(index=r["index"],reasons=r["failures"]) for r in rows if r["failures"]]
        verdict = "invalid_controls" if failures else "pending"
        tests = {}
        if not partial and not failures:
            for name in h["DOCS"]:
                a = {r["edit"]:r for r in rows if r["document"]==name and r["phase"]=="test"}
                tests[name] = dict(maple_first_id_tracked=a["Maple"]["edited_lead_at_first_id"],
                    maple_suffix_preserved=a["Maple"]["original_maple_suffix"],
                    oak_same_through_stop=a["Oak"]["same_through_stop"])
            supported = all(v["maple_first_id_tracked"] and v["oak_same_through_stop"] for v in tests.values())
            verdict = "selective_first_id_influence" if supported else "inconclusive"
        return dict(plan=pin,evidence_sha256=stamp,processes=count,partial=partial,
                    verdict=verdict,failures=failures,documents=tests,rows=rows,
                    release_qualified=False,scope="Only one leading digit was changed. No inference "
                      "about transfer of five unchanged digits, a particular layer or the KV format.")


def run(study,root,pin,index,cli,model):
    check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1","exclusive M5 queue required")
    check(lib["driver"]["platform"]()==lib["classic"]["HOST"] and shutil.disk_usage(root).free>10*g["GIB"],
          "wrong host or insufficient storage")
    plan = study.registered(root,pin)
    check(0<=index<len(ORDER),"index outside plan")
    if index:
        check(not study.replay(root,pin,partial=True)["failures"],"earlier control failure")
    _,_,previous = study.history(root,pin,plan,index)
    write(root/f"{index:02}.attempt.json",encode(dict(plan=pin,index=index,previous=previous)))
    with TemporaryDirectory(prefix="single-record-") as scratch:
        kept,trace = g["capture"](study,cli,model,plan["jobs"][index],r["CLI"],previous,Path(scratch))
    write(root/f"{index:02}.result.json",kept)
    write(root/f"{index:02}.trace.json",encode(trace))
    result = study.replay(root,pin,partial=True)
    print(json.dumps(result["rows"][-1],allow_nan=False))
    check(not result["failures"],"stop on failed control, inspect partial replay")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["init","run","replay"])
    p.add_argument("root",type=Path)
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
    s = Study(tokenizer)
    if args.action=="init":
        data = encode(s.plan())
        args.root.mkdir(mode=0o700,parents=True,exist_ok=False)
        write(args.root/"plan.json",data)
        print(digest(data))
    elif args.action=="run":
        check(args.cli and args.index is not None and not args.partial and args.evidence is None,"run arguments")
        for sig in (signal.SIGINT,signal.SIGTERM):
            signal.signal(sig,g["interrupted"])
        run(s,args.root,args.pin,args.index,args.cli.resolve(strict=True),model.resolve(strict=True))
    else:
        result = s.replay(args.root,args.pin,args.partial,args.evidence)
        print(json.dumps(result,indent=2,allow_nan=False))
        if result["failures"]:
            raise SystemExit(1)


if __name__=="__main__":
    main()
